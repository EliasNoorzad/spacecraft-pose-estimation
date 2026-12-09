"""PyTorch dataset for DLVS3-HST annotations from preprocess_fastposevit."""

# Adapted from Pierre Ancey's FastPose-ViT SPEEDDataset and SpatialDataAugmenter:
# https://github.com/PierreAncey/FastPose-ViT/blob/eb927feae9b7a015860a2cc0081062e89af6a9db/src/datasets.py
#
# MIT License
#
# Copyright (c) 2025 Pierre Ancey
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from argparse import Namespace
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

from .fastposevit_camera import Camera
from .fastposevit_utils import (
    get_apparent_orientation,
    quaternion_to_rotation_matrix,
    rotation_matrix_to_quaternion,
    translation_to_bbox_relative_translation,
)
from .preprocess_fastposevit import SPLITS, read_json

# Avoid OpenCV thread pools competing with PyTorch DataLoader workers.
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

_ANNOTATION_CACHE = {}
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def _load_annotations_cached(path: Path):
    """Share JSON data between instances until the file changes."""
    path = path.resolve()
    mtime = path.stat().st_mtime_ns
    cached = _ANNOTATION_CACHE.get(path)
    if cached is None or cached[0] != mtime:
        _ANNOTATION_CACHE[path] = (mtime, read_json(path))
    return _ANNOTATION_CACHE[path][1]


class HSTDataset(Dataset):
    """Return image, translation, rotation and original-pixel crop box.

    The root contains images/{train,val,test}. By default the four JSON files
    live at the root. Set annotation_dir for a separate converter output.
    Use args (an argparse namespace) for FastPose-ViT's augmentation and
    target flags. Only training enables rotation, box jitter and pixel effects.
    """

    def __init__(
        self,
        dataset_root_dir: str | Path,
        split: str = "train",
        rotation_format: str = "quaternion",
        img_size: tuple[int, int] = (224, 224),
        bbox_json_path: str | Path | None = None,
        args: Namespace | None = None,
        dataset_name: str = "HST",
        *,
        annotation_dir: str | Path | None = None,
    ):
        if split not in SPLITS or rotation_format not in ("quaternion", "matrix"):
            raise ValueError(f"Unsupported split or rotation format: {split}, {rotation_format}")
        if dataset_name != "HST":
            raise ValueError(f"Expected HST annotations, got {dataset_name}")

        self.dataset_root_dir = Path(dataset_root_dir)
        self.split = split
        self.rotation_format = rotation_format
        self.camera = Camera()
        self.args = args
        annotations = Path(annotation_dir) if annotation_dir else self.dataset_root_dir
        self.json_path = annotations / f"{split}.json"
        self.bbox_json_path = (
            Path(bbox_json_path) if bbox_json_path else annotations / "hst_bbox_annotations.json"
        )
        self.data = _load_annotations_cached(self.json_path)
        self.bbox_data = _load_annotations_cached(self.bbox_json_path)
        if not self.data:
            raise ValueError(f"Empty annotation file: {self.json_path}")
        image_dir = self.dataset_root_dir / "images" / split
        self._image_paths = {}
        for item in self.data:
            name = item["filename"]
            if Path(name).name != name or name in self._image_paths:
                raise ValueError(f"Invalid or duplicate image filename: {name}")
            if name not in self.bbox_data:
                raise ValueError(f"Missing bounding box for {name}")
            self._image_paths[name] = str(image_dir / name)

        self.no_rotation_compensation = getattr(args, "no_rotation_compensation", False)
        self.use_absolute_translation = getattr(args, "use_absolute_translation", False)
        self.use_full_image = getattr(args, "use_full_image", False)
        self.no_crop_padding = getattr(args, "no_crop_padding", False)
        self.convert_to_grayscale = getattr(args, "convert_to_grayscale", False)
        training = split == "train"
        self.spatial_transformer = None
        if training:
            self.spatial_transformer = SpatialDataAugmenter(
                camera=self.camera,
                no_bbox_augmentation=getattr(args, "no_bbox_augmentation", False),
                bbox_crop_percent=getattr(args, "bbox_crop_percent", 10.0),
                no_spatial_augmentation=getattr(args, "no_spatial_augmentation", False),
            )
        self._has_pixel_aug = training and not getattr(args, "no_pixel_augmentation", False)
        self._domain_gap = self._has_pixel_aug and getattr(args, "domain_gap_pixel_augmentation", False)
        self._use_style_aug_path = self._domain_gap and getattr(args, "do_style_aug", False)
        self._norm_mean = self._norm_std = None
        self._selected_transform = self._select_transform_pipeline(img_size)

    def _select_transform_pipeline(self, img_size):
        transforms = [A.Resize(height=img_size[0], width=img_size[1], interpolation=cv2.INTER_AREA)]
        if self._domain_gap:
            # Exclude post-crop optical distortion: it changes the camera model.
            transforms.extend([
                A.ToGray(p=0.5),
                A.RandomToneCurve(p=0.5),
                A.RandomGamma(p=0.5),
                A.CLAHE(p=0.5),
                A.RandomBrightnessContrast(p=0.5),
                A.Solarize(p=0.5),
                A.RandomSunFlare(flare_roi=(0, 0, 1, 1), p=0.5),
                A.ISONoise(p=0.5),
                A.MotionBlur(p=0.5),
                A.Defocus(p=0.5),
                A.OneOf([A.ImageCompression(p=1.0), A.Downscale(p=1.0)], p=0.5),
            ])
        elif self._has_pixel_aug:
            transforms.extend([
                A.OneOf(
                    [
                        A.RandomBrightnessContrast(p=1.0),
                        A.RandomGamma(p=1.0),
                        A.CLAHE(p=1.0),
                    ],
                    p=0.5,
                ),
                A.OneOf(
                    [
                        A.ImageCompression(quality_range=(40, 90), p=1.0),
                        A.Downscale(scale_range=(0.7, 0.95), p=1.0),
                    ],
                    p=0.5,
                ),
            ])
        if not self._use_style_aug_path:
            transforms.append(A.Normalize(mean=_MEAN, std=_STD, max_pixel_value=1.0))
        transforms.append(ToTensorV2())
        return A.Compose(transforms)

    def __len__(self):
        return len(self.data)

    def _load_image_optimized(self, image_path: str) -> np.ndarray:
        mode = cv2.IMREAD_GRAYSCALE if self.convert_to_grayscale else cv2.IMREAD_COLOR
        image = cv2.imread(image_path, mode)
        if image is None:
            raise FileNotFoundError(f"Could not load image: {image_path}")
        if image.shape[:2] != (self.camera.height, self.camera.width):
            raise ValueError(f"Image dimensions disagree with HST calibration: {image_path}")
        conversion = cv2.COLOR_GRAY2RGB if self.convert_to_grayscale else cv2.COLOR_BGR2RGB
        return cv2.cvtColor(image, conversion).astype(np.float32) / 255.0

    def crop_image(self, image: np.ndarray, bbox: list) -> np.ndarray:
        """Slice at pixel boundaries and put any odd padding on the bottom or right."""
        x1, y1, x2, y2 = map(int, bbox)
        cropped = image[y1:y2, x1:x2]
        if self.no_crop_padding:
            return cropped
        h, w = cropped.shape[:2]
        if h == w:
            return cropped
        dh, dw = max(0, w - h), max(0, h - w)
        return np.pad(cropped, ((dh // 2, dh - dh // 2), (dw // 2, dw - dw // 2), (0, 0)))

    def __getitem__(self, idx: int) -> tuple:
        item = self.data[idx]
        filename = item["filename"]
        image = self._load_image_optimized(self._image_paths[filename])
        translation = torch.tensor(item["hst_translation_m"], dtype=torch.float32)
        quaternion = torch.tensor(item["hst_quaternion_wxyz"], dtype=torch.float32)
        rotation = get_apparent_orientation(
            translation.unsqueeze(0),
            quaternion.unsqueeze(0),
            no_rotation_compensation=self.no_rotation_compensation,
        ).squeeze(0)

        bbox = self.bbox_data[filename]
        if self.spatial_transformer is not None:
            image, bbox, translation, rotation = self.spatial_transformer(
                image, bbox, translation, rotation
            )

        # Use the same native-pixel boundaries for slicing, supervision and decoding.
        x1, y1, x2, y2 = map(int, bbox)
        if not (0 <= x1 < x2 <= self.camera.width and 0 <= y1 < y2 <= self.camera.height):
            raise ValueError(f"Invalid crop for {filename}: {bbox}")
        bbox = [x1, y1, x2, y2]
        if not self.use_full_image:
            image = self.crop_image(image, bbox)
        bbox_tensor = torch.tensor(bbox, dtype=torch.float32)
        if not self.use_absolute_translation:
            translation = translation_to_bbox_relative_translation(
                translation.unsqueeze(0), bbox_tensor.unsqueeze(0), self.camera
            ).squeeze(0)
        if self.rotation_format == "matrix":
            rotation = quaternion_to_rotation_matrix(rotation.unsqueeze(0)).squeeze(0)
        image = self._selected_transform(image=image)["image"]
        return image, translation, rotation, bbox_tensor

    def finalize_style_augmented_batch(self, image_batch: torch.Tensor) -> torch.Tensor:
        """
        Apply final ImageNet normalization to batched style-augmented image tensors

        Args:
            image_batch: Batch of unnormalized image tensors [B, C, H, W] in range [0, 1]

        Returns:
            Batch of normalized image tensors ready for ViT model
        """
        # Cache normalization tensors on first use
        if self._norm_mean is None or self._norm_mean.device != image_batch.device:
            self._norm_mean = torch.tensor(_MEAN, device=image_batch.device).view(
                1, 3, 1, 1
            )
            self._norm_std = torch.tensor(_STD, device=image_batch.device).view(
                1, 3, 1, 1
            )

        # Normalize: (x - mean) / std
        normalized_batch = (image_batch - self._norm_mean) / self._norm_std

        return normalized_batch


class _HSTRotate(A.Rotate):
    """Rotate pixels and box corners about the same HST principal point."""

    def get_params_dependent_on_data(self, params, data):
        result = super().get_params_dependent_on_data(params, data)
        # Rotate normally uses (width-1)/2 for pixels and width/2 for boxes.
        # The latter matches Camera.cx, Camera.cy at native resolution.
        result["matrix"] = result["bbox_matrix"]
        return result


class SpatialDataAugmenter:
    """Apply FastPose-ViT box jitter and camera roll independently."""

    def __init__(
        self,
        camera: Camera,
        no_bbox_augmentation: bool = False,
        bbox_crop_percent: float = 10.0,
        no_spatial_augmentation: bool = False,
    ):
        self.camera = camera
        self.no_bbox_augmentation = no_bbox_augmentation
        self.max_crop_percent = bbox_crop_percent / 100.0
        self.no_spatial_augmentation = no_spatial_augmentation
        self.spatial_transform = A.ReplayCompose(
            [
                A.OneOf(
                    [
                        _HSTRotate(limit=(-20, 20), border_mode=cv2.BORDER_CONSTANT, fill=0, p=0.5),
                        _HSTRotate(limit=(160, 200), border_mode=cv2.BORDER_CONSTANT, fill=0, p=0.5),
                    ],
                    p=0.5,
                ),
            ],
            bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"]),
        )

    def __call__(self, image, bbox, translation, rotation):
        if not self.no_bbox_augmentation and np.random.random() < 0.5:
            bbox = random_bbox_augmentation(bbox, image.shape[1], image.shape[0], self.max_crop_percent)
        if self.no_spatial_augmentation:
            return image, bbox, translation, rotation

        transformed = self.spatial_transform(image=image, bboxes=[bbox], labels=["HST"])
        # If the object left the image, discard the entire rotation, including its labels.
        if not len(transformed["bboxes"]):
            return image, bbox, translation, rotation
        for transform in transformed["replay"]["transforms"][0]["transforms"]:
            if transform["applied"]:
                translation, rotation = self._adjust_rotation(translation, rotation, transform["params"])
                return transformed["image"], transformed["bboxes"][0], translation, rotation
        return image, bbox, translation, rotation

    def _adjust_rotation(self, translation, rotation_quat, transform):
        """Apply the replayed camera roll to translation and apparent orientation."""
        matrix = torch.as_tensor(transform["matrix"], dtype=translation.dtype, device=translation.device)
        change = self.camera.K_inv.to(translation) @ matrix @ self.camera.K.to(translation)
        original = quaternion_to_rotation_matrix(rotation_quat)
        return change @ translation, rotation_matrix_to_quaternion(change @ original)


def random_bbox_augmentation(
    bbox: list[float], img_width: int, img_height: int, max_crop_percent: float = 0.2
) -> list[float]:
    """Apply random cropping/expansion to a bounding box.

    Args:
        bbox: Bounding box coordinates [x1, y1, x2, y2].
        img_width: Image width in pixels.
        img_height: Image height in pixels.
        max_crop_percent: Maximum percentage of bbox dimension to crop/expand.

    Returns:
        Augmented bounding box coordinates [x1, y1, x2, y2].
    """
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1

    # Generate all random values in one call for better performance
    crop_range_w = max_crop_percent * width
    crop_range_h = max_crop_percent * height
    crops = np.random.uniform(-1, 1, 4)  # Single call for 4 values

    # Apply crops/expansions using vectorized operations
    new_x1 = x1 + crops[0] * crop_range_w
    new_x2 = x2 - crops[1] * crop_range_w
    new_y1 = y1 + crops[2] * crop_range_h
    new_y2 = y2 - crops[3] * crop_range_h

    # Clamp to image bounds using numpy operations
    new_x1 = np.clip(new_x1, 0, img_width)
    new_y1 = np.clip(new_y1, 0, img_height)
    new_x2 = np.clip(new_x2, 0, img_width)
    new_y2 = np.clip(new_y2, 0, img_height)

    # Fast validity check with early return
    new_width = new_x2 - new_x1
    new_height = new_y2 - new_y1
    if new_width < width * 0.5 or new_height < height * 0.5 or new_width <= 0 or new_height <= 0:
        return [x1, y1, x2, y2]

    return [new_x1, new_y1, new_x2, new_y2]
