"""Convert DLVS3-HST ground truth using an existing YOLO image split.

Run from the repository root with python -m src.preprocess_fastposevit.
The output contains train.json, val.json, test.json and hst_bbox_annotations.json.
By default they go beside the YOLO images/ directory for the FastPose-ViT layout.
"""

import argparse
import filecmp
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .fastposevit_camera import Camera
from .fastposevit_utils import quaternion_to_rotation_matrix, rotation_matrix_to_quaternion


SPLITS = ("train", "val", "test")
CAMERA_AXES = np.diag([1.0, -1.0, -1.0])


def read_json(path):
    with path.open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def coordinates(points, axes):
    return np.array([[p[axis] for axis in axes] for p in points], dtype=np.float64)


def calibration(root):
    intrinsics = np.asarray(read_json(root / "_CameraIntrinsicMatrix.json"), dtype=np.float64)
    if not np.array_equal(intrinsics, Camera.K.double().cpu().numpy()):
        raise ValueError("Source intrinsics differ from the HST Camera calibration")
    landmarks = coordinates(read_json(root / "_HST_Keypoints.json"), "XYZ")
    if landmarks.shape != (37, 3) or not np.isfinite(landmarks).all():
        raise ValueError("Expected 37 finite target-frame 3D landmarks")
    return intrinsics, landmarks


def matrix4(values):
    matrix = np.array([[values[f"M{i}{j}"] for j in range(1, 5)] for i in range(1, 5)],
                      dtype=np.float64)
    if not np.isfinite(matrix).all() or not np.array_equal(matrix[:, 3], [0, 0, 0, 1]):
        raise ValueError("Invalid row-vector affine transform")
    return matrix


def ground_truth_pose(frame):
    # DLVS3 uses row vectors: target -> world -> native camera.
    relative = matrix4(frame["TargetTransform"]) @ matrix4(frame["CameraTransform"])
    rotation = CAMERA_AXES @ relative[:3, :3].T
    translation = CAMERA_AXES @ relative[3, :3]
    if (translation[2] <= 0 or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0)
            or abs(np.linalg.det(rotation) - 1) > 1e-5):
        raise ValueError("Invalid target-to-camera rotation or nonpositive depth")
    # Independent range check against the two world positions, in metres.
    target, chaser = coordinates([frame["TargetPosition"], frame["ChaserPosition"]], "XYZ")
    if not np.isclose(np.linalg.norm(translation), np.linalg.norm(target - chaser),
                      rtol=1e-6, atol=1e-5):
        raise ValueError("Camera translation disagrees with the annotated target-to-chaser range")
    quaternion = rotation_matrix_to_quaternion(torch.from_numpy(rotation))
    if not torch.isclose(quaternion.norm(), quaternion.new_tensor(1.), rtol=0, atol=1e-12):
        raise ValueError("Invalid unit quaternion")
    return translation, quaternion


def pose_and_box(frame, intrinsics, landmarks):
    translation, quaternion = ground_truth_pose(frame)
    # Validate the actual quaternion that will be written, including its direction and order.
    rotation = quaternion_to_rotation_matrix(quaternion).numpy()
    camera_points = landmarks @ rotation.T + translation
    if np.any(camera_points[:, 2] <= 0):
        raise ValueError("Landmark at nonpositive camera depth")
    projected = camera_points @ intrinsics.T
    pixels = projected[:, :2] / projected[:, 2:]

    annotated = coordinates(frame["TargetKeypoints"], "XY")
    if annotated.shape != (37, 2):
        raise ValueError("Expected 37 ordered 2D landmarks")
    size = np.array([Camera.width, Camera.height])
    valid = np.isfinite(annotated).all(axis=1) & ((annotated >= 0) & (annotated < size)).all(axis=1)
    points = annotated[valid]
    if len(points) < 2:
        raise ValueError("Fewer than two in-frame landmarks")
    errors = np.linalg.norm(pixels[valid] - points, axis=1)
    if not np.isfinite(errors).all() or errors.max() > 2.0:
        raise ValueError(f"Ground-truth landmark reprojection mismatch (max {errors.max():.4f} px)")

    # Same in-frame landmarks, 10% padding, 2 px minimum and clipping as prepare_hst_yolo.
    low, high = points.min(axis=0), points.max(axis=0)
    padding = np.maximum(2., (high - low) * 0.1)
    low, high = np.maximum(0., low - padding), np.minimum(size, high + padding)
    if np.any(high <= low):
        raise ValueError("Degenerate bounding box")
    pose = {"hst_translation_m": translation.tolist(), "hst_quaternion_wxyz": quaternion.tolist()}
    return pose, np.concatenate((low, high)).tolist(), errors


def source_annotations(root):
    intrinsics, landmarks = calibration(root)
    metadata = sorted(root.glob("*_metadata.json"))
    groups = {p.name.removesuffix("_metadata.json") for p in metadata}
    if not groups or groups != {p.name for p in root.iterdir() if p.is_dir() and p.name.isdecimal()}:
        raise ValueError("Numbered image groups and metadata files must correspond one-to-one")

    for path in metadata:
        group = root / path.name.removesuffix("_metadata.json")
        by_stem = defaultdict(list)
        for png in group.rglob("*"):
            if png.is_file() and png.suffix.lower() == ".png":
                by_stem[png.stem].append(png)
        frames = read_json(path)
        if not isinstance(frames, list) or not frames:
            raise ValueError(f"No frame list in {path}")
        used = set()
        for index, frame in enumerate(frames):
            try:
                ref = Path(frame["ImagePath"].replace("\\", "/")).with_suffix(".png")
                if ref.is_absolute() or ".." in ref.parts:
                    raise ValueError(f"Expected a relative ImagePath: {ref}")
                if ref.parts[0].isdecimal() and ref.parts[0] != group.name:
                    raise ValueError(f"ImagePath names another group: {ref}")
                expected = root / ref if ref.parts[0] == group.name else group / ref
                candidates = by_stem.get(ref.stem, [])
                if expected in candidates:
                    png = expected
                elif len(candidates) == 1:
                    png = candidates[0]
                else:
                    raise ValueError(f"Missing or ambiguous source PNG: {ref}")
                if png in used:
                    raise ValueError(f"Duplicate reference to {png}")
                used.add(png)
                with Image.open(png) as image:
                    if image.format != "PNG" or image.size != (Camera.width, Camera.height):
                        raise ValueError(f"Unexpected source image format or dimensions: {png}")
                pose, box, errors = pose_and_box(frame, intrinsics, landmarks)
            except (KeyError, ValueError, TypeError, OSError) as exc:
                raise ValueError(f"{path.name}, frame {index}: {exc}") from exc
            yield path.name, index, frame["ImagePath"], png, pose, box, errors
        if sum(map(len, by_stem.values())) != len(used):
            raise ValueError(f"PNG without a frame in {group}")


def split_images(yolo):
    images = {}
    seen = set()
    for split in SPLITS:
        folder = yolo / "images" / split
        files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".png")
        if not files:
            raise ValueError(f"Empty PNG split: {folder}")
        for path in files:
            key = path.name.casefold()
            if key in seen:
                raise ValueError(f"Duplicate filename or split overlap: {path.name}")
            seen.add(key)
            images[path.name] = (split, path)
    return images


def renamed_images(yolo):
    path = yolo / "filename_map.json"
    by_frame = {}
    if path.exists():
        for stem, entry in read_json(path).items():
            key = (entry["metadata"], entry["frame_index"])
            if key in by_frame:
                raise ValueError(f"Duplicate filename-map entry for {key}")
            by_frame[key] = (stem, entry)
    return by_frame


def convert(root, yolo, output):
    images = split_images(yolo)
    renamed = renamed_images(yolo)
    records = {split: [] for split in SPLITS}
    boxes = {}
    errors = []
    for metadata, index, ref, raw, pose, box, residuals in source_annotations(root):
        mapping = renamed.pop((metadata, index), None)
        name = raw.name if mapping is None else mapping[0] + raw.suffix
        if name not in images:
            raise ValueError(f"Missing or already used split image for {metadata}, {ref}: {name}")
        split, image = images.pop(name)
        if mapping and (mapping[1]["ImagePath"] != ref or mapping[1]["split"] != split):
            raise ValueError(f"Conflicting filename-map entry: {name}")
        if not filecmp.cmp(raw, image, shallow=False):
            raise ValueError(f"Split PNG contents differ from the source: {image} vs {raw}")
        records[split].append({"filename": name, **pose})
        boxes[name] = box
        errors.append(residuals)

    if images or renamed:
        raise ValueError(f"Unmatched split images: {len(images)}, unused filename mappings: {len(renamed)}")
    documents = {f"{split}.json": rows for split, rows in records.items()}
    documents["hst_bbox_annotations.json"] = boxes
    output.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        for name, data in documents.items():
            path = output / name
            with path.open("x", encoding="utf-8") as handle:
                created.append(path)
                json.dump(data, handle, allow_nan=False)
                handle.write("\n")
    except BaseException:
        for path in created:
            path.unlink()
        raise

    errors = np.concatenate(errors)
    print(", ".join(f"{split}={len(rows)}" for split, rows in records.items()))
    print(f"{len(boxes)} matched images, {len(errors)} in-frame landmark projections")
    print(f"Reprojection error (px): mean={errors.mean():.7f}, "
          f"median={np.median(errors):.7f}, max={errors.max():.7f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Original numbered HST dataset")
    parser.add_argument("--yolo", required=True, type=Path, help="Existing YOLO dataset with images/{train,val,test}")
    parser.add_argument("--output", type=Path, help="Directory for four new JSON files (default: --yolo)")
    args = parser.parse_args()
    convert(args.root, args.yolo, args.output or args.yolo)


if __name__ == "__main__":
    main()
