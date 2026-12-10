"""Validate FastPose-ViT annotations and the CPU loader against the original HST data.

Run from the repository root with python -m src.validate_dataset --help.
"""

import argparse
import filecmp
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from . import preprocess_fastposevit as source
from .fastposevit_camera import Camera
from .fastposevit_utils import (
    bbox_relative_translation_to_translation,
    get_absolute_orientation,
    get_apparent_orientation,
    quaternion_to_rotation_matrix,
    rotation_matrix_to_quaternion,
    translation_to_bbox_relative_translation,
)
from .hst_dataset import HSTDataset, _MEAN, _STD

SPLITS = source.SPLITS
ANNOTATIONS = [f"{split}.json" for split in SPLITS] + ["hst_bbox_annotations.json"]
LIMITS = {
    "unit_quaternion": 1e-6,
    "rotation_matrix": 1e-5,
    "reprojection_px": 2.0,
    "translation_m": 1e-4,
    "rotation_deg": 0.01,
    "normalized_pixel": 3e-6,
    "roll_projection_px": 0.01,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def statistics(values):
    values = np.asarray(values, dtype=np.float64)
    require(values.size and np.isfinite(values).all(), "Empty or nonfinite measurement")
    low, p05, median, p95, high = np.percentile(values, [0, 5, 50, 95, 100])
    return dict(count=values.size, min=float(low), p05=float(p05), mean=float(values.mean()),
                median=float(median), p95=float(p95), max=float(high))


def angular_error_deg(q, other):
    """Sign-invariant geodesic distance, stable even for nearly equal rotations."""
    a = torch.nn.functional.normalize(q.double(), dim=-1)
    b = torch.nn.functional.normalize(other.double(), dim=-1)
    d, s = (a - b).norm(dim=-1), (a + b).norm(dim=-1)
    return torch.rad2deg(4 * torch.atan2(torch.minimum(d, s), torch.maximum(d, s)))


def project(landmarks, translation, quaternion):
    """Project target-frame landmarks into the native HST image."""
    rotation = quaternion_to_rotation_matrix(torch.as_tensor(quaternion, dtype=torch.float64))
    points = np.asarray(landmarks) @ rotation.numpy().T + np.asarray(translation)
    require((points[:, 2] > 0).all(), "Landmark behind camera")
    pixels = points @ Camera.K.double().numpy().T
    return pixels[:, :2] / pixels[:, 2:]


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _read(path):
    with path.open(encoding="utf-8-sig") as handle:
        return json.load(handle, object_pairs_hook=_unique_keys)


def prepare_images(archive, yolo):
    """Reuse an exact extraction, or stage just the original split PNGs and rename map."""
    import shutil
    from tempfile import TemporaryDirectory
    from zipfile import ZipFile

    with ZipFile(archive) as zipped:
        members = {}
        for member in tqdm(zipped.infolist(), desc="Reading YOLO archive manifest", unit="entry"):
            parts = Path(member.filename).parts
            if len(parts) == 4 and parts[1] == "images" and parts[2] in SPLITS:
                if not parts[3].lower().endswith(".png"):
                    continue
            elif len(parts) != 2 or parts[1] != "filename_map.json":
                continue
            relative = Path(*parts[1:])
            require(relative not in members, f"Duplicate entry in YOLO archive: {relative}")
            members[relative] = member
        expected = {p for p in members if p.parts[0] == "images"}
        require(all(any(p.parts[1] == s for p in expected) for s in SPLITS), "Incomplete YOLO archive")
        if not yolo.exists():
            yolo.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=yolo.parent) as tmp:
                staged = Path(tmp) / "dataset"
                for relative, member in tqdm(members.items(), desc="Extracting YOLO images", unit="file"):
                    destination = staged / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with zipped.open(member) as src, destination.open("xb") as dst:
                        shutil.copyfileobj(src, dst)
                staged.rename(yolo)
        images = source.split_images(yolo)
        actual = {p.relative_to(yolo) for _, p in images.values()}
        require(actual == expected, f"Split mismatch with ZIP: {len(expected - actual)} missing, "
                                    f"{len(actual - expected)} unexpected. Use a fresh extraction path.")
        mapping = Path("filename_map.json")
        if mapping in members:
            require((yolo / mapping).read_bytes() == zipped.read(members[mapping]),
                    "Filename map differs from the original archive")
        return dict(Counter(split for split, _ in images.values()))


def check_integrity(yolo, annotations, report):
    images = source.split_images(yolo)
    counts = Counter(split for split, _ in images.values())
    report["images"] = dict(counts)
    boxes = _read(annotations / "hst_bbox_annotations.json")
    require(isinstance(boxes, dict), "Expected filename-indexed boxes")
    rows = {}
    issues = {}
    total = 0
    for split in SPLITS:
        records = _read(annotations / f"{split}.json")
        require(isinstance(records, list), f"Expected a list in {split}.json")
        total += len(records)
        for i, row in enumerate(tqdm(records, desc=f"{split}: checking all annotations", unit="pose")):
            name = row.get("filename") if isinstance(row, dict) else None
            if not isinstance(name, str) or not name:
                issues[f"{split}[{i}]"] = "missing filename"
                continue
            if name in rows:
                issues[name] = "duplicate pose or split overlap"
                continue
            rows[name] = row
            if name not in images or images[name][0] != split:
                issues[name] = f"missing image or incorrect {split} membership"
                continue
            try:
                t = np.asarray(row["hst_translation_m"], dtype=float)
                q = np.asarray(row["hst_quaternion_wxyz"], dtype=float)
                box = np.asarray(boxes[name], dtype=float)
                require(t.shape == (3,) and np.isfinite(t).all() and t[2] > 0, "invalid translation")
                require(q.shape == (4,) and np.isfinite(q).all() and
                        abs(np.linalg.norm(q) - 1) <= LIMITS["unit_quaternion"], "invalid quaternion")
                require(box.shape == (4,) and np.isfinite(box).all(), "invalid box")
                x1, y1, x2, y2 = box
                require(0 <= x1 < x2 <= Camera.width and 0 <= y1 < y2 <= Camera.height
                        and int(x1) < int(x2) and int(y1) < int(y2), "invalid crop")
            except (TypeError, ValueError, KeyError) as exc:
                issues[name] = str(exc)
    for name in images.keys() - rows.keys():
        issues[name] = "missing pose"
    for name in boxes.keys() - images.keys():
        issues[name] = "box without image"
    report.update(pose_annotations=total, box_annotations=len(boxes),
                  missing_or_invalid_samples=len(issues))
    require(not issues, f"{len(issues)} annotation issues: {list(issues.items())[:10]}")
    return images, rows, boxes


def check_ground_truth(root, yolo, images, rows, boxes, report):
    """Use the converter's group matching, pose extraction and calibration checks."""
    _, landmarks = source.calibration(root)
    remaining = images.copy()
    renamed = source.renamed_images(yolo)
    residuals = {split: [] for split in SPLITS}
    current_metadata = None
    frames_to_check = tqdm(source.source_annotations(root), total=len(images), unit="image",
                           desc="Verifying all original PNGs, poses and landmark projections")
    for metadata, index, ref, raw, expected, box, _ in frames_to_check:
        mapping = renamed.pop((metadata, index), None)
        name = mapping[0] + raw.suffix if mapping else raw.name
        require(name in remaining, f"Unmatched or repeated raw frame: {metadata} / {ref}")
        split, image = remaining.pop(name)
        if mapping:
            require(mapping[1]["ImagePath"] == ref and mapping[1]["split"] == split,
                    f"Conflicting filename map for {name}")
        require(filecmp.cmp(raw, image, shallow=False), f"Original and split PNG differ: {name}")
        row = rows[name]
        t, q = row["hst_translation_m"], row["hst_quaternion_wxyz"]
        require(np.allclose(t, expected["hst_translation_m"], rtol=0, atol=1e-6),
                f"Translation differs from source: {name}")
        angle = angular_error_deg(torch.tensor(q, dtype=torch.float64),
                                  torch.tensor(expected["hst_quaternion_wxyz"], dtype=torch.float64))
        require(angle <= LIMITS["rotation_deg"], f"Rotation differs from source: {name}")
        require(np.allclose(boxes[name], box, rtol=0, atol=1e-4), f"Wrong source box: {name}")

        # The converter yields residuals for its own pose. Check the saved pose independently.
        if current_metadata != metadata:
            frames = source.read_json(root / metadata)
            current_metadata = metadata
        xy = source.coordinates(frames[index]["TargetKeypoints"], "XY")
        valid = ((xy >= 0) & (xy < [Camera.width, Camera.height])).all(axis=1)
        error = np.linalg.norm(project(landmarks, t, q)[valid] - xy[valid], axis=1)
        require(np.all(error <= LIMITS["reprojection_px"]), f"Reprojection failed: {name}")
        residuals[split].append(error)
    require(not remaining and not renamed, f"Unmatched images or mappings: {len(remaining)}, {len(renamed)}")
    errors = {split: np.concatenate(parts) for split, parts in residuals.items()}
    report["reprojection_px"] = {s: statistics(v) for s, v in errors.items()}
    report["reprojection_px"]["all"] = statistics(np.concatenate(list(errors.values())))
    report["image_size"] = [Camera.width, Camera.height]
    report["intrinsics"] = Camera.K.tolist()
    return landmarks


def make_loader(yolo, annotations, split, batch_size=16, rotation_format="quaternion", *, indices=None):
    """Keep evaluation defaults enabled so accidental validation/test augmentation is visible."""
    args = argparse.Namespace(no_spatial_augmentation=True, no_bbox_augmentation=True,
                              no_pixel_augmentation=True) if split == "train" else None
    dataset = HSTDataset(yolo, split, rotation_format, args=args, annotation_dir=annotations)
    return DataLoader(dataset, batch_size=batch_size, sampler=indices, shuffle=False, num_workers=0)


def recover(relative, apparent, boxes):
    t = bbox_relative_translation_to_translation(relative, boxes, Camera)
    return t, get_absolute_orientation(t, apparent)


def check_batch(batch, matrix=False):
    shapes = [(3, 224, 224), (3,), (3, 3) if matrix else (4,), (4,)]
    require(len(batch) == 4, "Expected four output tensors")
    for tensor, shape in zip(batch, shapes):
        require(tensor.shape == (len(batch[0]), *shape) and tensor.dtype == torch.float32
                and torch.isfinite(tensor).all(), f"Invalid batch: {tensor.shape}, {tensor.dtype}")


def model_rgb(image):
    return np.clip(image.permute(1, 2, 0).numpy() * _STD + _MEAN, 0, 1)


def reference_input(rgb, box):
    """Independent pixel reference for the loader's default padded crop."""
    x1, y1, x2, y2 = map(int, box)
    height, width = y2 - y1, x2 - x1
    side = max(height, width)
    square = np.zeros((side, side, 3), dtype=np.float32)
    top, left = (side - height) // 2, (side - width) // 2
    square[top:top + height, left:left + width] = rgb[y1:y2, x1:x2]
    resized = cv2.resize(square, (224, 224), interpolation=cv2.INTER_AREA)
    normalized = (resized - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return square, normalized


def check_pixels(dataset, index, image, box):
    from PIL import Image

    name = dataset.data[index]["filename"]
    with Image.open(dataset._image_paths[name]) as original:
        rgb = np.asarray(original.convert("RGB"), dtype=np.float32) / 255
    square, expected = reference_input(rgb, box)
    require(np.array_equal(dataset.crop_image(rgb, box), square), f"Padding mismatch: {name}")
    error = np.max(np.abs(image.permute(1, 2, 0).numpy() - expected))
    require(error <= LIMITS["normalized_pixel"], f"Normalized input mismatch: {name}")
    return float(error)


def check_geometry(names, rows, boxes, split):
    """Compute reference targets, round trips and distributions for the entire split."""
    t = torch.tensor([rows[n]["hst_translation_m"] for n in names], dtype=torch.float64)
    q = torch.tensor([rows[n]["hst_quaternion_wxyz"] for n in names], dtype=torch.float64)
    raw_boxes = torch.tensor([boxes[n] for n in names], dtype=torch.float64)
    crops = raw_boxes.trunc().float()
    matrices = quaternion_to_rotation_matrix(q)
    orth = (matrices.mT @ matrices - torch.eye(3)).abs().amax().item()
    det = (torch.linalg.det(matrices) - 1).abs().max().item()
    require(max(orth, det) <= LIMITS["rotation_matrix"], f"Invalid rotation in {split}")

    # Match the actual float32 target calculation, including integer crop boundaries.
    relative = translation_to_bbox_relative_translation(t.float(), crops, Camera)
    apparent = get_apparent_orientation(t.float(), q.float())
    recovered_t, recovered_q = recover(relative, apparent, crops)
    distance = (recovered_t.double() - t).norm(dim=1)
    angle = angular_error_deg(q, recovered_q)
    require(distance.max() <= LIMITS["translation_m"] and angle.max() <= LIMITS["rotation_deg"],
            f"Round-trip error too high in {split}")

    metrics = {
        "translation_m": statistics(distance),
        "rotation_deg": statistics(angle),
        "max_quaternion_norm_error": (q.norm(dim=1) - 1).abs().max().item(),
        "max_orthogonality_error": orth,
        "max_determinant_error": det,
        "samples": len(names),
    }
    width, height = (raw_boxes[:, 2:] - raw_boxes[:, :2]).T
    features = {
        "box_width_px": width, "box_height_px": height, "box_area_px2": width * height,
        "box_aspect_ratio": width / height, "distance_m": t.norm(dim=1),
        "relative_x": relative[:, 0], "relative_y": relative[:, 1], "relative_z": relative[:, 2],
    }
    distributions = {name: statistics(values) for name, values in features.items()}
    return metrics, distributions, (relative, apparent, crops)


def loader_indices(split, size, loader_samples, seed, exhaustive):
    """Draw once per split, independent of batch size, worker state and augmentation RNG."""
    if exhaustive or loader_samples >= size:
        return list(range(size))
    rng = np.random.default_rng([seed, SPLITS.index(split)])
    return sorted(rng.choice(size, size=loader_samples, replace=False).tolist())


def check_loader(yolo, annotations, split, batch_size, indices, targets):
    """Decode only selected images, using identical row indices in both representations."""
    loader = make_loader(yolo, annotations, split, batch_size, indices=indices)
    matrix_loader = make_loader(yolo, annotations, split, batch_size, "matrix", indices=indices)
    dataset = loader.dataset
    if split != "train":
        require(dataset.spatial_transformer is None and not dataset._has_pixel_aug,
                f"Evaluation augmentation enabled in {split}")

    relative, apparent, crops = targets
    checked = 0
    pixel_errors = []
    mode = "exhaustive" if len(indices) == len(dataset) else "sampled"
    desc = f"{split}: {mode} loader checks ({len(indices)}/{len(dataset)})"
    with tqdm(total=len(indices), desc=desc, unit="image") as progress:
        for batch, matrix_batch in zip(loader, matrix_loader, strict=True):
            check_batch(batch)
            check_batch(matrix_batch, matrix=True)
            image, target_t, target_q, bbox = batch
            selected = indices[checked:checked + len(image)]
            require(torch.equal(bbox, crops[selected]), f"{split} crop mismatch at offset {checked}")
            torch.testing.assert_close(target_t, relative[selected], rtol=0, atol=1e-6)
            require(angular_error_deg(target_q, apparent[selected]).max() <= LIMITS["rotation_deg"],
                    f"{split} apparent pose mismatch at offset {checked}")
            expected = (image, target_t, quaternion_to_rotation_matrix(target_q), bbox)
            torch.testing.assert_close(tuple(matrix_batch), expected, atol=1e-6, rtol=0)
            for j, index in enumerate(selected):
                pixel_errors.append(check_pixels(dataset, index, image[j], bbox[j]))
                if split != "train":
                    repeated = dataset[index]
                    require(all(torch.equal(tensor[j], again) for tensor, again in zip(batch, repeated)),
                            f"Nondeterministic sample: {dataset.data[index]['filename']}")
            checked += len(image)
            progress.update(len(image))
    require(checked == len(indices), f"Partial loader iteration: {split}")
    return {
        "loader_mode": mode,
        "loader_samples": checked,
        "loader_batches": len(loader),
        "matrix_batch_size": min(batch_size, checked),
        "matrix_checks": checked,
        "pixel_checks": len(pixel_errors),
        "normalized_pixel_max": max(pixel_errors),
        "determinism_checks": checked if split != "train" else 0,
    }


def training_dataset(yolo, annotations, seed, **flags):
    np.random.seed(seed)
    dataset = HSTDataset(yolo, "train", args=argparse.Namespace(**flags), annotation_dir=annotations)
    dataset.spatial_transformer.spatial_transform.set_random_seed(seed)
    dataset._selected_transform.set_random_seed(seed)
    return dataset


def _check_roll(dataset, index, degrees, landmarks):
    # Exercise the actual replay pipeline with a fixed roll in each supported range.
    choice = dataset.spatial_transformer.spatial_transform.transforms[0]
    choice.p = 1.0
    for rotate in choice.transforms:
        rotate.limit = (degrees, degrees)
    row = dataset.data[index]
    name = row["filename"]
    image, relative, apparent, box = dataset[index]
    check_batch([x.unsqueeze(0) for x in (image, relative, apparent, box)])
    t, q = recover(relative[None], apparent[None], box[None])

    affine = cv2.getRotationMatrix2D((Camera.cx, Camera.cy), degrees, 1.0)
    roll = np.eye(3)
    roll[:2, :2] = affine[:, :2]
    true_t = row["hst_translation_m"]
    true_q = row["hst_quaternion_wxyz"]
    translation_error = np.linalg.norm(t[0].numpy() - roll @ true_t)
    require(translation_error <= LIMITS["translation_m"], f"Roll translation mismatch: {name}")
    expected_rotation = torch.from_numpy(roll) @ quaternion_to_rotation_matrix(
        torch.tensor(true_q, dtype=torch.float64)
    )
    angle = angular_error_deg(q[0], rotation_matrix_to_quaternion(expected_rotation)).item()
    require(angle <= LIMITS["rotation_deg"], f"Roll orientation mismatch: {name}")
    before = project(landmarks, true_t, true_q)
    expected = before @ affine[:, :2].T + affine[:, 2]
    actual = project(landmarks, t[0], q[0])
    residuals = np.linalg.norm(actual - expected, axis=1)
    require(residuals.max() <= LIMITS["roll_projection_px"], f"Roll projection mismatch: {name}")

    x1, y1, x2, y2 = dataset.bbox_data[name]
    corners = np.array([[x, y, 1] for x in (x1, x2) for y in (y1, y2)]) @ affine.T
    bounds = np.clip([corners.min(0), corners.max(0)], 0, [Camera.width, Camera.height])
    # Albumentations may round a corner across a pixel boundary in float32.
    require(np.max(np.abs(box.numpy() - bounds.flatten())) <= 1.0001, f"Roll box mismatch: {name}")
    rgb = dataset._load_image_optimized(dataset._image_paths[name])
    rotated = cv2.warpAffine(rgb, affine, (Camera.width, Camera.height))
    _, reference = reference_input(rotated, box)
    pixel_error = np.abs(image.permute(1, 2, 0).numpy() - reference).max()
    require(pixel_error <= LIMITS["normalized_pixel"], f"Rotated pixels mismatch: {name}")
    return residuals, translation_error, angle, pixel_error


def check_augmentation(yolo, annotations, landmarks, seed):
    clean = make_loader(yolo, annotations, "train").dataset
    indices = np.random.default_rng(seed).choice(len(clean), size=min(12, len(clean)), replace=False)
    rolls = training_dataset(yolo, annotations, seed, no_bbox_augmentation=True, no_pixel_augmentation=True)
    trials = [(int(i), deg) for deg in (17, 183) for i in indices]
    results = [_check_roll(rolls, i, deg, landmarks)
               for i, deg in tqdm(trials, desc="Controlled camera rolls", unit="trial")]
    residuals, translation, angles, pixels = zip(*results)
    changes = {}
    for mode in ("box", "standard", "domain_gap"):
        augmented = training_dataset(
            yolo, annotations, seed, no_spatial_augmentation=True, no_bbox_augmentation=mode != "box",
            no_pixel_augmentation=mode == "box", domain_gap_pixel_augmentation=mode == "domain_gap",
        )
        changed = 0
        for i in tqdm(np.resize(indices, 12), desc=f"Augmentation: {mode}", unit="trial"):
            original, _, expected_q, original_box = clean[int(i)]
            image, relative, apparent, box = augmented[int(i)]
            check_batch([x[None] for x in (image, relative, apparent, box)])
            require(torch.equal(apparent, expected_q), f"Unexpected orientation change: {mode}")
            absolute = torch.tensor(clean.data[int(i)]["hst_translation_m"])
            expected_t = translation_to_bbox_relative_translation(absolute[None], box[None], Camera)[0]
            torch.testing.assert_close(relative, expected_t, atol=1e-6, rtol=0)
            if mode == "box":
                check_pixels(augmented, int(i), image, box)
                changed += int(not torch.equal(box, original_box))
            else:
                require(torch.equal(box, original_box), f"Unexpected box change: {mode}")
                changed += int(not torch.equal(image, original))
        require(changed > 0, f"No changes observed in 12 {mode} trials")
        changes[mode] = changed
    return {
        "roll_angles_deg": [17, 183], "roll_samples": len(results),
        "roll_projection_px": statistics(np.concatenate(residuals)),
        "roll_rotation_deg": statistics(angles),
        "roll_translation_m": statistics(translation), "roll_normalized_pixel_max": float(max(pixels)),
        "trials_per_mode": 12, "changed_samples": changes,
    }


def validate_dataset(root, yolo, annotations, batch_size=16, seed=42, loader_samples=100, exhaustive=False):
    """Run on CPU. Return a JSON-serializable report, including failure diagnostics."""
    report = {"status": "failed", "seed": seed, "tolerances": LIMITS}
    report["loader_sampling"] = {"exhaustive": exhaustive, "samples_per_split": loader_samples}
    try:
        require(isinstance(loader_samples, int) and loader_samples > 0, "loader_samples must be positive")
        require(batch_size > 0, "batch_size must be positive")
        images, rows, boxes = check_integrity(yolo, annotations, report)
        landmarks = check_ground_truth(root, yolo, images, rows, boxes, report)
        report["validation"] = {}
        report["distributions"] = {}
        # Finish all pose checks before any loader iteration. JSON order is HSTDataset's index order.
        targets = {}
        report["coverage"] = {}
        for split in tqdm(SPLITS, desc="Exhaustive pose round trips", unit="split"):
            names = [name for name in rows if images[name][0] == split]
            metrics, features, targets[split] = check_geometry(names, rows, boxes, split)
            report["validation"][split] = metrics
            report["distributions"][split] = features
            report["coverage"][split] = {
                "exhaustive": {
                    "images_and_annotations": len(names),
                    "original_png_comparisons": len(names),
                    "source_poses_and_boxes": len(names),
                    "quaternions_and_rotation_matrices": len(names),
                    "reprojection_images": len(names),
                    "in_frame_landmarks": report["reprojection_px"][split]["count"],
                    "translation_round_trips": len(names),
                    "rotation_round_trips": len(names),
                }
            }

        for split in SPLITS:
            size = report["images"][split]
            indices = loader_indices(split, size, loader_samples, seed, exhaustive)
            checks = check_loader(yolo, annotations, split, batch_size, indices, targets[split])
            report["validation"][split].update(checks)
            report["coverage"][split]["loader"] = {
                "mode": checks["loader_mode"],
                "batching_and_tensor_checks": checks["loader_samples"],
                "box_and_pose_targets": checks["loader_samples"],
                "crop_padding_resize_normalization": checks["pixel_checks"],
                "quaternion_and_matrix": checks["matrix_checks"],
                "determinism": checks["determinism_checks"],
            }
        report["augmentation"] = check_augmentation(yolo, annotations, landmarks, seed)
        report["status"] = "passed"
    except (OSError, KeyError, ValueError, TypeError, RuntimeError, AssertionError, IndexError, cv2.error) as exc:
        if not report.get("missing_or_invalid_samples"):
            report["missing_or_invalid_samples"] = None  # The full count is unknown after an early failure.
        report["error"] = f"{type(exc).__name__}: {exc}"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Raw DLVS3-HST root")
    parser.add_argument("--yolo", type=Path, required=True, help="Existing YOLO dataset root")
    parser.add_argument("--annotations", type=Path, help="FastPose-ViT JSON directory (default: --yolo)")
    parser.add_argument("--report", type=Path, help="New report file, never overwritten")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loader-samples", type=int, default=100,
                        help="Maximum images per split for loader checks (default: 100)")
    parser.add_argument("--exhaustive", action="store_true",
                        help="Run loader checks on every image. Geometry and integrity always use all images.")
    args = parser.parse_args()
    if args.report and args.report.exists():
        parser.error(f"Report already exists: {args.report}")
    result = validate_dataset(args.root, args.yolo, args.annotations or args.yolo,
                              args.batch_size, args.seed, args.loader_samples, args.exhaustive)
    text = json.dumps(result, indent=2, allow_nan=False)
    print(text)
    if args.report:
        with args.report.open("x", encoding="utf-8") as handle:
            handle.write(text + "\n")
    if result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
