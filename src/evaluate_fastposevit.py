"""Evaluate a trusted FastPose-ViT best.pt with ground-truth landmark crops.

Run from the repository root with python -m src.evaluate_fastposevit --help.
Poses map target coordinates to OpenCV camera coordinates (metres, wxyz).
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .fastposevit import FastPoseViT, get_rotation_matrix
from .fastposevit_camera import Camera
from .fastposevit_utils import (bbox_relative_translation_to_translation, get_absolute_orientation,
                                quaternion_to_rotation_matrix, rotation_matrix_to_quaternion)
from .hst_dataset import HSTDataset
from .preprocess_fastposevit import calibration
from .train_fastposevit import pose_errors


class TestImages(HSTDataset):
    def __getitem__(self, index):
        return self.data[index]["filename"], *super().__getitem__(index)


def prediction_row(output, target, rotation, bbox, annotation):
    # Score one image at a time: validation rejects an entire batch if any pose is invalid.
    u, raw = output.split((3, 6), dim=1) if isinstance(output, torch.Tensor) else output
    u, raw = u.float(), raw.float()
    t = bbox_relative_translation_to_translation(u, bbox, Camera)
    try:
        errors, flags = pose_errors((u, raw), target, rotation, bbox)
    except FloatingPointError:  # Overflow during reconstruction of a finite network output.
        errors, flags = None, {"nonfinite_error": 1}
    valid = errors is not None
    row = dict(filename=annotation["filename"], valid=valid,
               invalid_reason=",".join(k for k, v in flags.items() if v and k != "invalid_samples"))
    gt = annotation["hst_translation_m"]
    q = [None] * 4
    if valid:
        q = get_absolute_orientation(t, rotation_matrix_to_quaternion(get_rotation_matrix(raw)))[0].tolist()
    for prefix, values in (("gt_t", gt), ("pred_t", t[0].tolist()),
                           ("gt_q", annotation["hst_quaternion_wxyz"]), ("pred_q", q)):
        axes = "xyz" if prefix.endswith("t") else "wxyz"
        row.update({f"{prefix}{axis}": value if value is not None and math.isfinite(value) else None
                    for axis, value in zip(axes, values)})
    distance, angle, relative = errors[0].tolist() if valid else (None, None, None)
    row.update(gt_distance_m=float(np.linalg.norm(gt)), translation_m=distance,
               rotation_deg=math.degrees(angle) if valid else None, relative_translation=relative,
               pose_score=relative + angle if valid else None)
    return row


def summarize(rows):
    valid = [r for r in rows if r["valid"]]
    result = dict(images=len(rows), valid=len(valid), invalid=len(rows) - len(valid),
                  invalid_percent=100 * (len(rows) - len(valid)) / len(rows))
    metrics = {}
    for key in ("translation_m", "rotation_deg"):
        a = np.array([r[key] for r in valid])
        metrics[key] = dict(zip(("mean", "median", "std", "rmse", "p90", "p95"),
                                (a.mean(), np.median(a), a.std(), np.sqrt(np.mean(a**2)),
                                 *np.percentile(a, [90, 95])) if len(a) else [None] * 6))
    for key in ("relative_translation", "pose_score"):
        metrics["mean_" + key] = np.mean([r[key] for r in valid]) if valid else None
    result["valid_predictions_only"] = metrics
    result["full_split_pose_score"] = metrics["mean_pose_score"] if len(valid) == len(rows) else None
    return result


@torch.inference_mode()
def evaluate(model, dataset, size, workers, device, warmup=10):
    model.eval()
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=workers)
    cuda = device.type == "cuda"
    dummy = torch.zeros(1, 3, size, size, device=device)
    for _ in tqdm(range(warmup), desc="Model warm-up"):
        model(dummy)
    del dummy
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    records = {r["filename"]: r for r in dataset.data}
    rows, durations = [], []
    start = time.perf_counter()
    for names, image, target, rotation, bbox in tqdm(loader, desc="Test images", unit="image"):
        image = image.to(device)
        if cuda:
            torch.cuda.synchronize(device)
        before = time.perf_counter()
        output = model(image)
        if cuda:
            torch.cuda.synchronize(device)
        durations.append(time.perf_counter() - before)
        # Match validation's float32 geometry; transfers and decoding are outside the forward timer.
        target, rotation, bbox = (v.to(device) for v in (target, rotation, bbox))
        rows.append(prediction_row(output, target, rotation, bbox, records[names[0]]))
    elapsed = time.perf_counter() - start
    if len(rows) != len(records) or {r["filename"] for r in rows} != records.keys():
        raise ValueError("Evaluation coverage disagrees with the test manifest")
    ms = np.asarray(durations) * 1000
    perf = dict(device=str(device), gpu=torch.cuda.get_device_name(device) if cuda else None,
                precision="float32", batch_size=1, warmup_forwards=warmup, timed_forwards=len(rows),
                total_parameters=sum(p.numel() for p in model.parameters()),
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                model_latency_mean_ms=ms.mean(), model_latency_median_ms=np.median(ms),
                model_latency_p95_ms=np.percentile(ms, 95), model_images_per_s=len(rows)/sum(durations),
                end_to_end_seconds=elapsed, end_to_end_mean_ms=1000*elapsed/len(rows),
                end_to_end_images_per_s=len(rows)/elapsed,
                peak_cuda_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20 if cuda else None)
    return rows, perf


def plots(rows, out, image_dir, landmarks):
    valid = sorted((r for r in rows if r["valid"]), key=lambda r: r["pose_score"])
    coverage = f"{len(valid)} valid of {len(rows)} test images"
    for key, label in (("translation_m", "Translation error (m)"), ("rotation_deg", "Rotation error (deg)")):
        values = np.asarray([r[key] for r in valid])
        for kind in ("distribution", "cdf", "versus_distance"):
            fig, ax = plt.subplots(layout="constrained")
            if kind == "distribution":
                ax.hist(values, bins=30)
                ax.set(xlabel=label, ylabel="Images")
            elif kind == "cdf":
                if len(values):
                    x = np.sort(values)
                    ax.step(np.r_[x[0], x], np.arange(len(x)+1)/len(x), where="post")
                ax.set(xlabel=label, ylabel="Cumulative fraction", ylim=(0, 1.02))
            else:
                ax.scatter([r["gt_distance_m"] for r in valid], values, s=12, alpha=0.6)
                ax.set(xlabel="Ground-truth distance (m)", ylabel=label)
            ax.set_title(coverage)
            fig.savefig(out / f"{key}_{kind}.png", dpi=150)
            plt.close(fig)

    examples = [valid[i] for i in sorted({0, len(valid)//2, len(valid)-1})] if valid else []
    invalid = next((r for r in rows if not r["valid"]), None)
    if invalid:
        examples.append(invalid)
    fig, axes = plt.subplots(len(examples), 1, figsize=(7, 6*len(examples)), squeeze=False, layout="constrained")
    for row, ax in zip(examples, axes[:, 0]):
        with Image.open(image_dir / row["filename"]) as image:
            ax.imshow(image, cmap="gray")
            ax.set(xlim=(-0.5, image.width-0.5), ylim=(image.height-0.5, -0.5))
        for prefix, marker, color in (("gt", "o", "lime"), ("pred", "+", "red")):
            if prefix == "pred" and not row["valid"]:
                continue
            t = np.array([row[f"{prefix}_t{axis}"] for axis in "xyz"])
            q = torch.tensor([row[f"{prefix}_q{axis}"] for axis in "wxyz"], dtype=torch.float64)
            xyz = landmarks @ quaternion_to_rotation_matrix(q).numpy().T + t
            uvz = xyz[xyz[:, 2] > 0] @ Camera.K.numpy().T
            ax.scatter(uvz[:, 0]/uvz[:, 2], uvz[:, 1]/uvz[:, 2], marker=marker, c=color, s=18,
                       label="Ground truth" if prefix == "gt" else "Prediction")
        detail = f"pose score {row['pose_score']:.4g}" if row["valid"] else row["invalid_reason"]
        ax.set_title(f"{row['filename']} | {detail}")
        ax.legend()
        ax.axis("off")
    fig.savefig(out / "pose_projections.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "dataset-root", "annotation-dir", "raw-root", "output-dir"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--expected-count", type=int, default=1000, help="Override only for a separate test fixture")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    _, landmarks = calibration(args.raw_root)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    size = config["image_size"]
    dataset = TestImages(args.dataset_root, split="test", rotation_format="matrix", img_size=(size, size),
                         annotation_dir=args.annotation_dir)
    if len(dataset) != args.expected_count:
        raise ValueError(f"Expected {args.expected_count} distinct test images, found {len(dataset)}")
    model = FastPoseViT(config["backbone"], 0, 0, 3, 6, merge_outputs=config["merge_outputs"], no_mlp=True,
                        nb_class_tokens=config["nb_class_tokens"], pretrained=False)
    model.load_state_dict(state.pop("model"), strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    rows, performance = evaluate(model, dataset, size, args.workers, device)
    report = dict(checkpoint=str(args.checkpoint), best_epoch=state["epoch"], training_config=config,
                  annotation_file=str(dataset.json_path), bounding_boxes="ground-truth projected landmarks",
                  camera_frame="OpenCV target-to-camera, metres, quaternion wxyz", torch_version=str(torch.__version__),
                  metrics=summarize(rows), performance=performance)
    with (out / "test_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plots(rows, out, args.dataset_root / "images/test", landmarks)
    (out / "test_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2), flush=True)
    print(f"Saved evaluation to {out}", flush=True)


if __name__ == "__main__":
    main()
