"""Cache existing HST predictions, tune on validation, evaluate on held-out test."""

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import product
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter_ns

import cv2
import numpy as np

from src.pnp import solve_pnp
from src.pnp_ransac import RansacConfig, refine_ransac, solve_ransac
from src.prepare_hst_yolo import frames_from

METHODS = ("iterative", "ransac", "ransac_lm")
SEED = 42
THRESHOLDS = (2.0, 4.0, 8.0, 12.0, 20.0)
ITERATIONS = (100, 300, 1000)
CONFIDENCES = (0.95, 0.99, 0.999)
PREDICTION_SETTINGS = {"imgsz": 640, "batch": 8, "conf": 0.25}
COUNT = 1000


@dataclass(frozen=True)
class Cache:
    ids: np.ndarray
    source_ids: np.ndarray
    xy: np.ndarray
    status: np.ndarray
    rotations: np.ndarray
    translations: np.ndarray
    model: np.ndarray
    K: np.ndarray
    provenance: dict


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def code_revision():
    repo = Path(__file__).resolve().parents[1]
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def matrix4(values):
    return np.array([[values[f"M{i}{j}"] for j in range(1, 5)] for i in range(1, 5)],
                    dtype=np.float64)


def ground_truth_pose(frame):
    # Match the existing 10K notebook: row-vector metadata to OpenCV camera axes.
    relative = matrix4(frame["TargetTransform"]) @ matrix4(frame["CameraTransform"])
    flip = np.diag([1.0, -1.0, -1.0])
    return flip @ relative[:3, :3].T, flip @ relative[3, :3]


def match_frames(raw, dataset, paths):
    by_key, by_stem = {}, defaultdict(list)
    metadata_files = sorted(raw.glob("*_metadata.json"))
    if not metadata_files:
        raise ValueError(f"No *_metadata.json files in {raw}")
    for path in metadata_files:
        for i, frame in enumerate(frames_from(read_json(path))):
            key = path.name, i
            by_key[key] = frame
            stem = Path(str(frame["ImagePath"]).replace("\\", "/")).stem
            by_stem[stem].append(key)
    mapping = dataset / "filename_map.json"
    renamed = read_json(mapping) if mapping.exists() else {}
    for image in paths:
        if image.stem in renamed:
            entry = renamed[image.stem]
            key = entry["metadata"], entry["frame_index"]
        else:
            matches = by_stem[image.stem]
            if len(matches) != 1:
                raise ValueError(f"Cannot uniquely match {image.name}: {matches}")
            key = matches[0]
        yield f"{key[0]}:{key[1]}", by_key[key]


def check_geometry(frames, model, K):
    errors = []
    for frame in frames:
        R, t = ground_truth_pose(frame)
        rvec, _ = cv2.Rodrigues(R)
        projected = cv2.projectPoints(model, rvec, t, K, None)[0].reshape(37, 2)
        annotated = np.array([[p["X"], p["Y"]] for p in frame["TargetKeypoints"]])
        valid = np.isfinite(annotated).all(axis=1) & np.isfinite(projected).all(axis=1)
        valid &= ((annotated >= 0) & (annotated < 1024)).all(axis=1)
        errors.extend(np.linalg.norm(projected[valid] - annotated[valid], axis=1))
    if not errors or np.median(errors) > 2:
        raise ValueError("Ground-truth reprojection check failed; verify image mapping and transforms")
    return float(np.median(errors))


def cache_predictions(args):
    folder = args.dataset / "images" / args.split
    paths = sorted(folder.glob("*.png"))
    if len(paths) != COUNT:
        raise ValueError(f"Expected {COUNT} existing PNGs in {folder}, found {len(paths)}")
    if not args.weights.is_file():
        raise FileNotFoundError(f"Frozen YOLO checkpoint not found: {args.weights}")
    if not args.raw.is_dir():
        raise FileNotFoundError(f"Raw HST metadata directory not found: {args.raw}")
    if args.output.exists() or args.output.suffix != ".npz":
        raise ValueError("Choose a new .npz cache path")
    K = np.asarray(read_json(args.raw / "_CameraIntrinsicMatrix.json"), dtype=np.float64)
    model = np.array([[p["X"], p["Y"], p["Z"]]
                      for p in read_json(args.raw / "_HST_Keypoints.json")], dtype=np.float64)
    if K.shape != (3, 3) or model.shape != (37, 3) or not (
        np.isfinite(K).all() and np.isfinite(model).all()
    ):
        raise ValueError("Invalid HST camera matrix or model keypoints")
    source_ids, frames = zip(*match_frames(args.raw, args.dataset, paths), strict=True)
    if len(set(source_ids)) != len(paths):
        raise ValueError("Duplicate original frame in the split")
    median_px = check_geometry(frames, model, K)
    rotations, translations = zip(*(ground_truth_pose(frame) for frame in frames), strict=True)

    from ultralytics import YOLO, __version__ as ultralytics_version

    positions = {path.name: i for i, path in enumerate(paths)}
    seen = set()
    xy = np.full((len(paths), 37, 2), np.nan)
    status = np.full(len(paths), "no_detection", dtype="<U20")
    device = int(args.device) if args.device.isdecimal() else args.device
    detector = YOLO(str(args.weights))
    for result in detector.predict(source=str(folder), device=device, stream=True,
                                   save=False, verbose=False, **PREDICTION_SETTINGS):
        i = positions[Path(result.path).name]
        if i in seen:
            raise ValueError(f"Duplicate YOLO result for {result.path}")
        seen.add(i)
        if result.keypoints is None or not len(result.keypoints.xy):
            continue
        coords = result.keypoints.xy[0].cpu().numpy()
        if coords.shape == (37, 2) and np.isfinite(coords).all():
            xy[i] = coords
            status[i] = "ok"
        else:
            status[i] = "invalid_keypoints"
    if len(seen) != len(paths):
        raise ValueError(f"YOLO returned {len(seen)} results for {len(paths)} images")

    provenance = {
        "split": args.split, "weights_sha256": digest(args.weights),
        "weights_filename": args.weights.name, "prediction_settings": PREDICTION_SETTINGS,
        "ultralytics": ultralytics_version, "device": str(device), "git_commit": code_revision(),
        "gt_median_reprojection_px": median_px,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, ids=np.array(list(positions)), source_ids=np.array(source_ids),
                        xy=xy, status=status, rotations=rotations, translations=translations,
                        model=model, K=K, provenance=json.dumps(provenance))
    print(f"{args.output}: {dict(Counter(status))}; ground-truth reprojection {median_px:.4f} px")


def load_cache(path, split):
    with np.load(path, allow_pickle=False) as data:
        cache = Cache(*(data[field] for field in (
            "ids", "source_ids", "xy", "status", "rotations", "translations", "model", "K")),
            json.loads(data["provenance"].item()))
    n = len(cache.ids)
    shapes = (cache.ids.shape, cache.source_ids.shape, cache.xy.shape, cache.status.shape,
              cache.rotations.shape, cache.translations.shape, cache.model.shape, cache.K.shape)
    if (cache.provenance["split"] != split or n != COUNT or
        shapes != ((n,), (n,), (n, 37, 2), (n,), (n, 3, 3), (n, 3), (37, 3), (3, 3))
        or len(set(cache.ids)) != n or len(set(cache.source_ids)) != n
        or not set(cache.status) <= {"ok", "no_detection", "invalid_keypoints"}
        or not all(np.isfinite(x).all() for x in (
            cache.xy[cache.status == "ok"], cache.rotations, cache.translations, cache.model, cache.K))):
        raise ValueError(f"Invalid {split} cache: {path}")
    return cache


def rotation_error(pred, true):
    cos = (np.trace(pred @ true.T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def timed(call):
    started = perf_counter_ns()
    try:
        result = call()
        if result is None:
            return None, (perf_counter_ns() - started) / 1e6, "solver_failed"
        if not all(np.isfinite(x).all() for x in result[0]):
            return None, (perf_counter_ns() - started) / 1e6, "nonfinite_pose"
    except cv2.error:
        return None, (perf_counter_ns() - started) / 1e6, "opencv_error"
    return result, (perf_counter_ns() - started) / 1e6, "ok"


def ransac_fit(xy, model, K, config):
    fit = solve_ransac(xy, model, K, config)
    return None if fit is None else (fit.pose(), fit)


def lm_fit(xy, model, K, fit):
    refined = refine_ransac(xy, model, K, fit)
    return None if refined is None else (refined.pose(), refined)


def compare(cache, config, baseline=True, refinement=True):
    # OpenCV and the sweep both use a fixed order; only the solver is timed.
    cv2.setNumThreads(1)
    rows = []
    for i, image in enumerate(cache.ids):
        xy, model, K = cache.xy[i], cache.model, cache.K

        def record(method, result=None, ms=None, status=None, inliers=None):
            translation, rotation = None, None
            if result is not None:
                R, t = result[0]
                translation = float(np.linalg.norm(t - cache.translations[i]))
                rotation = rotation_error(R, cache.rotations[i])
            rows.append(dict(image=str(image), method=method, status=status,
                             translation_m=translation, rotation_deg=rotation,
                             inliers=inliers, runtime_ms=ms))

        if cache.status[i] != "ok":
            methods = (*(("iterative",) if baseline else ()), "ransac",
                       *(("ransac_lm",) if refinement else ()))
            for method in methods:
                record(method, status=str(cache.status[i]))
            continue
        if baseline:
            def iterative():
                pose = solve_pnp(xy, model, K)
                return None if pose is None else (pose, None)

            record("iterative", *timed(iterative))
        cv2.setRNGSeed(SEED + i)
        base, ms, status = timed(lambda: ransac_fit(xy, model, K, config))
        n = len(base[1].inliers) if base is not None else None
        record("ransac", base, ms, status, n)
        if refinement:
            if base is None:
                record("ransac_lm", ms=ms, status="ransac_" + status)
            else:
                refined, lm_ms, lm_status = timed(lambda: lm_fit(xy, model, K, base[1]))
                record("ransac_lm", refined, ms + lm_ms, lm_status, n)
    return rows


def summary(rows):
    ok = [r for r in rows if r["status"] == "ok"]
    counts = dict(Counter(r["status"] for r in rows))
    stats = dict(images=len(rows), successes=len(ok), success_rate=len(ok) / len(rows),
                 status_counts=counts)
    for metric in ("translation_m", "rotation_deg"):
        v = [r[metric] for r in ok]
        for label, fn in (("mean", np.mean), ("median", np.median),
                          ("p90", lambda x: np.quantile(x, 0.90))):
            stats[f"{label}_{metric}"] = float(fn(v)) if v else None
    for field in ("runtime_ms", "inliers"):
        cohort = rows if field == "runtime_ms" else ok
        v = [r[field] for r in cohort if r[field] is not None]
        stats[f"mean_{field}"] = float(np.mean(v)) if v else None
    for meters, degrees in ((1, 10), (5, 30)):
        stats[f"failed_or_over_{meters}m_{degrees}deg"] = len(rows) - sum(
            r["translation_m"] <= meters and r["rotation_deg"] <= degrees for r in ok)
    return stats


def geometry_hash(cache):
    return hashlib.sha256(cache.K.tobytes() + cache.model.tobytes()).hexdigest()


def tune(args):
    cache = load_cache(args.cache, "val")
    if not np.any(cache.status == "ok"):
        raise ValueError("Validation cache contains no usable predictions")
    sweep = []
    for px, iterations, confidence in product(THRESHOLDS, ITERATIONS, CONFIDENCES):
        cfg = RansacConfig(px, iterations, confidence)
        stats = summary(compare(cache, cfg, baseline=False, refinement=False))
        sweep.append(dict(config=asdict(cfg), metrics=stats))

    def rank(candidate):
        stats, cfg = candidate["metrics"], candidate["config"]

        def tail(key):
            value = stats[key]
            return value if value is not None else float("inf")

        return (stats["failed_or_over_1m_10deg"], stats["failed_or_over_5m_30deg"],
                -stats["successes"], tail("p90_translation_m") + tail("p90_rotation_deg") / 10,
                cfg["iterations"], cfg["reprojection_px"], cfg["confidence"])

    chosen = min(sweep, key=rank)
    if not chosen["metrics"]["successes"]:
        raise ValueError("All validation RANSAC configurations failed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, {
        "config": chosen["config"], "validation_provenance": cache.provenance,
        "validation_cache_sha256": digest(args.cache), "validation_source_ids": cache.source_ids.tolist(),
        "geometry_sha256": geometry_hash(cache), "seed": SEED, "opencv": cv2.__version__,
        "sweep": sweep,
    })
    print(json.dumps(chosen, indent=2))


def paired(by_method, reference, variant):
    base = {r["image"]: r for r in by_method[reference]}
    other = {r["image"]: r for r in by_method[variant]}
    out = {"reference": reference, "variant": variant,
           "lost_success": [i for i in base if base[i]["status"] == "ok" and other[i]["status"] != "ok"],
           "gained_success": [i for i in base if base[i]["status"] != "ok" and other[i]["status"] == "ok"]}
    ids = [i for i in base if base[i]["status"] == other[i]["status"] == "ok"]
    out["common_successes"] = len(ids)
    for metric in ("translation_m", "rotation_deg"):
        changes = sorted((other[i][metric] - base[i][metric], i) for i in ids)

        def example(item):
            delta, i = item
            return {"image": i, "reference": base[i][metric],
                    "variant": other[i][metric], "delta": delta}
        v = np.array([delta for delta, _ in changes])
        tol = 1e-6
        out[metric] = {
            "improved": int((v < -tol).sum()), "worsened": int((v > tol).sum()),
            "unchanged": int((np.abs(v) <= tol).sum()),
            "median_delta": float(np.median(v)) if len(v) else None,
            "mean_delta": float(np.mean(v)) if len(v) else None,
            "most_improved": [example(x) for x in changes if x[0] < -tol][:5],
            "most_worsened": [example(x) for x in reversed(changes) if x[0] > tol][:5],
        }
    return out


def evaluate(args):
    cache = load_cache(args.cache, "test")
    frozen = read_json(args.selection)
    if frozen["validation_provenance"]["split"] != "val" or set(
        frozen["validation_source_ids"]
    ).intersection(cache.source_ids):
        raise ValueError("Validation and test must not share original frames")
    if frozen["geometry_sha256"] != geometry_hash(cache):
        raise ValueError("Validation and test geometry differ")
    for key in ("weights_sha256", "prediction_settings", "ultralytics", "device"):
        if cache.provenance[key] != frozen["validation_provenance"][key]:
            raise ValueError(f"Validation and test prediction provenance differs: {key}")
    if frozen["opencv"] != cv2.__version__ or frozen["seed"] != SEED:
        raise ValueError("Evaluate with the same OpenCV version and RNG seed used for tuning")
    config = RansacConfig(**frozen["config"])
    if args.output.exists():
        raise FileExistsError(f"Choose a new results directory: {args.output}")

    rows = compare(cache, config)
    by_method = {m: [r for r in rows if r["method"] == m] for m in METHODS}
    metrics = {m: summary(records) for m, records in by_method.items()}
    paired_results = [paired(by_method, a, b) for a, b in (
        ("iterative", "ransac"), ("iterative", "ransac_lm"), ("ransac", "ransac_lm"))]
    args.output.mkdir(parents=True)
    write_json(args.output / "report.json", dict(
        metrics=metrics, comparisons=paired_results, config=asdict(config),
        test_provenance=cache.provenance, test_cache_sha256=digest(args.cache),
        validation_selection_sha256=digest(args.selection), opencv=cv2.__version__,
        numpy=np.__version__, python=platform.python_version(), host=platform.platform(),
        processor=platform.processor(), git_commit=code_revision(), seed=SEED))
    (args.output / "validation_selection.json").write_bytes(args.selection.read_bytes())
    with (args.output / "per_image.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    columns = ("mean_translation_m", "median_translation_m", "p90_translation_m",
               "mean_rotation_deg", "median_rotation_deg", "p90_rotation_deg",
               "success_rate", "mean_inliers", "mean_runtime_ms")
    labels = ("Mean T (m)", "Median T (m)", "P90 T (m)", "Mean R (°)", "Median R (°)",
              "P90 R (°)", "Success", "Mean inliers", "Mean solver (ms)")
    lines = ["| Method | " + " | ".join(labels) + " |", "| " + " | ".join(["---"] * 10) + " |"]
    for method, stats in metrics.items():
        def cell(key):
            value = stats[key]
            if value is None:
                return "NA"
            return f"{value:.2%}" if key == "success_rate" else f"{value:.4f}"
        lines.append(f"| {method} | " + " | ".join(map(cell, columns)) + " |")
    table = "\n".join(lines)
    print(table)
    lines += ["", "## Paired comparisons", "",
              "Delta = variant minus reference; negative values favor the variant."]
    for item in paired_results:
        lines += ["", f"### {item['variant']} vs. {item['reference']}", "",
                  f"- Common successes: {item['common_successes']}; "
                  f"lost poses: {len(item['lost_success'])}; "
                  f"recovered poses: {len(item['gained_success'])}."]
        for key, label in (("translation_m", "Translation (m)"), ("rotation_deg", "Rotation (°)")):
            stat = item[key]
            if not item["common_successes"]:
                continue
            lines.append(f"- {label}: {stat['improved']} improved, {stat['worsened']} worsened, "
                         f"{stat['unchanged']} unchanged. Mean delta {stat['mean_delta']:+.4f}; "
                         f"median delta {stat['median_delta']:+.4f}.")
            for key, title in (("most_improved", "largest improvement"), ("most_worsened", "largest worsening")):
                if stat[key]:
                    example = stat[key][0]
                    lines.append(f"  - {title}: `{example['image']}` "
                                 f"({example['reference']:.4f} → {example['variant']:.4f}).")
    (args.output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cache = commands.add_parser("cache", help="Run frozen YOLO once for one existing split")
    cache.add_argument("--split", choices=("val", "test"), required=True)
    cache.add_argument("--device", default="0")
    for arg in ("dataset", "raw", "weights", "output"):
        cache.add_argument(f"--{arg}", type=Path, required=True)
    cache.set_defaults(run=cache_predictions)
    tuning = commands.add_parser("tune", help="Choose one configuration on validation only")
    for arg in ("cache", "output"):
        tuning.add_argument(f"--{arg}", type=Path, required=True)
    tuning.set_defaults(run=tune)
    test = commands.add_parser("evaluate", help="Compare three methods on the fixed test set")
    for arg in ("cache", "selection", "output"):
        test.add_argument(f"--{arg}", type=Path, required=True)
    test.set_defaults(run=evaluate)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
