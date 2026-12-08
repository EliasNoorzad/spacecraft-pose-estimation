# RANSAC-PnP experiment on the existing DLVS3-HST 10K split

**Status:** Implemented and tested with generated correspondences and a mocked
detector. No HST results are reported here: the original data and trained
checkpoint are external to GitHub. Do not interpret software tests as an
accuracy or runtime comparison on HST.

## Run on the original experiment inputs

[Open the new Colab notebook](https://colab.research.google.com/github/EliasNoorzad/spacecraft-pose-estimation/blob/main/notebooks/pnp_ransac_evaluation_10k.ipynb).
It reads the original Drive paths used by the existing 10K evaluation and saves
this experiment to a separate results directory. It does not retrain the
detector, change labels, or rebuild the split.

For a shell or a Colab terminal, run from the repository root with OpenCV 4.x,
NumPy, Pillow and Ultralytics installed. The solver tests use OpenCV 4.12.0 and
NumPy 2.2.6. Use the same Ultralytics installation and inference device for both
prediction passes.

```bash
HST=/content/drive/MyDrive/HST
DATASET=/content/hst_yolo_pose_10k  # Existing extracted hst_yolo_pose_10k.zip
RAW="$HST/DLVS3-HST"
WEIGHTS="$HST/HST_YOLO_Runs/hst_pose_10k_sigma_010/weights/best.pt"
RUN="$HST/ransac_pnp_10k_$(date -u +%Y%m%dT%H%M%SZ)"

python -m scripts.evaluate_hst_ransac cache --split val --dataset "$DATASET" \
    --raw "$RAW" --weights "$WEIGHTS" --device 0 --output "$RUN/val.npz"
python -m scripts.evaluate_hst_ransac tune --cache "$RUN/val.npz" \
    --output "$RUN/selection.json"
python -m scripts.evaluate_hst_ransac cache --split test --dataset "$DATASET" \
    --raw "$RAW" --weights "$WEIGHTS" --device 0 --output "$RUN/test.npz"
python -m scripts.evaluate_hst_ransac evaluate --cache "$RUN/test.npz" \
    --selection "$RUN/selection.json" --output "$RUN/test_results"
```

The required data are `images/val` and `images/test` from the existing processed
dataset, its `filename_map.json` if present, the original metadata JSON files,
`_CameraIntrinsicMatrix.json`, `_HST_Keypoints.json`, and the exact 10K checkpoint
above. Alternatively, the two prediction caches produced by this script are
sufficient to tune and evaluate on CPU; they already contain geometry and ground
truth. The existing `pnp_test_10k.csv` alone is not sufficient because it contains
pose errors rather than the predicted 2D coordinates.

## Method and ranking

- The baseline calls the original `src/pnp.py` unchanged. The cache matches the
  existing notebook's first-detection policy and inference settings
  (`imgsz=640`, `batch=8`, `conf=0.25`). All methods receive the same 37
  original-image pixel coordinates in model-point order. No landmark confidence
  cutoff is applied.
- The script reuses the preprocessing frame traversal and filename mapping and
  reproduces the notebook's ground-truth conversion: row-vector
  `TargetTransform @ CameraTransform`, transposed rotation, and Y/Z axis flips
  into OpenCV camera coordinates. It checks median ground-truth reprojection
  against annotated pixels independently before caching each split. Translation
  and rotation errors match the notebook (Euclidean meters and trace-angle
  degrees). All solvers use the same camera matrix and no distortion.
- RANSAC calls `solvePnPRansac` with EPnP and keeps the inlier indices returned
  by OpenCV. The LM variant starts from that very same RANSAC fit and refines on
  its inliers only, using at most 20 iterations with epsilon 1e-6. LM minimizes
  image reprojection error, so it need not improve either 3D pose error.
- Validation alone sweeps 45 combinations: thresholds 2, 4, 8, 12, 20 pixels;
  100, 300, 1,000 iterations; confidence 0.95, 0.99, 0.999. The ranking minimizes
  failures or exceedances at 1 m / 10°, then at 5 m / 30°, then maximizes pose
  coverage. Remaining ties prefer lower P90 translation plus P90 rotation
  divided by ten, then a smaller iteration budget, threshold, and confidence.
  The selected configuration is fixed and shared by both RANSAC variants on
  test, so their difference measures adding LM, not changing RANSAC settings.
  Original-frame identifiers prevent tuning/evaluation overlap; the CLI also
  checks the cache geometry, prediction settings, checkpoint hash and version.
- Errors and inlier means use successful estimates only. Success rate and
  failure-or-exceedance counts include **all** split images. Missing detections,
  invalid predictions, solver errors, and LM failures stay in the per-image
  output. No fallback silently turns a failed variant into a success. Runtime
  is mean CPU solver time over attempted images, including failed attempts but
  excluding YOLO, file I/O and scoring. The LM time includes the shared RANSAC
  stage. These are session timings, not FPGA or end-to-end inference timings.

## Saved outputs and interpretation

- `selection.json`: the validation sweep, chosen settings, validation cache
  hash, and prediction provenance. The test results include a copy.
- `test_results/comparison.md`: requested comparison table, paired deltas,
  coverage changes, and example images with the largest gains and regressions.
- `test_results/report.json`: full-precision aggregate metrics and paired
  comparisons (including RANSAC versus RANSAC+LM), model and cache fingerprints,
  environment versions, and the source revision.
- `test_results/per_image.csv`: one row per method and test image with errors,
  status, inlier count and runtime. Use it to inspect failure cases by image ID.

Consider conditional error statistics together with success rate. A solver may
appear better on successful poses simply because it drops difficult images;
paired successes, lost/recovered poses, and the threshold counts address that
possibility. Verify whether the iterative row reproduces the earlier 10K
baseline before interpreting numerical differences; prediction versions and
hardware are recorded in case it does not.

Run the fixture tests using `python -m unittest discover -s tests -v`.
