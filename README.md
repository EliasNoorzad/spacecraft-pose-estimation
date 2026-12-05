# Spacecraft Pose Estimation

This project investigates autonomous spacecraft navigation by estimating the Hubble Space Telescope’s position and orientation relative to a monocular camera. YOLOv8s-Pose detects 37 landmarks in each image. A Perspective-n-Point (PnP) solver uses their known 3D locations to recover the camera-relative six-degree-of-freedom (6-DoF) pose.

**Latest result.** On the 1,000 held-out images from the 10K experiment, the pipeline returned a pose for every image. Median errors were **0.2326 m** in translation and **2.3508°** in rotation. The largest errors reached **253.8642 m** and **179.5848°**, respectively.

## Dataset and experiments

Both experiments use synthetic Hubble Space Telescope (HST) images from [DLVS3-HST on Zenodo](https://zenodo.org/records/15731476). Each frame has a ground-truth pose and 2D projections of 37 predefined 3D keypoints on the HST model.

| Images | Initial 1K smoke test | Latest 10K experiment |
| --- | ---: | ---: |
| Total | 1,000 | 10,000 |
| Training | 800 | 8,000 |
| Validation | 100 | 1,000 |
| Testing | 100 | 1,000 |

## Methodology

1. **Prepare YOLO pose labels.** The preprocessing script matches each PNG to its annotation. For the 10K run, it reads each numbered image folder with its corresponding metadata JSON, combines the pairs, then makes one global 80/10/10 split using seed 42. It forms a bounding box around valid keypoints, adds 10% padding on each side (at least two pixels per axis), and clips the box to the image. Labels store normalized coordinates in the original landmark order with `kpt_shape: [37, 3]`. A round-trip check verifies the pixel coordinates. Visibility is `v=0` for invalid or out-of-frame points and `v=1` for in-frame points. The PNG annotations cannot reliably distinguish occluded landmarks.
2. **Train the detector.** YOLOv8s-Pose learns to predict all 37 keypoints. The 10K training configuration uses a maximum of 100 epochs, image size 640, batch size 8, seed 42, and early-stopping patience of 25 epochs.
3. **Recover pose.** OpenCV’s iterative PnP solver (`SOLVEPNP_ITERATIVE`) takes all 37 predicted 2D keypoints in pixel coordinates, the corresponding fixed 3D points, and the camera intrinsic matrix. It returns a rotation matrix and a translation vector without RANSAC or per-keypoint confidence filtering.
4. **Evaluate pose.** The evaluation converts the annotated transforms to the OpenCV camera frame and checks their reprojection against the annotated pixels. Translation error is the Euclidean distance between estimated and ground-truth translations. Rotation error is the angle between the estimated and ground-truth orientations.

## Latest results — 10K experiment

The 10K and 1K experiments use different held-out test sets. Comparisons below describe performance on each run’s own test set. They do not isolate the effect of training-set size on identical test images.

### Detection and 2D localization

Box and pose metrics use 1,000 test images for the 10K experiment and 100 for the smoke test. Pose mAP uses a custom object keypoint similarity (OKS) sigma of **0.10** for each landmark.

| Metric | 10K box | 10K pose | 1K box | 1K pose |
| --- | ---: | ---: | ---: | ---: |
| Precision | 0.999 | 0.991 | 1.000 | 0.876 |
| Recall | 1.000 | 0.991 | 0.999 | 0.860 |
| mAP50 | 0.995 | 0.994 | 0.995 | 0.789 |
| mAP50–95 | 0.985 | 0.984 | 0.882 | 0.542 |

Localization error measures the Euclidean distance, in original-image pixels, from each predicted landmark to its valid in-frame annotation on images with a detection.

| Localization metric | Latest 10K | Initial 1K |
| --- | ---: | ---: |
| Images evaluated | 1,000 | 99 |
| Missing detections | 0 | 1 |
| Keypoints evaluated | 36,985 | 3,662 |
| Mean error | 6.382 px | 34.887 px |
| Median error | 4.125 px | 19.527 px |
| 90th percentile | 10.918 px | 79.822 px |
| Maximum error | 419.013 px | 412.991 px |
| Within 5 px | 60.16% | 8.41% |
| Within 10 px | 87.81% | 24.22% |
| Within 20 px | 97.14% | 50.85% |

### 6-DoF pose from YOLO predictions

PnP returned **1,000/1,000** estimates in the 10K experiment and **99/100** in the smoke test. Errors below apply to successful estimates.

| Error statistic | 10K translation (m) | 10K rotation (°) | 1K translation (m) | 1K rotation (°) |
| --- | ---: | ---: | ---: | ---: |
| Mean | 0.6358 | 4.6462 | 5.9937 | 36.5437 |
| Median | 0.2326 | 2.3508 | 1.6720 | 16.1845 |
| 90th percentile | 0.6146 | 5.5193 | 15.0623 | 134.8385 |
| Maximum | 253.8642 | 179.5848 | 77.7202 | 176.3775 |

Both mean and median pose errors were lower in the 10K experiment. Extreme errors persist even when the solver returns a pose. In the 10K run, the largest translation error exceeded 250 m and the largest orientation error was nearly a half-turn.

### Geometric consistency check

Replacing YOLO predictions with ground-truth 2D projections checks the landmark correspondences, camera intrinsics, coordinate conventions, and solver together. Because this check bypasses the detector, it cannot measure the accuracy of the complete navigation pipeline. It succeeded on **1,000/1,000** images in the 10K experiment. In the smoke test it succeeded on **99/99** evaluated images, with mean errors of **0.000023 m** and **0.010814°**.

| 10K statistic with ground-truth keypoints | Translation error (m) | Rotation error (°) |
| --- | ---: | ---: |
| Mean | 0.000023 | 0.009438 |
| Median | 0.000020 | 0.000000 |
| 90th percentile | 0.000043 | 0.026846 |
| Maximum | 0.000068 | 0.040213 |

## Generalization and Overfitting Analysis

Training and validation losses decreased across all five components: bounding-box loss, keypoint pose loss, keypoint objectness loss, classification loss, and distribution focal loss. Both sets of curves fell most rapidly early in training and approached stable values toward the end. Validation loss showed no sustained increase as training loss continued to fall. A gap remained in keypoint pose loss, where the final training loss was lower than the validation loss.

![Training and validation loss history](docs/images/training_validation_losses.png)

To assess whether this gap was accompanied by a difference in pose accuracy, we evaluated the saved `best.pt` checkpoint on 1,000 validation images and 1,000 held-out test images using the same model configuration and evaluation procedure.

| Metric | Validation | Test |
| --- | ---: | ---: |
| Box mAP50–95 | 0.9780 | 0.9839 |
| Pose mAP50–95 | 0.9708 | 0.9827 |
| Median translation error | 0.2372 m | 0.2326 m |
| Median rotation error | 2.4599° | 2.3508° |
| Pose estimates exceeding 1 m / 10° | 7.4% | 4.9% |

Box and pose mAP were similar across splits, as were the median translation and rotation errors after PnP. PnP returned a pose for all 1,000 images in each split. An estimate counted as exceeding the limits if its translation error exceeded 1 m or its rotation error exceeded 10°. Severe outliers persisted despite the close agreement in typical errors.

Together, the loss histories and split comparison provide no strong evidence of severe overfitting within the evaluated synthetic HST distribution. Generalization to real spacecraft imagery or to substantially different imaging conditions remains untested by this experiment.

## Failure Analysis — 10K Experiment

Across the 1,000 held-out images, we examined how 2D landmark localization, illumination, and apparent spacecraft size relate to camera-relative 6-DoF pose error. We varied the translation and rotation limits, compared the images within and exceeding the primary limits, and ranked the estimates to compare equal-sized groups at the two ends of the error distribution.

### Threshold sensitivity

PnP returned a pose for every test image. To assess the accuracy of those estimates, we counted an image as exceeding the limits if its translation error **or** its rotation error was strictly above the corresponding limit. The limits are exploratory criteria for this dataset. Mission-specific accuracy requirements would need to be defined separately.

| Translation limit | Rotation limit | Within thresholds | Exceeding thresholds | Exceeding (%) |
| ---: | ---: | ---: | ---: | ---: |
| 0.5 m | 5° | 770 | 230 | 23.0% |
| 1.0 m | 10° | 951 | 49 | 4.9% |
| 2.0 m | 15° | 977 | 23 | 2.3% |
| 5.0 m | 30° | 986 | 14 | 1.4% |

The choice of limits substantially changes the measured exceedance rate. At 0.5 m and 5°, 23.0% of estimates exceeded at least one limit. At the primary limits of **1 m and 10°**, the share fell to **4.9%**. The **1.4%** figure applies only to the 5 m and 30° limits.

### Keypoint localization and pose accuracy

To compare localization across images with different apparent target sizes, we express each image’s mean pixel error as a percentage of the linear scale of its approximate target box.

**Normalized error (%) = 100 × mean 2D keypoint error (pixels) / √(approximate bounding-box area in pixels²).**

| Translation / rotation limits | Median normalized error, within | Median normalized error, exceeding |
| --- | ---: | ---: |
| 0.5 m / 5° | 1.127% | 1.951% |
| 1 m / 10° | 1.212% | 4.086% |
| 2 m / 15° | 1.226% | 13.443% |
| 5 m / 30° | 1.234% | 26.566% |

The median keypoint error was higher in the exceeding group at every threshold pair. The gap widened as the limits selected more severe pose errors. At 1 m / 10°, the exceeding group’s median was **3.37 times** the within-group median. At 5 m / 30°, it was **21.53 times** as large. This consistent association leaves open how landmark geometry and PnP sensitivity affect the pose error for a given localization error.

### Normalization and apparent target size

Spearman rank correlations (ρ) across all 1,000 test images quantify how each image feature varies with localization and pose error.

| Feature | Mean 2D error (px) | Normalized 2D error | Translation error | Rotation error |
| --- | ---: | ---: | ---: | ---: |
| Local contrast | −0.068 | −0.089 | −0.091 | −0.014 |
| Overexposure | 0.042 | 0.054 | 0.043 | 0.039 |
| Underexposure | −0.170 | −0.209 | −0.080 | −0.162 |
| Target size | 0.510 | 0.036 | −0.212 | 0.072 |

The apparent target size correlated positively with absolute pixel error (**ρ = +0.510**). After normalization by bounding-box scale, the correlation fell to **+0.036**. This suggests that image scale contributes substantially to the original correlation. Apparent size retained a weak negative correlation with translation error (**ρ = −0.212**).

### Primary group comparison at 1 m / 10°

| Feature | Within limits (951 images), median | Exceeding limits (49 images), median |
| --- | ---: | ---: |
| Local contrast | 23.892 | 18.841 |
| Overexposure | 6.762% | 12.999% |
| Underexposure | 3.517% | 0.000% |
| Target size | 12.726% | 11.131% |
| Mean 2D keypoint error | 4.447 px | 13.236 px |
| Normalized 2D error | 1.212% | 4.086% |

Images exceeding the primary limits had substantially larger localization errors in both pixels and normalized units. They also had lower median local contrast, higher median overexposure, and slightly smaller apparent target boxes. Their median underexposure was zero, giving no indication of a simple increase in underexposure with pose error.

### Balanced comparison of the best and worst 100 estimates

We selected the 100 images with the lowest and the 100 with the highest combined translation and rotation error ranks. Membership describes relative performance. An image in the worst 100 can still fall within the primary limits.

| Feature | Best 100 median | Worst 100 median |
| --- | ---: | ---: |
| Local contrast | 25.808 | 20.992 |
| Overexposure | 4.036% | 8.009% |
| Underexposure | 17.540% | 0.000% |
| Target size | 14.674% | 11.139% |
| Mean 2D error | 3.216 px | 8.548 px |
| Normalized 2D error | 0.852% | 2.295% |

Median normalized keypoint error was **2.69 times** as large in the worst 100. The localization gap therefore also appeared in a comparison extending beyond the 14 most severe threshold exceedances. The worst 100 had lower median contrast, smaller apparent boxes, and higher median overexposure, although the exposure distributions overlapped substantially.

### Illumination and visual interpretation

Each comparison shows the input image on the left and the keypoint overlay on the right. **Green circles** mark ground-truth keypoints and **red crosses** mark YOLO predictions. Select an image to view the full-resolution PNG.

| Successful case · `output_0007373.png` | Successful case · `output_0009242.png` |
| --- | --- |
| [![HST against dark space with predicted and annotated keypoints closely aligned](docs/images/output_0007373_comparison.png)](docs/images/output_0007373_comparison.png) | [![HST near Earth's bright limb with closely aligned keypoints](docs/images/output_0009242_comparison.png)](docs/images/output_0009242_comparison.png) |
| The telescope body and appendages are distinct against dark space. Predicted keypoints closely follow their annotated positions. | Despite the bright Earth background, the body and panel edges remain distinguishable and the two sets of markers largely overlap. |

| Severe underexposure · `output_0006065.png` | Severe overexposure · `output_0003683.png` |
| --- | --- |
| [![Dimly lit HST with predicted keypoints clustered near the center](docs/images/output_0006065_comparison.png)](docs/images/output_0006065_comparison.png) | [![Washed-out HST with predicted keypoints displaced from annotations](docs/images/output_0003683_comparison.png)](docs/images/output_0003683_comparison.png) |
| Underexposure was 76.935%. Predictions cluster near the center while the annotations span the spacecraft. Mean 2D error was **64.389 px**, translation error **253.864 m**, and rotation error **150.901°**. | Overexposure was 95.269%. Much of the structure blends into the bright background. Mean 2D error was **144.019 px**, translation error **5.748 m**, and rotation error **178.626°**. |

### Main findings and limitations

Across these synthetic HST images, the fraction of poses meeting an accuracy criterion depends on the selected limits. Larger keypoint errors consistently accompany poorer pose estimates, and accounting for bounding-box scale largely removes the apparent relationship between target size and pixel error.

Some lower-performing groups have lower contrast, smaller targets, and greater overexposure. These differences vary in strength. Severe underexposure, overexposure, and solar glare can obscure spacecraft features, yet a bright background can still permit close landmark alignment when the structure remains distinguishable. The weak dataset-wide correlations for contrast and overexposure limit their value as measures of visibility. Boxes approximated from projected landmarks can include substantial background, so their exposure and contrast measurements mix spacecraft and background pixels. Illumination is a plausible contributor to individual errors. These observational comparisons cannot establish a primary cause.

## Repository structure

| Stage | Initial 1K | Latest 10K |
| --- | --- | --- |
| Preprocessing | [Python script](src/prepare_hst_yolo.py) | [Colab preprocessing and ZIP creation](notebooks/prepare_hst_yolo_10k.ipynb) using the same script |
| YOLO training | [Training notebook](notebooks/yolo_training.ipynb) | [10K training notebook](notebooks/yolo_training_10k_HST.ipynb) |
| YOLO test and pixel errors | [Test notebook](notebooks/yolo_test_evaluation.ipynb) | [10K test notebook](notebooks/yolo_test_evaluation_10k.ipynb) |
| PnP evaluation | [Pose notebook](notebooks/pnp_evaluation.ipynb) | [10K pose notebook](notebooks/pnp_evaluation_10k.ipynb) |

Both pose notebooks import [the iterative solver](src/pnp.py). The [project metadata](pyproject.toml) specifies Python 3.10 or newer. The repository reserves `configs/`, `data/`, `docs/`, `results/`, `scripts/`, and `tests/` for configurations, local data, documentation, outputs, standalone scripts, and tests respectively. Dataset files and trained checkpoints are stored externally.

## Reproducibility

Run the preprocessing commands from the repository root. The script requires Pillow and a new or empty output directory. The notebooks contain their Colab setup cells. Mount Google Drive and select a GPU runtime for training and evaluation.

**1K smoke test.** Supply one image folder and its matching metadata file. Substitute the local input paths below, then place the converted dataset at `MyDrive/hst_yolo_pose/` for the 1K notebooks. Those evaluation notebooks also read the original metadata there. The PnP notebook additionally requires `_HST_Keypoints.json` and `_CameraIntrinsicMatrix.json`. Run the 1K training, test, and pose notebooks in the order shown above.

```bash
python src/prepare_hst_yolo.py --images "path/to/0000000" --metadata "path/to/0000000_metadata.json" --output "hst_yolo_pose"
```

**10K experiment.** The Drive layout for the recorded run is

```text
MyDrive/HST/
├── DLVS3-HST/
├── hst_yolo_pose_10k/
├── hst_yolo_pose_10k.zip
└── HST_YOLO_Runs/
    └── hst_pose_10k_sigma_010/
        └── weights/best.pt
```

1. **Preprocess.** Use the command below in Colab. The root contains ten numbered image folders, their matching `*_metadata.json` files, and the two geometry JSON files. If using the preprocessing notebook, set its `SOURCE` and `OUTPUT` variables to the paths below before running the conversion cells. Its ZIP cell already uses the `MyDrive/HST/` layout.

   ```python
   !python src/prepare_hst_yolo.py \
       --root "/content/drive/MyDrive/HST/DLVS3-HST" \
       --output "/content/drive/MyDrive/HST/hst_yolo_pose_10k"
   ```

2. **Archive and train.** Run the ZIP cell to archive the processed folder, including its top-level `hst_yolo_pose_10k/` directory. The 10K training notebook copies the ZIP from Drive to Colab, extracts it into `/content/hst_yolo_pose_10k/`, and trains on local storage. The evaluation notebooks load the run’s `weights/best.pt` from Drive.
3. **Evaluate YOLO.** Run the 10K test notebook on the held-out `test` split. It reports box and pose metrics, then compares predicted pixel coordinates with the keypoints in the processed labels.
4. **Evaluate PnP.** Run the 10K pose notebook with the same test images and checkpoint. It reads the ten original metadata files, `_CameraIntrinsicMatrix.json`, and `_HST_Keypoints.json` from `MyDrive/HST/DLVS3-HST/`. It uses `filename_map.json` when preprocessing renamed colliding image stems, checks ground-truth reprojection, and evaluates both predicted and annotated keypoints.

## Current status

The 10K HST experiment has completed preprocessing, YOLOv8s-Pose training and held-out evaluation, 2D keypoint localization evaluation, and 6-DoF pose evaluation with iterative PnP. The error analysis covers threshold sensitivity, statistical comparisons of estimates within and exceeding the primary limits, a balanced best/worst comparison, and visual inspection of successful and failure cases. The completed generalization analysis compares training and validation losses and evaluates the saved checkpoint on the validation and test splits. Future work will examine PnP reprojection errors, pose ambiguities, and the geometric characteristics of severe errors.
