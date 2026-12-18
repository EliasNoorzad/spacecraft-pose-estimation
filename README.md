# FastPose-ViT for monocular spacecraft pose estimation

**Preprocessing** [![Open preprocessing in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EliasNoorzad/spacecraft-pose-estimation/blob/fastpose-vit/notebooks/FastPoseViT_Preprocessing.ipynb) · **Training** [![Open training in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EliasNoorzad/spacecraft-pose-estimation/blob/fastpose-vit/notebooks/FastPoseViT_Training.ipynb) · **Evaluation** [![Open evaluation in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EliasNoorzad/spacecraft-pose-estimation/blob/fastpose-vit/notebooks/FastPoseViT_Evaluation.ipynb)

This branch adapts [FastPose-ViT](https://github.com/PierreAncey/FastPose-ViT) to estimate the six-degree-of-freedom pose of the Hubble Space Telescope (HST) from a single image. The task is to recover the position of the spacecraft origin and the orientation of its body frame relative to the observing camera.

FastPose-ViT directly regresses translation and orientation from a spacecraft crop. The camera calibration and crop location allow the predicted pose to be expressed in the full camera frame without a Perspective-n-Point (PnP) solver.

The 150-epoch experiment selected epoch 143 by validation pose score. On 1,000 held-out images, the median camera-frame errors were **0.202206 m** in translation and **1.340395°** in rotation. These results measure pose regression given a ground-truth crop derived from annotated landmarks.

## Dataset and calibration

[DLVS3-HST](https://zenodo.org/records/15731476) provides synthetic views of Hubble with ground-truth camera and target transforms, 37 target-frame 3D landmarks and their 2D image projections. This project uses a 10,000-image PNG subset at the native resolution of **1024 × 1024 pixels**.

| Split | Images | Purpose |
| --- | ---: | --- |
| Training | 8,000 | Parameter fitting |
| Validation | 1,000 | Model selection |
| Test | 1,000 | Held-out evaluation |

The existing YOLOv8s-Pose archive defines membership by filename. Preserving these assignments lets different approaches use the same images for fitting and evaluation. The 37 landmarks provide approximate ground-truth boxes and an independent projection check. The regression model receives image crops.

The HST camera has aspect ratio 1.0, focal lengths $f_x=f_y=512$ px and principal point $(c_x,c_y)=(512,512)$ px. The converter checks `_CameraIntrinsicMatrix.json` against the calibration in `Camera`.

$$
K=\begin{bmatrix}
512 & 0 & 512 \\
0 & 512 & 512 \\
0 & 0 & 1
\end{bmatrix}.
$$

## Method

The same crop geometry defines the training targets and maps model predictions back into the camera frame.

```mermaid
flowchart TD
    A["HST PNGs, transforms and projected landmarks"] --> B["Match existing split filenames and convert camera-frame poses"]
    B --> C["Derive box from annotated landmarks"]
    C --> D["Crop, square-pad, resize and normalize"]
    B --> E["Encode relative translation and apparent orientation"]
    C --> E
    D --> F["Fine-tune ViT-B/16 on training crops"]
    E --> F
    F --> G["Select checkpoint by validation pose score"]
    G --> H["Predict nine components on held-out crops"]
    D --> H
    H --> I["Decode 6D rotation and recover camera-frame pose"]
    C --> I
    I --> J["Score test poses and project 3D landmarks"]
```

### Coordinate frames

DLVS3 uses row vectors. `TargetTransform` maps the target frame into the world frame, and `CameraTransform` maps world coordinates into the native camera frame. The native viewing direction is negative Z. The dataset projection uses $u=c_x-f_xX/Z$ and $v=c_y+f_yY/Z$.

The converter composes the transforms in row-vector order. Let $A$ be the upper-left rotation block of the product $M$ and $b$ the first three entries of its last row.

$$
M=T_{\mathrm{target}}T_{\mathrm{camera}},\qquad
F=\operatorname{diag}(1,-1,-1),\qquad
R=FA^\top,\qquad t=Fb^\top.
$$

The resulting OpenCV convention has **X right, Y down and Z forward**. For a target-frame column vector $P$, the camera point is $P_c=RP+t$. Translation is in metres. The converter checks its norm against the annotated target-to-chaser distance. Rotations use unit Hamilton quaternions in $(w,x,y,z)$ order. Here *absolute pose* means the target-to-camera pose before crop compensation.

### Image and box preparation

1. Keep finite, in-frame 2D landmarks. Take their axis-aligned extrema, add 10% of each span on both sides with a minimum of 2 px per side, and clip to the image boundaries.
2. Store the floating-point box as `[x1, y1, x2, y2]` in original pixels. The loader reads each PNG on demand, converts it to RGB and scales intensities to $[0,1]$.
3. Compute apparent orientation. During training, optionally perturb the box and apply camera roll to the image, box and pose. Use the same integer box boundaries for cropping and translation targets.
4. Zero-pad the shorter crop dimension to a square. Resize to 224 × 224 by default, apply optional training pixel effects, then normalize RGB channels with ImageNet mean `(0.485, 0.456, 0.406)` and standard deviation `(0.229, 0.224, 0.225)`.

Training supports box jitter, rolls in $[-20,20]$ or $[160,200]$ degrees, and standard or domain-gap pixel augmentation. The loader rotates about the calibrated principal point. Validation and test samples bypass augmentation.

### Bounding-box-relative translation

Let $W,H$ be the original image width and height, $a=W/H$, and $(u_b,v_b)$ the center of the unpadded box of width $w$ and height $h$. For $t=(t_x,t_y,t_z)^\top$ with $t_z>0$, the target is

$$
s=\frac{1}{2}\left(\frac{wa}{W}+\frac{h}{H}\right),\qquad
r_x=\frac{f_xt_x/t_z+c_x-u_b}{w},\qquad
r_y=\frac{f_yt_y/t_z+c_y-v_b}{h},\qquad
r_z=s\,t_z.
$$

The first two components locate the projected target origin relative to the box center. The third scales depth by the apparent box size. Given the same box, the inverse is

$$
t_z=\frac{r_z}{s},\qquad
t_x=\frac{(wr_x+u_b-c_x)t_z}{f_x},\qquad
t_y=\frac{(hr_y+v_b-c_y)t_z}{f_y}.
$$

### Apparent orientation

Let $e_z=(0,0,1)^\top$ and $d=t/\lVert t\rVert$. The utilities construct the rotation $Q(t)$ from the optical axis to the target ray using Rodrigues’ formula with axis $e_z\times d$ normalized to unit length and angle $\arccos(\operatorname{clip}(e_z^\top d,-1,1))$. For parallel rays the implementation uses the identity. For antiparallel rays it uses a half-turn about X.

$$
R_{\mathrm{app}}=Q(t)^\top R,\qquad
R=Q(t)R_{\mathrm{app}}.
$$

Decoding first recovers translation from the box and then uses that translation to recover orientation. Both inverse operations are available in the geometric utilities and exercised by the validator.

## Architecture and training objectives

The HST adaptation reuses the authors’ FastPose-ViT backbone and regression heads with the HST calibration and crop targets above. The trained model takes a 224 × 224 RGB crop. ViT-B/16 embeds its 196 non-overlapping 16 × 16 patches and one class token, then processes the sequence with 12 transformer layers. A single linear head maps the 768-dimensional class-token embedding to nine outputs. The first three predict box-relative translation. The last six predict the first two columns of the apparent rotation matrix. The backbone starts from torchvision’s ImageNet SWAG `IMAGENET1K_SWAG_LINEAR_V1` weights. Training fine-tunes all **85,805,577 parameters**, including the newly initialized head. [Model implementation](src/fastposevit.py)

For predicted column vectors $a,b$, the Gram–Schmidt decoder normalizes $a$ to $u$, removes the component of $b$ parallel to $u$, and normalizes the residual to $v$. The columns of the apparent rotation are $[u,v,u\times v]$. A proper rotation requires nonzero, noncollinear directions. The geometric utilities then apply the viewing-ray correction above.

The model API also supports ViT-B/16 at 384 px, ViT-B/32 at 224 px, ViT-L/16 at 224 or 512 px, ViT-L/32 at 224 px, ViT-H/14 at 224 or 518 px, and ConvNeXt-Base at 224 px. Input sizes are square. ViT supports multiple class tokens. Heads can be merged or separate, with direct linear projections or an MLP with optional layer normalization, dropout and residual connections. These are implementation options. The results below use the single-token ViT-B/16 configuration.

### Training losses

For a batch of $B$ crops, let $r_i$ denote box-relative translation and $d_i$ the six-vector formed by concatenating the first two columns of $R_{\mathrm{app},i}$. Hats denote raw network outputs. The experiment uses the upstream repository’s recommended pair of relative norms, averaged per image before summation.

$$
L_t=\frac{1}{B}\sum_i\frac{\lVert\hat r_i-r_i\rVert_2}{\lVert r_i\rVert_2},\qquad
L_R=\frac{1}{B}\sum_i\frac{\lVert\hat d_i-d_i\rVert_2}{\lVert d_i\rVert_2+10^{-8}},\qquad
L=L_t+L_R.
$$

The six-vector norm equals the Frobenius norm of the two-column residual. Rotation supervision acts on the raw columns before orthogonalization. The translation denominator requires a nonzero target norm. Equations 15–17 in the paper instead use squared residual norms. The `paper_squared` options implement those objectives by summing squared components per pose and averaging over the batch. Other translation options include componentwise MSE, a Frobenius norm and a relative Frobenius norm with an additive epsilon. Other rotation options include 6D MSE, 6D Frobenius distance and full rotation-matrix Frobenius distance. [Loss implementation](src/losses.py)

### Training configuration

| Setting | Completed experiment |
| --- | --- |
| Images | 8,000 training and 1,000 validation |
| Epochs / batch size | 150 / 8 |
| Optimizer | Muon with auxiliary Adam, zero weight decay |
| Effective Muon learning rate | Maximum 0.0002, cosine floor 0.000002 |
| Auxiliary Adam learning rate | 0.1 × Muon learning rate |
| Scheduler | Cosine annealing with warm restarts, nominal cycles of 10, 20, 40 and 80 epochs |
| Precision / hardware | FP16 mixed precision on NVIDIA L4 |
| Random seed / loader workers | 42 / 2 |

The trainer scales the YAML learning-rate bounds by batch size divided by four. Muon handles tensors of rank two or higher with Nesterov momentum 0.95 and five Newton–Schulz steps. Auxiliary Adam uses $\beta_1=0.9$, $\beta_2=0.95$ and $\epsilon=10^{-10}$. Training samples have a 50% chance of box jitter (up to 10% of the corresponding dimension per edge) and a 50% chance of a camera roll drawn from the two equally weighted ranges above. Pixel and style augmentation are disabled in this run. [Experiment configuration](configs/fastposevit.yaml)

CUDA autocast runs the forward pass in FP16 mixed precision. The trainer computes losses in FP32 and scales gradients. On gradient overflow, the scaler lowers its scale, the trainer logs the skipped update, and the cosine schedule waits for a successful update. Each skip therefore delays the next restart by one attempted batch. Gradient clipping is disabled in this run. Nonfinite losses, a scale reduced to zero, or 32 consecutive overflows stop training.

### Validation and checkpoint selection

Validation and testing compute physical pose metrics in the full camera frame. Loss functions are used only during training. For one image, translation error is $\lVert\hat t-t\rVert_2$ in metres and relative translation error is that distance divided by $\lVert t\rVert_2$. With unit quaternions aligned to the same hemisphere, the geodesic angle is $\theta=4\operatorname{atan2}(\lVert\hat q-q\rVert_2,\lVert\hat q+q\rVert_2)$. Rotation errors are reported in degrees. The combined pose score averages relative translation error plus $\theta$ **in radians** over images.

After each epoch, `latest.pt` records model, optimizer, scheduler, gradient scaler, random states, history, completed epoch and update counters. `best.pt` stores model weights, configuration, epoch and the lowest eligible validation score. An epoch with any invalid prediction is ineligible. Checks include finite outputs, a proper rotation matrix and positive camera depth.

## Experimental results

### Training and validation

| Training loss | Epoch 1 | Epoch 150 |
| --- | ---: | ---: |
| Total | 0.526965 | 0.011512 |
| Translation | 0.071491 | 0.003483 |
| Rotation | 0.455475 | 0.008029 |

Both components decreased over the run. At the first restart, total loss rose from 0.049798 at epoch 10 to 0.110476 at epoch 11. Smaller temporary increases followed the restarts around epochs 30 and 70. The best validation score occurred at **epoch 143**. [Executed training notebook and learning curves](notebooks/FastPoseViT_Training.ipynb)

| Validation metric at epoch 143 | Result |
| --- | ---: |
| Mean / median translation error | 0.267458 / 0.213014 m |
| Mean / median rotation error | 2.431604° / 1.363207° |
| Combined pose score | 0.054490 |
| Invalid predictions | 0 of 1,000 |

### Held-out test set

The epoch-143 checkpoint used **ground-truth boxes derived from annotated landmarks** on all 1,000 unseen images. The experiment measures pose regression conditional on that crop. All 1,000 predictions were geometrically valid (0 invalid). Mean relative translation error was **1.098515%** and the combined pose score was **0.043422**.

| Metric | Translation (m) | Rotation (°) |
| --- | ---: | ---: |
| Mean | 0.244906 | 1.858473 |
| Median | 0.202206 | 1.340395 |
| Standard deviation | 0.185750 | 5.801531 |
| RMSE | 0.307380 | 6.091936 |
| 90th percentile | 0.439121 | 2.993601 |
| 95th percentile | 0.556561 | 3.782199 |

The 95th-percentile rotation error was below 4°, yet one prediction differed from the true orientation by nearly 180°. The corresponding image shows severe glare obscuring the spacecraft. The estimate passed the geometric checks and is included in every aggregate. This upper tail helps explain the gap between the median rotation error and the 6.09° RMSE. The saved figures include distributions, cumulative error curves, errors versus ground-truth distance and projected landmark overlays. [Executed evaluation notebook and figures](notebooks/FastPoseViT_Evaluation.ipynb)

### Computational performance

| Measurement | Result |
| --- | ---: |
| GPU | NVIDIA Tesla T4 |
| Precision / batch size | FP32 / 1 |
| Model latency, mean / median | 19.21 / 18.41 ms |
| Model latency, 95th percentile | 22.84 ms |
| Model throughput | 52.06 images/s |
| End-to-end evaluation throughput | 14.64 images/s |
| Peak allocated GPU memory | 345.31 MiB |

After 10 warm-up forwards, the evaluator timed 1,000 individual forwards with CUDA synchronization and preprocessed inputs already on the GPU. End-to-end timing also includes image loading, crop preprocessing, transfers, pose reconstruction and scoring. Both timings exclude external detection, warm-up and artifact writing. Peak memory is the maximum allocated by PyTorch during the timed evaluation.

## Repository structure

| Path | Role |
| --- | --- |
| [src/fastposevit_camera.py](src/fastposevit_camera.py) | HST intrinsics, centered matrices, inverses and image constants |
| [src/fastposevit_utils.py](src/fastposevit_utils.py) | Batched quaternion, rotation, translation and viewing-ray transforms |
| [src/preprocess_fastposevit.py](src/preprocess_fastposevit.py) | Match raw frames to the saved splits and export poses and boxes |
| [src/hst_dataset.py](src/hst_dataset.py) | Cached annotations, lazy image loading, augmentation and dynamic targets |
| [src/validate_dataset.py](src/validate_dataset.py) | Archive checks, numerical validation, loader checks and JSON reporting |
| [notebooks/FastPoseViT_Preprocessing.ipynb](notebooks/FastPoseViT_Preprocessing.ipynb) | Colab conversion, validation, visualization and export |
| [src/fastposevit.py](src/fastposevit.py) | Backbone registry, regression heads and 6D rotation decoder |
| [src/vit_models.py](src/vit_models.py) | Vision Transformer variants with configurable class tokens |
| [src/losses.py](src/losses.py) | Training objectives and paper-equation variants |
| [src/optimizer.py](src/optimizer.py) | Muon, auxiliary Adam and optimizer construction |
| [src/scheduler.py](src/scheduler.py) | Update-indexed cosine schedule and warm restarts |
| [src/train_fastposevit.py](src/train_fastposevit.py) | Training, physical validation metrics, checkpointing and resume |
| [src/evaluate_fastposevit.py](src/evaluate_fastposevit.py) | Held-out scoring, latency measurements, CSV export and projections |
| [src/validate_losses.py](src/validate_losses.py) | Numerical and reference checks for training losses |
| [src/validate_training.py](src/validate_training.py) | Optimizer, schedule, metric, AMP and checkpoint regression checks |
| [notebooks/FastPoseViT_Training.ipynb](notebooks/FastPoseViT_Training.ipynb) | Executed Colab training run, validation history and curves |
| [notebooks/FastPoseViT_Evaluation.ipynb](notebooks/FastPoseViT_Evaluation.ipynb) | Executed test evaluation, timing and qualitative results |
| [configs/fastposevit.yaml](configs/fastposevit.yaml) | Baseline configuration and default paths |
| `scripts/.gitkeep` | Retains the empty scripts directory |
| `README.md` | Project documentation |

## Reproduce the experiment

### Google Colab

1. Open the [preprocessing notebook](https://colab.research.google.com/github/EliasNoorzad/spacecraft-pose-estimation/blob/fastpose-vit/notebooks/FastPoseViT_Preprocessing.ipynb) in a fresh CPU runtime. Review the paths in the first code cell.
2. Select **Runtime → Run all** and authorize Drive access. The notebook clones `fastpose-vit`, installs dependencies and prints the versions and Git revision.
3. The notebook checks the archive manifest, reuses a matching extraction or extracts the PNGs and optional filename map, then converts or verifies the annotations. Subsequent cells run validation, display distributions and batches, visualize samples and save verified files.
4. Open the training notebook on a GPU runtime and run all cells. It restores the split images if needed, streams training logs, and requests resume automatically when the run directory contains `run.json`.
5. Run the evaluation notebook on a GPU runtime with the saved `best.pt`. It prepares the test images, scores the checkpoint and displays the metric tables and figures. The three Colab badges above open the corresponding notebooks.

| Setting | Default path |
| --- | --- |
| `RAW` | `/content/drive/MyDrive/HST/DLVS3-HST` |
| `ARCHIVE` | `/content/drive/MyDrive/HST/hst_yolo_pose_10k.zip` |
| `YOLO` | `/content/hst_yolo_pose_10k` |
| `OUTPUT` | `/content/drive/MyDrive/HST/FastPoseViT/annotations_10k` |

The raw root contains ten numbered groups from `0000000` through `0009000` in steps of 1,000. Each group has a matching metadata file at the root. The ZIP contains one top-level dataset directory.

```text
DLVS3-HST/                         hst_yolo_pose_10k/
├── _CameraIntrinsicMatrix.json    ├── images/
├── _HST_Keypoints.json            │   ├── train/
├── 0000000/                       │   ├── val/
│   └── output_0000000.png         │   └── test/
├── 0000000_metadata.json          └── filename_map.json  (if names changed)
├── ...
├── 0009000/
└── 0009000_metadata.json
```

### Command line

The notebook pins `albumentationsx==2.0.13` for the loader’s rotation replay API. The local CPU checks used Python 3.12.14, PyTorch 2.15.0+cpu, NumPy 2.5.5, Pillow 13.0.0, OpenCV 5.1.0 and Matplotlib 3.11.2. AlbumentationsX supplies the `albumentations` import and installs OpenCV as a dependency. The executed training and evaluation notebooks report PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130 and CUDA 13.0. Use a matching torch/torchvision pair for the runtime. PyYAML reads the configuration, tqdm reports progress, Matplotlib generates plots, and pandas displays notebook tables.

```bash
git clone --single-branch --branch fastpose-vit https://github.com/EliasNoorzad/spacecraft-pose-estimation.git
cd spacecraft-pose-estimation
python -m pip install "albumentationsx==2.0.13" torch torchvision numpy Pillow matplotlib pyyaml tqdm pandas
```

With the original YOLO splits already extracted, run the modules from the repository root. Set these paths for your environment.

```bash
RAW=/content/drive/MyDrive/HST/DLVS3-HST
YOLO=/content/hst_yolo_pose_10k
PROJECT=/content/drive/MyDrive/HST/FastPoseViT
OUT="$PROJECT/annotations_10k"
RUN="$PROJECT/runs/vit_b_16_baseline"

python -m src.preprocess_fastposevit --root "$RAW" --yolo "$YOLO" --output "$OUT"
python -m src.validate_dataset --root "$RAW" --yolo "$YOLO" \
    --annotations "$OUT" --report "$OUT/validation_report.json" \
    --batch-size 16 --seed 42
```

The converter creates new files exclusively. To reuse existing annotations, run the validator directly with a fresh report filename. The notebook stops on partial annotation sets and timestamps subsequent reports.

With the converted annotations in place, run the following commands from the same shell. Start training in an empty run directory. To continue an interrupted run, use the resume command with the same configuration. It restores the latest completed epoch and replays any partially completed epoch.

```bash
# Fresh run
python -m src.train_fastposevit --config configs/fastposevit.yaml \
    --dataset-root "$YOLO" --annotation-dir "$OUT" --output-dir "$RUN"

# Resume an existing run
python -m src.train_fastposevit --config configs/fastposevit.yaml \
    --dataset-root "$YOLO" --annotation-dir "$OUT" --output-dir "$RUN" --resume

# Held-out evaluation using the trusted best checkpoint and a new output directory
python -m src.evaluate_fastposevit --checkpoint "$RUN/best.pt" \
    --dataset-root "$YOLO" --annotation-dir "$OUT" --raw-root "$RAW" \
    --output-dir "$PROJECT/evaluations/test_$(date -u +%Y%m%dT%H%M%SZ)"
```

The run directory contains `run.json`, `latest.pt`, `best.pt`, `history.json` and plots of training losses, learning rates and validation pose metrics. Each evaluation creates `test_metrics.json` (accuracy, timing and experiment metadata), `test_predictions.csv` (one row per filename with camera-frame poses, errors and validity), six error plots and `pose_projections.png`. The projection figure overlays ground-truth and predicted landmarks on original images selected by pose score.

### Annotation and loader interface

Each of `train.json`, `val.json` and `test.json` contains a list of records with `filename`, `hst_translation_m` (three values) and `hst_quaternion_wxyz` (four values). The shared `hst_bbox_annotations.json` maps each filename to its four pixel coordinates. The loader computes crop-dependent targets at access time. Pass the extracted image root as `dataset_root_dir` and the JSON directory as `annotation_dir`.

The default float32 batch is `(image, translation, rotation, bbox)` with shapes `(B, 3, 224, 224)`, `(B, 3)`, `(B, 4)` and `(B, 4)`. Setting `rotation_format="matrix"` gives `(B, 3, 3)` rotations. The notebook saves the four annotation files and `validation_report.json` to Drive after validation succeeds.

## Validation methodology

The executed preprocessing run passed on all 10,000 images with zero missing or invalid samples. Image correspondence, annotations, reprojection and pose round trips were checked exhaustively. More expensive loader checks used 100 reproducibly sampled images per split. Set `--loader-samples N` to change this count or `--exhaustive` to check the full loaders. [Executed preprocessing notebook](notebooks/FastPoseViT_Preprocessing.ipynb)

The validator checks split membership, duplicate or missing records, PNG correspondence, image dimensions, calibration, finite values, positive depth and box bounds. It projects the 37 landmarks using the saved poses and scores the in-frame annotations. It also checks quaternion norms, rotation matrices and per-split pose reconstruction using a sign-invariant quaternion angle.

The loader checks cover batching, tensor types and shapes, normalized pixels, crop padding, matrix and quaternion targets, and repeatability of validation and test samples. Controlled rolls of 17° and 183° test image, box and pose geometry against independently transformed projections. Box jitter and both pixel augmentation modes are checked separately.

**Acceptance thresholds** from [the validation script](src/validate_dataset.py) are listed below. Measured errors and descriptive distributions are recorded separately in the generated report.

| Check | Maximum allowed error |
| --- | ---: |
| Quaternion norm deviation | 1 × 10⁻⁶ |
| Orthogonality or determinant deviation | 1 × 10⁻⁵ |
| Saved translation versus source, per component | 1 × 10⁻⁶ m |
| Saved box versus source, per coordinate | 1 × 10⁻⁴ px |
| Ground-truth landmark reprojection | 2 px |
| Translation recovery | 1 × 10⁻⁴ m |
| Orientation comparison | 0.01° |
| Relative translation and matrix-mode batch comparisons | 1 × 10⁻⁶ absolute |
| Normalized pixel comparison | 3 × 10⁻⁶ |
| Landmark projection after camera roll | 0.01 px |
| Rotated box boundary after integer conversion | 1.0001 px |

## Implementation status

- [x] HST camera implementation
- [x] Geometric pose transformation utilities
- [x] HST annotation conversion
- [x] PyTorch dataset loader
- [x] Preprocessing validation implementation
- [x] Google Colab preprocessing notebook
- [x] Validation performance optimization and full 10K dataset integrity and geometry validation
- [x] FastPose-ViT architecture and loss functions
- [x] Training pipeline, checkpoint resumption and numerical regression checks
- [x] Completed 150-epoch training run and validation-based checkpoint selection
- [x] Held-out test evaluation, inference benchmarking and pose visualizations
- [ ] Comparative evaluation against YOLOv8s-Pose + PnP

## References and acknowledgements

- Pierre Ancey, Andrew Price, Saqib Javed and Mathieu Salzmann. *FastPose-ViT: A Vision Transformer for Real-Time Spacecraft Pose Estimation*. IEEE/CVF Winter Conference on Applications of Computer Vision (WACV), 2026, pp. 7873–7882. [Paper](https://arxiv.org/abs/2512.09792) · [Authors’ project page](https://pierreancey.org/projects/fastpose-vit)
- The HST camera, geometric utilities, dataset loader, model, losses and optimization code adapt the authors’ FastPose-ViT source. The adapted modules retain the upstream MIT license and copyright notice, © 2025 Pierre Ancey. [Official implementation](https://github.com/PierreAncey/FastPose-ViT) · [Upstream license](https://github.com/PierreAncey/FastPose-ViT/blob/main/LICENSE)
- Szabolcs Velkei, Csaba Goldschmidt and Károly Vass. *A large-scale, physically-based synthetic dataset for satellite pose estimation*. arXiv:2506.12782, 2025. The DLVS3-HST release supplies the Hubble imagery, calibration, transforms and landmarks used here. [Dataset paper](https://arxiv.org/abs/2506.12782) · [DLVS3-HST on Zenodo](https://zenodo.org/records/15731476)
