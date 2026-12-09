# FastPose-ViT for monocular spacecraft pose estimation

[![Open preprocessing in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EliasNoorzad/spacecraft-pose-estimation/blob/fastpose-vit/notebooks/FastPoseViT_Preprocessing.ipynb)

This branch adapts [FastPose-ViT](https://github.com/PierreAncey/FastPose-ViT) to estimate the six-degree-of-freedom pose of the Hubble Space Telescope (HST) from a single image. The task is to recover the position of the spacecraft origin and the orientation of its body frame relative to the observing camera.

FastPose-ViT directly regresses translation and orientation from a spacecraft crop. The camera calibration and crop location allow the predicted pose to be expressed in the full camera frame without a Perspective-n-Point (PnP) solver.

**Current status.** The HST data pipeline, geometric transformations and validation code are implemented. The 10K Colab validation run was interrupted while checking the training split’s dataset loader. Full validation remains pending. Model implementation, training, inference and evaluation are planned.

## Dataset and calibration

[DLVS3-HST](https://zenodo.org/records/15731476) provides synthetic views of Hubble with ground-truth camera and target transforms, 37 target-frame 3D landmarks and their 2D image projections. This project uses a 10,000-image PNG subset at the native resolution of **1024 × 1024 pixels**.

| Split | Images | Purpose |
| --- | ---: | --- |
| Training | 8,000 | Parameter fitting |
| Validation | 1,000 | Model selection |
| Test | 1,000 | Held-out evaluation |

The existing YOLOv8s-Pose archive defines membership by filename. Preserving these assignments lets different approaches use the same images for fitting and evaluation. The 37 landmarks provide approximate ground-truth boxes and an independent projection check. The intended regression model receives image crops.

The HST camera has aspect ratio 1.0, focal lengths $f_x=f_y=512$ px and principal point $(c_x,c_y)=(512,512)$ px. The converter checks `_CameraIntrinsicMatrix.json` against the calibration in `Camera`.

$$
K=\begin{bmatrix}
512 & 0 & 512 \\
0 & 512 & 512 \\
0 & 0 & 1
\end{bmatrix}.
$$

## Method

The diagram separates the implemented data and geometry code from the planned learning and inference stages. At inference, the box must be supplied along with the image. This branch currently derives boxes from annotations.

```mermaid
flowchart TD
    A["HST PNGs and metadata"] --> C["Match frames and convert absolute poses"]
    B["Existing split filenames"] --> C
    C --> D["Native-pixel box from annotated landmarks"]
    D --> E["Crop, pad, resize and normalize"]
    C --> F["Relative translation and apparent orientation"]
    D --> F
    E --> G["Validate inputs and targets"]
    F --> G
    E --> H["Planned: train FastPose-ViT"]
    F --> H
    H --> I["Planned: predict pose from a new crop"]
    I --> J["Recover camera-frame pose"]
    K["Inference box and camera intrinsics"] --> J
    J --> L["Planned: evaluate against ground truth"]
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

## Repository structure

| Path | Role |
| --- | --- |
| [src/fastposevit_camera.py](src/fastposevit_camera.py) | HST intrinsics, centered matrices, inverses and image constants |
| [src/fastposevit_utils.py](src/fastposevit_utils.py) | Batched quaternion, rotation, translation and viewing-ray transforms |
| [src/preprocess_fastposevit.py](src/preprocess_fastposevit.py) | Match raw frames to the saved splits and export poses and boxes |
| [src/hst_dataset.py](src/hst_dataset.py) | Cached annotations, lazy image loading, augmentation and dynamic targets |
| [src/validate_dataset.py](src/validate_dataset.py) | Archive checks, numerical validation, loader checks and JSON reporting |
| [notebooks/FastPoseViT_Preprocessing.ipynb](notebooks/FastPoseViT_Preprocessing.ipynb) | Colab conversion, validation, visualization and export |
| `src/fastposevit.py` | Placeholder for the model architecture |
| `src/train_fastposevit.py` | Placeholder for training |
| `src/evaluate_fastposevit.py` | Placeholder for evaluation |
| `notebooks/FastPoseViT_Training.ipynb` | Empty training notebook |
| `notebooks/FastPoseViT_Evaluation.ipynb` | Empty evaluation notebook |
| `configs/fastposevit.yaml` | Empty configuration mapping |
| `scripts/.gitkeep` | Retains the empty scripts directory |
| `README.md` | Project documentation |

## Run preprocessing

### Google Colab

1. Open the [preprocessing notebook](https://colab.research.google.com/github/EliasNoorzad/spacecraft-pose-estimation/blob/fastpose-vit/notebooks/FastPoseViT_Preprocessing.ipynb) in a fresh CPU runtime. Review the paths in the first code cell.
2. Select **Runtime → Run all** and authorize Drive access. The notebook clones `fastpose-vit`, installs dependencies and prints the versions and Git revision.
3. The notebook checks the archive manifest, reuses a matching extraction or extracts the PNGs and optional filename map, then converts or verifies the annotations. Subsequent cells run validation, display distributions and batches, visualize samples and save verified files.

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

The notebook pins `albumentationsx==2.0.13` for the loader’s rotation replay API. The local CPU checks used Python 3.12.14, PyTorch 2.15.0+cpu, NumPy 2.5.5, Pillow 13.0.0, OpenCV 5.1.0 and Matplotlib 3.11.2. AlbumentationsX supplies the `albumentations` import and installs OpenCV as a dependency. Matplotlib is used for notebook figures.

```bash
git clone --single-branch --branch fastpose-vit https://github.com/EliasNoorzad/spacecraft-pose-estimation.git
cd spacecraft-pose-estimation
python -m pip install "albumentationsx==2.0.13" torch numpy Pillow matplotlib
```

With the original YOLO splits already extracted, run the modules from the repository root. Set these paths for your environment.

```bash
RAW=/content/drive/MyDrive/HST/DLVS3-HST
YOLO=/content/hst_yolo_pose_10k
OUT=/content/hst_annotations

python -m src.preprocess_fastposevit --root "$RAW" --yolo "$YOLO" --output "$OUT"
python -m src.validate_dataset --root "$RAW" --yolo "$YOLO" \
    --annotations "$OUT" --report "$OUT/validation_report.json" \
    --batch-size 16 --seed 42
```

The converter creates new files exclusively. To reuse existing annotations, run the validator directly with a fresh report filename. The notebook stops on partial annotation sets and timestamps subsequent reports.

### Annotation and loader interface

Each of `train.json`, `val.json` and `test.json` contains a list of records with `filename`, `hst_translation_m` (three values) and `hst_quaternion_wxyz` (four values). The shared `hst_bbox_annotations.json` maps each filename to its four pixel coordinates. The loader computes crop-dependent targets at access time. Pass the extracted image root as `dataset_root_dir` and the JSON directory as `annotation_dir`.

The default float32 batch is `(image, translation, rotation, bbox)` with shapes `(B, 3, 224, 224)`, `(B, 3)`, `(B, 4)` and `(B, 4)`. Setting `rotation_format="matrix"` gives `(B, 3, 3)` rotations. The notebook saves the four annotation files and `validation_report.json` to Drive after validation succeeds.

## Validation methodology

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
- [ ] Validation performance optimization
- [ ] Complete validation on the actual HST dataset
- [ ] FastPose-ViT model implementation
- [ ] Training
- [ ] Evaluation
- [ ] Comparison with other spacecraft pose estimation approaches

## References and acknowledgements

- Pierre Ancey, Andrew Price, Saqib Javed and Mathieu Salzmann. *FastPose-ViT: A Vision Transformer for Real-Time Spacecraft Pose Estimation*. IEEE/CVF Winter Conference on Applications of Computer Vision (WACV), 2026, pp. 7873–7882. [Paper](https://arxiv.org/abs/2512.09792) · [Authors’ project page](https://pierreancey.org/projects/fastpose-vit)
- The HST camera, pose utilities and dataset loader adapt the authors’ FastPose-ViT source. The adapted modules retain the upstream MIT license and copyright notice, © 2025 Pierre Ancey. [Official implementation](https://github.com/PierreAncey/FastPose-ViT) · [Upstream license](https://github.com/PierreAncey/FastPose-ViT/blob/main/LICENSE)
- Szabolcs Velkei, Csaba Goldschmidt and Károly Vass. *A large-scale, physically-based synthetic dataset for satellite pose estimation*. arXiv:2506.12782, 2025. The DLVS3-HST release supplies the Hubble imagery, calibration, transforms and landmarks used here. [Dataset paper](https://arxiv.org/abs/2506.12782) · [DLVS3-HST on Zenodo](https://zenodo.org/records/15731476)
