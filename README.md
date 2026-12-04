# Real-Time Monocular Depth, Radar, and 3D Mapping

A real-time computer-vision application that converts a single webcam feed into:

- a stabilized monocular depth map;
- YOLO11 human detection and pose estimation;
- per-person relative proximity estimates;
- a live 2D radar-style obstacle map; and
- a rotatable, colorized 3D point-cloud view.

The project uses **Depth Anything V2 Small** for relative depth and **YOLO11n Pose** for detecting people and estimating poses. It automatically uses CUDA optimizations when a compatible NVIDIA GPU is available and falls back to a lighter CPU profile otherwise.

> [!IMPORTANT]
> This system estimates **relative depth**, not calibrated distance in meters. Accurate metric measurements require camera calibration and a metric-depth model or known-distance reference.

## Features

- Live webcam input with automatic camera `0`/`1` fallback
- Fixed depth-range calibration to prevent the color scale from changing whenever a closer object enters the scene
- Temporal smoothing for more stable depth output
- Human pose estimation and bounding boxes from a single YOLO pass
- Median proximity sampling from the center of each detected person
- Center, warning, and outer horizontal safety zones
- 2D radar view with approximately 180 depth-derived obstacle rays
- Colorized 3D point-cloud reconstruction
- Hardware-aware high-density point sampling
- Interactive 3D rotation and tilt
- CUDA mixed precision, TF32, and cuDNN acceleration when supported
- Hardware-aware inference resolution and update rate
- Live FPS, depth-inference time, and pose-inference time

## Output Windows

The application opens four live windows:

1. **Human Detection, Pose, and Proximity** -- camera image with poses, person boxes, zones, and proximity values.
2. **Live Relative Depth** -- stabilized color depth map and calibration state.
3. **Live 2D Radar Map** -- top-down relative-range view of obstacles and detected people.
4. **Live 3D Map** -- colorized point cloud reconstructed from the camera image and depth estimate.

## Requirements

- Python 3.10 or newer
- A webcam
- Windows, Linux, or macOS with OpenCV GUI support
- NVIDIA CUDA-capable GPU recommended for higher FPS

Python packages:

- `torch`
- `torchvision`
- `opencv-python`
- `numpy`
- `ultralytics`

## Installation

Clone the repository and enter the project directory:

```bash
git clone https://github.com/svn1011/Monocular-Depth-Estimation.git
cd Monocular-Depth-Estimation
```

Create and activate a virtual environment.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
pip install torch torchvision opencv-python numpy ultralytics
```

For NVIDIA GPU acceleration, install the CUDA-enabled PyTorch build appropriate for your system using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).

## Required Model Files

The repository is arranged with the required weights in these locations:

```text
Monocular-Depth-Estimation/
|-- Test.py
|-- checkpoints/
|   `-- depth_anything_v2_vits.pth
`-- Depth-Anything-V2/
    |-- yolo11n-pose.pt
    `-- depth_anything_v2/
        |-- dpt.py
        |-- dinov2.py
        |-- dinov2_layers/
        `-- util/
```

Do not rename or move these files unless the corresponding paths at the top of `Test.py` are updated.

## Running the Application

```bash
python Test.py
```

At startup, the program samples the scene and locks its depth-display range after 30 depth updates. Keep the camera reasonably steady during this brief calibration period. Once complete, the depth window displays `Depth range LOCKED`.

## Controls

| Key | Action |
|---|---|
| `Q` | Quit and close all windows |
| `C` | Restart fixed depth-range calibration |
| `A` / `D` | Rotate the 3D map left or right |
| `W` / `S` | Tilt the 3D map up or down |
| `R` | Reset the 3D viewpoint |

Make sure an OpenCV output window is focused when using the controls.

## Performance Profiles

The program selects its inference profile automatically:

| Device | Depth input | Depth update | Pose input |
|---|---:|---:|---:|
| CUDA GPU | 518 px | Every frame | 640 px |
| CPU | 392 px | Every third frame | 512 px |

The CUDA profile also uses a 900-pixel 3D canvas and a denser point grid; the CPU profile uses a 760-pixel canvas and lighter sampling.

These values can be adjusted near the top of `Test.py`:

```python
DEPTH_INPUT_SIZE = 518 if DEVICE == "cuda" else 392
DEPTH_INTERVAL = 1 if DEVICE == "cuda" else 3
POSE_IMAGE_SIZE = 640 if DEVICE == "cuda" else 512
POSE_CONFIDENCE = 0.30
POINT_CLOUD_DENSITY = 140 if DEVICE == "cuda" else 95
```

Lower input sizes or a larger `DEPTH_INTERVAL` improve FPS at the cost of spatial or temporal accuracy. Increasing `POINT_CLOUD_DENSITY` produces more 3D samples but adds projection and rendering work.

## How the Mapping Works

1. Depth Anything V2 predicts an inverse relative-depth value for each camera pixel.
2. Startup percentile bounds are collected and frozen, producing a stable display range.
3. YOLO11n Pose supplies person boxes and body keypoints.
4. The 2D radar treats sampled image columns as sonar-like rays and plots the nearest robust obstacle response within the assumed camera field of view.
5. The 3D view back-projects sampled pixels through an approximate pinhole-camera model and colors each point using the corresponding webcam pixel.

The default horizontal field of view is assumed to be 70 degrees:

```python
CAMERA_HORIZONTAL_FOV_DEGREES = 70.0
```

Changing this value to match the webcam's actual field of view will improve the shape of the 2D and 3D reconstructions.

## Limitations

- Depth values and radar rings are normalized relative ranges, not meters.
- A monocular model can change its raw depth scale as scene content changes; fixed calibration reduces display remapping but cannot make the model metrically absolute.
- The 3D point cloud uses an assumed camera field of view rather than measured intrinsic parameters.
- Reflective, transparent, textureless, or very dark surfaces may produce unreliable depth.
- The visualization represents the current camera frame and does not perform persistent SLAM, camera-motion tracking, or multi-frame world-map fusion.

## Troubleshooting

### The camera does not open

- Close applications that may already be using the webcam.
- Confirm that operating-system camera permissions allow Python access.
- The program automatically tries camera indices `0` and `1`.

### A model file is missing

Confirm that the repository structure matches the **Required Model Files** section. The program reports the exact missing path before inference starts.

### FPS is low

- Use a CUDA-enabled PyTorch installation with a compatible NVIDIA GPU.
- Reduce `DEPTH_INPUT_SIZE` or `POSE_IMAGE_SIZE`.
- Increase `DEPTH_INTERVAL` to reuse depth estimates for additional frames.
- Close other GPU-intensive applications.

### The map range looks incorrect

Point the camera at the normal operating scene and press `C`. Keep the scene steady until the range locks again.

## Model Credits

- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [DINOv2](https://github.com/facebookresearch/dinov2)

Review the upstream projects and model licenses before redistribution or commercial use.
