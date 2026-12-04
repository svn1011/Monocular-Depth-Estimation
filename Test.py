import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DEPTH_ANYTHING_ROOT = ROOT / "Depth-Anything-V2"
if str(DEPTH_ANYTHING_ROOT) not in sys.path:
    sys.path.insert(0, str(DEPTH_ANYTHING_ROOT))

from depth_anything_v2.dpt import DepthAnythingV2  # noqa: E402


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
YOLO_DEVICE = 0 if DEVICE == "cuda" else "cpu"
DEPTH_CHECKPOINT = ROOT / "checkpoints" / "depth_anything_v2_vits.pth"
POSE_MODEL_PATH = DEPTH_ANYTHING_ROOT / "yolo11n-pose.pt"

# Use a higher-quality profile on CUDA and a lighter profile on CPU.
DEPTH_INPUT_SIZE = 518 if DEVICE == "cuda" else 392
DEPTH_INTERVAL = 1 if DEVICE == "cuda" else 3
POSE_IMAGE_SIZE = 640 if DEVICE == "cuda" else 512
POSE_CONFIDENCE = 0.30
CURRENT_DEPTH_WEIGHT = 0.70
RADAR_SIZE = 700
MAP_3D_SIZE = 900 if DEVICE == "cuda" else 760
CAMERA_HORIZONTAL_FOV_DEGREES = 70.0
DEPTH_CALIBRATION_SAMPLES = 30
POINT_CLOUD_DENSITY = 140 if DEVICE == "cuda" else 95
POINT_CLOUD_MIN_STEP = 3 if DEVICE == "cuda" else 5


def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(f"Required model file was not found: {path}")


def depth_percentile_bounds(depth):
    return tuple(float(value) for value in np.percentile(depth, (2.0, 98.0)))


def normalize_depth(depth, bounds=None):
    # Once calibration finishes, the same bounds are used for every frame.
    # A closer object therefore clips toward 1.0 instead of rescaling the map.
    depth_min, depth_max = bounds if bounds is not None else depth_percentile_bounds(depth)
    depth_range = float(depth_max - depth_min)
    if depth_range <= np.finfo(np.float32).eps:
        return np.zeros_like(depth, dtype=np.float32)
    return np.clip((depth - depth_min) / depth_range, 0.0, 1.0).astype(np.float32)


def load_models():
    for path in (DEPTH_CHECKPOINT, POSE_MODEL_PATH):
        require_file(path)

    pose_model = YOLO(str(POSE_MODEL_PATH))

    depth_model = DepthAnythingV2(
        encoder="vits",
        features=64,
        out_channels=[48, 96, 192, 384],
    )
    state_dict = torch.load(DEPTH_CHECKPOINT, map_location="cpu", weights_only=True)
    depth_model.load_state_dict(state_dict)
    depth_model.to(DEVICE).eval()
    return pose_model, depth_model


def open_camera():
    for camera_index in (0, 1):
        cap = cv2.VideoCapture(camera_index)
        if cap.isOpened():
            # Keep the newest frame instead of processing an old buffered one.
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            print(f"Using camera {camera_index}")
            return cap
        cap.release()
    return None


def zone_for_x(center_x, width):
    outer_left = int(width * 0.15)
    inner_left = int(width * 0.25)
    inner_right = int(width * 0.75)
    outer_right = int(width * 0.85)

    if inner_left < center_x < inner_right:
        return "CENTER", (0, 0, 255)
    if outer_left < center_x <= inner_left or inner_right <= center_x < outer_right:
        return "WARNING", (0, 255, 255)
    return "OUTER", (0, 255, 0)


def draw_zones(image):
    height, width = image.shape[:2]
    for fraction, thickness in ((0.15, 1), (0.25, 1), (0.5, 2), (0.75, 1), (0.85, 1)):
        x = int(width * fraction)
        cv2.line(image, (x, 0), (x, height), (0, 255, 0), thickness)


def depth_at_box(depth, box, frame_shape):
    frame_height, frame_width = frame_shape[:2]
    depth_height, depth_width = depth.shape
    x1, y1, x2, y2 = box

    # Use the central 50% of the person box. This rejects most background
    # pixels and makes the median depth considerably more stable.
    box_width = x2 - x1
    box_height = y2 - y1
    x1 += box_width * 0.25
    x2 -= box_width * 0.25
    y1 += box_height * 0.20
    y2 -= box_height * 0.20

    dx1 = int(np.clip(x1 * depth_width / frame_width, 0, depth_width - 1))
    dx2 = int(np.clip(x2 * depth_width / frame_width, dx1 + 1, depth_width))
    dy1 = int(np.clip(y1 * depth_height / frame_height, 0, depth_height - 1))
    dy2 = int(np.clip(y2 * depth_height / frame_height, dy1 + 1, depth_height))

    region = depth[dy1:dy2, dx1:dx2]
    return float(np.median(region)) if region.size else float("nan")


def render_radar(depth, people, frame_shape):
    """Create a top-down relative-range map from monocular inverse depth."""
    canvas = np.full((RADAR_SIZE, RADAR_SIZE, 3), 18, dtype=np.uint8)
    origin = np.array([RADAR_SIZE // 2, RADAR_SIZE - 45], dtype=np.float32)
    max_radius = RADAR_SIZE - 100
    half_fov = np.deg2rad(CAMERA_HORIZONTAL_FOV_DEGREES / 2.0)

    # Range rings and labels. These are normalized ranges, not meters.
    for fraction in (0.25, 0.50, 0.75, 1.0):
        radius = int(max_radius * fraction)
        cv2.ellipse(
            canvas,
            tuple(origin.astype(int)),
            (radius, radius),
            0,
            270 - np.rad2deg(half_fov),
            270 + np.rad2deg(half_fov),
            (60, 60, 60),
            1,
        )
        cv2.putText(
            canvas,
            f"{fraction:.2f}",
            (int(origin[0]) + 5, int(origin[1] - radius)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (130, 130, 130),
            1,
        )

    # Camera field-of-view boundaries.
    for angle in (-half_fov, half_fov):
        endpoint = origin + np.array(
            [np.sin(angle) * max_radius, -np.cos(angle) * max_radius]
        )
        cv2.line(canvas, tuple(origin.astype(int)), tuple(endpoint.astype(int)), (90, 90, 90), 1)

    # Treat each image column as one sonar ray. The high percentile selects a
    # nearby surface while being less sensitive than a single maximum pixel.
    scan_band = depth[int(depth.shape[0] * 0.30) :, :]
    column_proximity = np.percentile(scan_band, 85.0, axis=0)
    sample_columns = np.linspace(0, depth.shape[1] - 1, 180).astype(int)
    obstacle_points = []
    for column in sample_columns:
        proximity = float(np.clip(column_proximity[column], 0.0, 1.0))
        relative_range = np.clip(1.0 - proximity, 0.04, 1.0)
        angle = (column / max(depth.shape[1] - 1, 1) - 0.5) * 2.0 * half_fov
        radius = relative_range * max_radius
        point = origin + np.array([np.sin(angle) * radius, -np.cos(angle) * radius])
        obstacle_points.append(point.astype(np.int32))

    if obstacle_points:
        points = np.array(obstacle_points, dtype=np.int32)
        cv2.polylines(canvas, [points], False, (0, 180, 255), 2, cv2.LINE_AA)
        for point in points[::3]:
            cv2.circle(canvas, tuple(point), 2, (0, 230, 255), -1)

    # Add detected people as prominent radar targets.
    frame_width = frame_shape[1]
    for person in people:
        if not np.isfinite(person["proximity"]):
            continue
        angle = (person["center_x"] / max(frame_width - 1, 1) - 0.5) * 2.0 * half_fov
        relative_range = np.clip(1.0 - person["proximity"], 0.04, 1.0)
        radius = relative_range * max_radius
        point = origin + np.array([np.sin(angle) * radius, -np.cos(angle) * radius])
        point = point.astype(int)
        cv2.circle(canvas, tuple(point), 11, person["color"], -1, cv2.LINE_AA)
        cv2.circle(canvas, tuple(point), 16, person["color"], 2, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"P{person['number']}",
            (point[0] + 14, point[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )

    cv2.circle(canvas, tuple(origin.astype(int)), 9, (255, 255, 255), -1)
    cv2.putText(canvas, "CAMERA", (int(origin[0]) - 38, int(origin[1]) + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1)
    cv2.putText(canvas, "LIVE 2D RELATIVE-RANGE MAP", (18, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(canvas, "Orange: estimated obstacle surface", (18, 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 180, 255), 1)
    return canvas


def render_3d_map(frame, depth, people, yaw_degrees, pitch_degrees):
    """Reconstruct and render a relative-scale colored point cloud."""
    canvas = np.full((MAP_3D_SIZE, MAP_3D_SIZE, 3), 12, dtype=np.uint8)
    height, width = depth.shape
    # Sample substantially more pixels on the GPU profile while retaining a
    # lighter CPU fallback. At 518p, CUDA uses roughly a 3-pixel grid instead
    # of the previous 6-pixel grid (about four times as many 3D samples).
    step = max(POINT_CLOUD_MIN_STEP, min(height, width) // POINT_CLOUD_DENSITY)

    rows = np.arange(0, height, step)
    columns = np.arange(0, width, step)
    grid_x, grid_y = np.meshgrid(columns, rows)
    proximity = depth[grid_y, grid_x]

    # Convert inverse-depth proximity into a bounded relative forward range.
    z = 0.08 + (1.0 - proximity) * 0.92
    horizontal_fov = np.deg2rad(CAMERA_HORIZONTAL_FOV_DEGREES)
    fx = width / (2.0 * np.tan(horizontal_fov / 2.0))
    vertical_fov = 2.0 * np.arctan(height / (2.0 * fx))
    fy = height / (2.0 * np.tan(vertical_fov / 2.0))
    x = (grid_x - width / 2.0) * z / fx
    y = (grid_y - height / 2.0) * z / fy
    points = np.column_stack((x.ravel(), y.ravel(), z.ravel()))

    color_frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    colors = color_frame[grid_y, grid_x].reshape(-1, 3)

    yaw = np.deg2rad(yaw_degrees)
    pitch = np.deg2rad(pitch_degrees)
    rotation_y = np.array(
        [[np.cos(yaw), 0.0, np.sin(yaw)], [0.0, 1.0, 0.0],
         [-np.sin(yaw), 0.0, np.cos(yaw)]],
        dtype=np.float32,
    )
    rotation_x = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(pitch), -np.sin(pitch)],
         [0.0, np.sin(pitch), np.cos(pitch)]],
        dtype=np.float32,
    )

    center = np.array([0.0, 0.0, 0.52], dtype=np.float32)
    rotated = (points - center) @ (rotation_x @ rotation_y).T
    camera_distance = 1.8
    projection_depth = rotated[:, 2] + camera_distance
    valid = projection_depth > 0.1
    rotated = rotated[valid]
    colors = colors[valid]
    projection_depth = projection_depth[valid]

    focal = MAP_3D_SIZE * 0.78
    screen_x = MAP_3D_SIZE / 2.0 + focal * rotated[:, 0] / projection_depth
    screen_y = MAP_3D_SIZE / 2.0 + focal * rotated[:, 1] / projection_depth
    valid_screen = (
        (screen_x >= 0) & (screen_x < MAP_3D_SIZE)
        & (screen_y >= 0) & (screen_y < MAP_3D_SIZE)
    )
    screen_x = screen_x[valid_screen].astype(np.int32)
    screen_y = screen_y[valid_screen].astype(np.int32)
    colors = colors[valid_screen]
    visible_depth = projection_depth[valid_screen]

    # Draw the cloud with vectorized pixel writes. Ordering far-to-near makes
    # nearer samples win when multiple 3D points land on the same pixel.
    order = np.argsort(visible_depth)[::-1]
    ordered_x = screen_x[order]
    ordered_y = screen_y[order]
    ordered_colors = colors[order]
    for offset_x, offset_y in ((0, 0), (1, 0), (0, 1), (1, 1)):
        draw_x = np.clip(ordered_x + offset_x, 0, MAP_3D_SIZE - 1)
        draw_y = np.clip(ordered_y + offset_y, 0, MAP_3D_SIZE - 1)
        canvas[draw_y, draw_x] = ordered_colors

    # Project people into the same 3D view as bright target markers.
    for person in people:
        if not np.isfinite(person["proximity"]):
            continue
        person_z = 0.08 + (1.0 - person["proximity"]) * 0.92
        person_x = (person["center_x"] - width / 2.0) * person_z / fx
        person_y = (person["center_y"] - height / 2.0) * person_z / fy
        person_point = np.array([person_x, person_y, person_z], dtype=np.float32)
        person_rotated = (person_point - center) @ (rotation_x @ rotation_y).T
        person_projection_depth = person_rotated[2] + camera_distance
        if person_projection_depth <= 0.1:
            continue
        px = int(MAP_3D_SIZE / 2.0 + focal * person_rotated[0] / person_projection_depth)
        py = int(MAP_3D_SIZE / 2.0 + focal * person_rotated[1] / person_projection_depth)
        if 0 <= px < MAP_3D_SIZE and 0 <= py < MAP_3D_SIZE:
            cv2.circle(canvas, (px, py), 14, person["color"], 3, cv2.LINE_AA)
            cv2.putText(canvas, f"P{person['number']}", (px + 15, py - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    cv2.putText(canvas, "LIVE RELATIVE 3D MAP", (16, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2)
    cv2.putText(canvas, f"Yaw {yaw_degrees:.0f} | Pitch {pitch_degrees:.0f}", (16, 54),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (210, 210, 210), 1)
    cv2.putText(canvas, f"Visible points: {len(screen_x):,} | Sample step: {step}px", (16, 78),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 210, 210), 1)
    cv2.putText(canvas, "A/D rotate | W/S tilt | R reset", (16, MAP_3D_SIZE - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (210, 210, 210), 1)
    return canvas


def main():
    print(f"Using device: {DEVICE}")
    print(
        f"Profile: depth={DEPTH_INPUT_SIZE}, every {DEPTH_INTERVAL} frame(s), "
        f"pose={POSE_IMAGE_SIZE}"
    )
    if DEVICE == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    pose_model, depth_model = load_models()
    cap = open_camera()
    if cap is None:
        print("Cannot open camera 0 or 1. Close other camera applications and try again.")
        return

    frame_number = 0
    normalized_depth = None
    depth_colored = None
    displayed_fps = 0.0
    smoothed_raw_depth = None
    calibration_bounds = []
    fixed_depth_bounds = None
    map_yaw = 25.0
    map_pitch = -18.0

    try:
        while True:
            success, frame = cap.read()
            if not success:
                print("Cannot receive a camera frame.")
                break

            start_time = time.perf_counter()

            frame_number += 1

            depth_start = time.perf_counter()
            depth_ms = 0.0
            if normalized_depth is None or frame_number % DEPTH_INTERVAL == 0:
                # Autocast accelerates the transformer on NVIDIA Tensor Cores
                # without permanently converting model weights to half precision.
                with torch.autocast(
                    device_type=DEVICE,
                    dtype=torch.float16,
                    enabled=DEVICE == "cuda",
                ):
                    new_depth = depth_model.infer_image(
                        frame, input_size=DEPTH_INPUT_SIZE
                    )

                if (
                    smoothed_raw_depth is None
                    or smoothed_raw_depth.shape != new_depth.shape
                ):
                    smoothed_raw_depth = new_depth
                else:
                    smoothed_raw_depth = (
                        CURRENT_DEPTH_WEIGHT * new_depth
                        + (1.0 - CURRENT_DEPTH_WEIGHT) * smoothed_raw_depth
                    )

                if fixed_depth_bounds is None:
                    calibration_bounds.append(depth_percentile_bounds(smoothed_raw_depth))
                    if len(calibration_bounds) >= DEPTH_CALIBRATION_SAMPLES:
                        bounds_array = np.asarray(calibration_bounds, dtype=np.float32)
                        fixed_depth_bounds = (
                            float(np.median(bounds_array[:, 0])),
                            float(np.median(bounds_array[:, 1])),
                        )
                        print(
                            "Depth range locked: "
                            f"{fixed_depth_bounds[0]:.3f} to {fixed_depth_bounds[1]:.3f}"
                        )

                active_bounds = fixed_depth_bounds
                if active_bounds is None and calibration_bounds:
                    bounds_array = np.asarray(calibration_bounds, dtype=np.float32)
                    active_bounds = (
                        float(np.median(bounds_array[:, 0])),
                        float(np.median(bounds_array[:, 1])),
                    )
                normalized_depth = normalize_depth(smoothed_raw_depth, active_bounds)
                depth_colored = cv2.applyColorMap(
                    (normalized_depth * 255).astype(np.uint8), cv2.COLORMAP_MAGMA
                )
                depth_ms = (time.perf_counter() - depth_start) * 1000.0

            # The pose model already provides person boxes, so a separate YOLO
            # detection pass would duplicate almost all of the work.
            pose_start = time.perf_counter()
            pose_result = pose_model.predict(
                frame,
                classes=[0],
                conf=POSE_CONFIDENCE,
                imgsz=POSE_IMAGE_SIZE,
                device=YOLO_DEVICE,
                half=DEVICE == "cuda",
                verbose=False,
            )[0]
            pose_ms = (time.perf_counter() - pose_start) * 1000.0
            annotated = pose_result.plot(boxes=False, labels=False)
            draw_zones(annotated)
            people = []

            if pose_result.boxes is not None:
                for person_number, box_data in enumerate(pose_result.boxes, start=1):
                    x1, y1, x2, y2 = box_data.xyxy[0].cpu().numpy()
                    center_x = int((x1 + x2) / 2)
                    center_y = int((y1 + y2) / 2)
                    zone, color = zone_for_x(center_x, frame.shape[1])
                    relative_depth = depth_at_box(
                        normalized_depth, (x1, y1, x2, y2), frame.shape
                    )
                    people.append(
                        {
                            "number": person_number,
                            "center_x": center_x,
                            "center_y": center_y,
                            "proximity": relative_depth,
                            "color": color,
                        }
                    )

                    cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    cv2.circle(annotated, (center_x, center_y), 5, color, -1)
                    label = f"Person {person_number} | {zone} | proximity {relative_depth:.2f}"
                    text_y = max(int(y1) - 10, 20)
                    cv2.putText(
                        annotated,
                        label,
                        (int(x1), text_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        2,
                    )

            depth_display = depth_colored.copy()
            radar = render_radar(normalized_depth, people, frame.shape)
            map_3d = render_3d_map(
                frame, normalized_depth, people, map_yaw, map_pitch
            )
            instantaneous_fps = 1.0 / max(time.perf_counter() - start_time, 1e-9)
            displayed_fps = (
                instantaneous_fps
                if displayed_fps == 0.0
                else 0.90 * displayed_fps + 0.10 * instantaneous_fps
            )
            for image in (annotated, depth_display):
                cv2.putText(
                    image,
                    f"FPS: {displayed_fps:.2f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )
                cv2.putText(
                    image,
                    f"Depth: {depth_ms:.1f} ms | Pose: {pose_ms:.1f} ms",
                    (10, 58),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                )

            if fixed_depth_bounds is None:
                calibration_text = (
                    f"Calibrating fixed range: {len(calibration_bounds)}/"
                    f"{DEPTH_CALIBRATION_SAMPLES} - keep scene steady"
                )
            else:
                calibration_text = "Depth range LOCKED | Press C to recalibrate"
            cv2.putText(
                depth_display,
                calibration_text,
                (10, 84),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                2,
            )

            cv2.imshow("Human Detection, Pose, and Proximity", annotated)
            cv2.imshow("Live Relative Depth", depth_display)
            cv2.imshow("Live 2D Radar Map", radar)
            cv2.imshow("Live 3D Map", map_3d)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                calibration_bounds.clear()
                fixed_depth_bounds = None
                smoothed_raw_depth = None
                print("Depth range calibration restarted.")
            if key == ord("a"):
                map_yaw -= 5.0
            elif key == ord("d"):
                map_yaw += 5.0
            elif key == ord("w"):
                map_pitch = max(map_pitch - 5.0, -80.0)
            elif key == ord("s"):
                map_pitch = min(map_pitch + 5.0, 80.0)
            elif key == ord("r"):
                map_yaw, map_pitch = 25.0, -18.0
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
