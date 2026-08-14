# -*- coding: utf-8 -*-

import os
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


# ====================== User Config ======================
# ONNX inference config
MODEL_PATH = "yolo/best.onnx"
CONF_THRES = 0.05
IOU_THRES = 0.45
NMS_MODE = "auto"  # auto | on | off
THREADS = max(1, (os.cpu_count() or 1) // 2)

# DXGI Desktop Duplication config.
# dxcam uses zero-based output indexes. Output[0] is usually the primary display.
DXGI_DEVICE_INDEX = 0
MONITOR_INDEX = 0
CAP_LEFT = None   # output-local x, e.g. 100
CAP_TOP = None    # output-local y, e.g. 100
CAP_WIDTH = None  # e.g. 800
CAP_HEIGHT = None # e.g. 600

# Loop config
FPS = 20.0        # <0 means no fps limit
SHOW_WINDOW = False
PRINT_EMPTY = False
# =========================================================


RegionDict = Dict[str, int]
DxgiRegion = Tuple[int, int, int, int]


def _import_dxcam():
    try:
        import dxcam as dxcam_pkg  # type: ignore
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "dxcam is not installed in current environment. "
            "Run: python -m pip install dxcam"
        ) from exc

    if not hasattr(dxcam_pkg, "create"):
        raise RuntimeError("Unsupported dxcam API: expected dxcam.create()")
    return dxcam_pkg


DXCAM = _import_dxcam()


def dxgi_output_info_text() -> str:
    output_info = getattr(DXCAM, "output_info", None)
    if not callable(output_info):
        return ""
    try:
        return str(output_info()).strip()
    except Exception:
        return ""


def format_output_info_inline(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", " | ")


def _create_dxcam_camera(device_idx: int, output_idx: int) -> Any:
    kwargs = {
        "device_idx": int(device_idx),
        "output_idx": int(output_idx),
        "output_color": "BGR",
        "backend": "dxgi",
        "processor_backend": "cv2",
    }
    try:
        return DXCAM.create(**kwargs)
    except TypeError as exc:
        legacy_kwargs = {
            "device_idx": int(device_idx),
            "output_idx": int(output_idx),
            "output_color": "BGR",
        }
        try:
            return DXCAM.create(**legacy_kwargs)
        except TypeError:
            raise exc


def _camera_grab(camera: Any, region: Optional[DxgiRegion] = None) -> np.ndarray:
    def grab_once() -> Any:
        kwargs: Dict[str, Any] = {"new_frame_only": False}
        if region is not None:
            kwargs["region"] = region
        try:
            return camera.grab(**kwargs)
        except TypeError:
            if region is None:
                return camera.grab()
            return camera.grab(region=region)

    frame = grab_once()
    deadline = time.perf_counter() + 0.05
    while frame is None and time.perf_counter() < deadline:
        time.sleep(0.001)
        frame = grab_once()

    if frame is None:
        raise RuntimeError("DXGI capture returned no frame")

    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        arr = arr[:, :, :3]
    else:
        raise RuntimeError(f"Unexpected DXGI frame shape: {arr.shape}")

    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8, copy=False)
    return np.ascontiguousarray(arr)


def _camera_full_region(camera: Any) -> Optional[DxgiRegion]:
    for attr in ("region", "_region"):
        value = getattr(camera, attr, None)
        if isinstance(value, (tuple, list)) and len(value) == 4:
            left, top, right, bottom = (int(v) for v in value)
            if right > left and bottom > top:
                return left, top, right, bottom
    return None


def _read_output_bounds(camera: Any) -> RegionDict:
    full_region = _camera_full_region(camera)
    if full_region is not None:
        left, top, right, bottom = full_region
        return {"left": left, "top": top, "width": right - left, "height": bottom - top}

    width = getattr(camera, "width", None)
    height = getattr(camera, "height", None)
    if width is not None and height is not None and int(width) > 0 and int(height) > 0:
        return {"left": 0, "top": 0, "width": int(width), "height": int(height)}

    frame = _camera_grab(camera)
    h, w = frame.shape[:2]
    return {"left": 0, "top": 0, "width": int(w), "height": int(h)}


class DXGICapture:
    def __init__(self, device_idx: int, output_idx: int) -> None:
        self.device_idx = int(device_idx)
        self.output_idx = int(output_idx)
        self._camera = _create_dxcam_camera(self.device_idx, self.output_idx)
        self.output = _read_output_bounds(self._camera)

    def __enter__(self) -> "DXGICapture":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()

    def release(self) -> None:
        stop = getattr(self._camera, "stop", None)
        if callable(stop) and bool(getattr(self._camera, "is_capturing", False)):
            try:
                stop()
            except Exception:
                pass

        release = getattr(self._camera, "release", None)
        if callable(release):
            release()

    def grab_region(self, region: RegionDict) -> np.ndarray:
        left = int(region["left"])
        top = int(region["top"])
        right = left + int(region["width"])
        bottom = top + int(region["height"])
        return _camera_grab(self._camera, (left, top, right, bottom))


def create_dxgi_client(device_idx: int, output_idx: int) -> DXGICapture:
    return DXGICapture(device_idx=device_idx, output_idx=output_idx)


def build_region(
    output: RegionDict,
    left: Optional[int],
    top: Optional[int],
    width: Optional[int],
    height: Optional[int],
) -> RegionDict:
    output_left = int(output["left"])
    output_top = int(output["top"])
    output_width = int(output["width"])
    output_height = int(output["height"])

    l = output_left if left is None else int(left)
    t = output_top if top is None else int(top)
    w = output_width if width is None else int(width)
    h = output_height if height is None else int(height)

    if w <= 0 or h <= 0:
        raise ValueError("CAP_WIDTH and CAP_HEIGHT must be > 0")

    l = max(output_left, l)
    t = max(output_top, t)
    w = max(1, min(w, output_left + output_width - l))
    h = max(1, min(h, output_top + output_height - t))
    return {"left": int(l), "top": int(t), "width": int(w), "height": int(h)}


def capture_region(capture: DXGICapture, region: RegionDict) -> np.ndarray:
    return capture.grab_region(region)


def _draw_detections(frame: np.ndarray, detections: List[Dict[str, float]]) -> np.ndarray:
    out = frame.copy()
    for det in detections:
        conf = float(det["confidence"])
        cls_id = int(det["class_id"])
        cx = int(round(float(det["center_x"])))
        cy = int(round(float(det["center_y"])))

        cv2.circle(out, (cx, cy), 4, (0, 255, 0), -1)
        cv2.putText(
            out,
            f"id:{cls_id} {conf:.2f} ({cx},{cy})",
            (cx + 6, cy - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return out


def _validate_config() -> None:
    if NMS_MODE not in {"auto", "on", "off"}:
        raise ValueError("NMS_MODE must be one of: auto, on, off")
    if FPS == 0:
        raise ValueError("FPS cannot be 0, use negative value for unlimited")
    if DXGI_DEVICE_INDEX < 0 or MONITOR_INDEX < 0:
        raise ValueError("DXGI_DEVICE_INDEX and MONITOR_INDEX must be >= 0")


def _load_detector_cls():
    try:
        from onnx import FastONNXDetector as detector_cls
    except ModuleNotFoundError as exc:
        if exc.name == "onnxruntime":
            raise ModuleNotFoundError(
                "onnxruntime is not installed in current environment. "
                "Run: python -m pip install onnxruntime"
            ) from exc
        raise
    return detector_cls


def main() -> None:
    _validate_config()
    DetectorCls = _load_detector_cls()

    detector = DetectorCls(
        model_path=MODEL_PATH,
        conf_thres=CONF_THRES,
        iou_thres=IOU_THRES,
        intra_op_threads=THREADS,
        nms_mode=NMS_MODE,
    )

    frame_interval = 0.0 if FPS < 0 else 1.0 / FPS
    show_window = SHOW_WINDOW

    with create_dxgi_client(DXGI_DEVICE_INDEX, MONITOR_INDEX) as cap:
        region = build_region(
            output=cap.output,
            left=CAP_LEFT,
            top=CAP_TOP,
            width=CAP_WIDTH,
            height=CAP_HEIGHT,
        )

        next_tick = time.perf_counter()
        frame_id = 0

        print("capture_backend=dxgi_desktop_duplication(dxcam)")
        output_info = dxgi_output_info_text()
        if output_info:
            print(f"dxgi_outputs={format_output_info_inline(output_info)}")
        print(
            f"capture_region={region}, fps={FPS}, "
            f"device_index={DXGI_DEVICE_INDEX}, output_index={MONITOR_INDEX}"
        )
        print("Press 'q' or ESC to quit.")

        while True:
            t0 = time.perf_counter()
            frame = capture_region(cap, region)
            detections = detector.detect(frame)

            centers_local: List[Tuple[float, float]] = []
            centers_screen: List[Tuple[float, float]] = []
            for det in detections:
                lx = float(det["center_x"])
                ly = float(det["center_y"])
                sx = lx + float(region["left"])
                sy = ly + float(region["top"])
                centers_local.append((lx, ly))
                centers_screen.append((sx, sy))

            if centers_local or PRINT_EMPTY:
                print(f"frame={frame_id} centers_local_xy={centers_local} centers_screen_xy={centers_screen}")

            infer_ms = (time.perf_counter() - t0) * 1000.0

            if show_window:
                vis = _draw_detections(frame, detections)
                cv2.putText(
                    vis,
                    f"infer={infer_ms:.2f}ms fps_limit={FPS:.2f}",
                    (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                try:
                    cv2.imshow("screen_infer", vis)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        break
                except cv2.error:
                    print("OpenCV GUI backend unavailable, auto-disable SHOW_WINDOW.")
                    show_window = False

            frame_id += 1

            if frame_interval > 0:
                next_tick += frame_interval
                sleep_s = next_tick - time.perf_counter()
                if sleep_s > 0:
                    time.sleep(sleep_s)
                else:
                    next_tick = time.perf_counter()

    if show_window:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
