
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from onnx import FastONNXDetector


# ====================== User Config ======================
# ONNX inference config
# 这里用于快速调节推理阈值和 NMS 策略。
MODEL_PATH = "yolo/best.onnx"
CONF_THRES = 0.05
IOU_THRES = 0.45
NMS_MODE = "auto"  # auto | on | off
THREADS = max(1, (os.cpu_count() or 1) // 2)

# Screen capture config
# CAP_* 为 None 时表示使用整块监视器区域。
# monitor index in mss:
# 1 = primary monitor, 0 = all monitors virtual desktop
MONITOR_INDEX = 1
CAP_LEFT = None   # absolute screen x, e.g. 100
CAP_TOP = None    # absolute screen y, e.g. 100
CAP_WIDTH = None  # e.g. 800
CAP_HEIGHT = None # e.g. 600

# Loop config
# FPS<0 表示不做节流，以实际推理速度运行。
FPS = 20.0        # <0 means no fps limit
SHOW_WINDOW = False
PRINT_EMPTY = False
# =========================================================


def _norm_path(p: str) -> str:
    # 统一路径格式，便于做本地文件冲突判断。
    return os.path.normcase(os.path.abspath(p))


def _import_real_mss():
    """Import third-party mss package even when this file is named mss.py."""
    # 当前文件名就是 mss.py，这里显式规避同名导入冲突。
    script_path = Path(__file__).resolve()
    script_norm = _norm_path(str(script_path))
    script_dir_norm = _norm_path(str(script_path.parent))

    removed: List[str] = []
    kept: List[str] = []
    for p in sys.path:
        target = p if p else os.getcwd()
        if _norm_path(target) == script_dir_norm:
            removed.append(p)
        else:
            kept.append(p)

    prev = sys.modules.get("mss")
    if prev is not None:
        prev_file = getattr(prev, "__file__", None)
        if prev_file and _norm_path(prev_file) == script_norm:
            sys.modules.pop("mss", None)

    sys.path[:] = kept
    try:
        import mss as mss_pkg  # type: ignore
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "mss package is not installed in current environment. Run: python -m pip install mss"
        ) from e
    finally:
        for p in reversed(removed):
            sys.path.insert(0, p)

    mss_file = getattr(mss_pkg, "__file__", None)
    if mss_file and _norm_path(mss_file) == script_norm:
        raise RuntimeError("Failed to import third-party mss package due to local file name conflict.")

    return mss_pkg


MSS = _import_real_mss()


def _create_mss_client():
    # 兼容不同版本 mss 的实例化方式。
    if hasattr(MSS, "mss") and callable(getattr(MSS, "mss")):
        return MSS.mss()
    if hasattr(MSS, "MSS") and callable(getattr(MSS, "MSS")):
        return MSS.MSS()
    raise RuntimeError("Unsupported mss API: expected mss() or MSS class")


def _build_region(
    monitors: List[Dict[str, int]],
    monitor_index: int,
    left: int | None,
    top: int | None,
    width: int | None,
    height: int | None,
) -> Dict[str, int]:
    # 根据配置和显示器边界构造合法抓图区域，避免越界。
    if monitor_index < 0 or monitor_index >= len(monitors):
        raise ValueError(f"monitor_index must be in [0, {len(monitors) - 1}]")

    mon = monitors[monitor_index]
    mon_left = int(mon["left"])
    mon_top = int(mon["top"])
    mon_width = int(mon["width"])
    mon_height = int(mon["height"])

    l = mon_left if left is None else int(left)
    t = mon_top if top is None else int(top)
    w = mon_width if width is None else int(width)
    h = mon_height if height is None else int(height)

    if w <= 0 or h <= 0:
        raise ValueError("CAP_WIDTH and CAP_HEIGHT must be > 0")

    l = max(mon_left, l)
    t = max(mon_top, t)
    w = max(1, min(w, mon_left + mon_width - l))
    h = max(1, min(h, mon_top + mon_height - t))

    return {"left": int(l), "top": int(t), "width": int(w), "height": int(h)}


def _capture_region(sct, region: Dict[str, int]) -> np.ndarray:
    # mss 返回 BGRA，这里转换为 BGR 供 OpenCV/模型使用。
    shot = sct.grab(region)
    return np.asarray(shot, dtype=np.uint8)[:, :, :3]  # BGRA -> BGR


def _draw_detections(frame: np.ndarray, detections: List[Dict[str, float]]) -> np.ndarray:
    # 调试可视化：绘制中心点与类别置信度。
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
    # 启动前做基础配置校验。
    if NMS_MODE not in {"auto", "on", "off"}:
        raise ValueError("NMS_MODE must be one of: auto, on, off")
    if FPS == 0:
        raise ValueError("FPS cannot be 0, use negative value for unlimited")


def main() -> None:
    # 主流程：抓屏 -> ONNX 推理 -> 坐标打印 -> 可选窗口显示。
    _validate_config()

    detector = FastONNXDetector(
        model_path=MODEL_PATH,
        conf_thres=CONF_THRES,
        iou_thres=IOU_THRES,
        intra_op_threads=THREADS,
        nms_mode=NMS_MODE,
    )

    frame_interval = 0.0 if FPS < 0 else 1.0 / FPS
    show_window = SHOW_WINDOW

    with _create_mss_client() as sct:
        monitors = sct.monitors
        region = _build_region(
            monitors=monitors,
            monitor_index=MONITOR_INDEX,
            left=CAP_LEFT,
            top=CAP_TOP,
            width=CAP_WIDTH,
            height=CAP_HEIGHT,
        )

        next_tick = time.perf_counter()
        frame_id = 0

        print("capture_backend=mss")
        print(f"capture_region={region}, fps={FPS}, monitor_index={MONITOR_INDEX}")
        print("Press 'q' or ESC to quit.")

        while True:
            # 每帧抓图并推理。
            t0 = time.perf_counter()
            frame = _capture_region(sct, region)
            detections = detector.detect(frame)

            centers_local: List[Tuple[float, float]] = []
            centers_screen: List[Tuple[float, float]] = []
            for d in detections:
                # local 坐标是抓图区域内坐标，screen 坐标是绝对屏幕坐标。
                lx = float(d["center_x"])
                ly = float(d["center_y"])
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
                # 简单节流，尽量贴近目标 FPS。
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
