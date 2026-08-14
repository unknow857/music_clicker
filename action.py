# -*- coding: utf-8 -*-

import ctypes
import queue
import threading
import time
import traceback
from collections import defaultdict
from ctypes import wintypes
from dataclasses import dataclass
from typing import Any, DefaultDict, Dict, List, Optional, Set, Tuple
import cv2
import numpy as np

from dxgi_capture import (
    build_region as _build_region,
    capture_region as _capture_region,
    create_dxgi_client as _create_dxgi_client,
    dxgi_output_info_text as _dxgi_output_info_text,
    format_output_info_inline as _format_output_info_inline,
)



# ====================== User Config ======================
# 统一配置区：建议只在此修改超参数，主流程逻辑尽量不要直接改。

# ONNX inference
MODEL_PATH = "yolo/best.onnx"  # ONNX 模型路径。
CONF_THRES = 0.05  # 置信度阈值；越高越保守，越低越容易误触发。
NMS_MODE = "off"  # NMS 模式：auto | on | off。
THREADS = 6  # ONNXRuntime 线程数；通常按 CPU 核心数调优。
IOU_THRES = 0.5  # NMS 的 IoU 阈值（仅在 NMS_MODE=auto/on 时生效）。

# Screen capture
DXGI_DEVICE_INDEX = 0  # DXGI 设备索引；大多数单显卡机器保持 0。
MONITOR_INDEX = 0  # DXGI 输出索引；dxcam 中 0 通常是主屏。
CAP_LEFT = None  # 抓屏区域左上角 X；None 时后续自动按 lane 推导。
CAP_TOP = None  # 抓屏区域左上角 Y；None 时使用输出起点。
CAP_WIDTH = None  # 抓屏宽度；None 时后续自动按 lane 推导。
CAP_HEIGHT = None  # 抓屏高度；None 时使用输出高度。

# Judge by position (Y 轴判定带)
TRIGGER_Y_MIN = 700  # 判定带上边界（局部 Y）。
TRIGGER_Y_MAX = 930  # 判定带下边界（局部 Y）。

# High-difficulty timing logic
JUDGE_LINE_Y = (TRIGGER_Y_MIN + TRIGGER_Y_MAX) // 2  # 判定线 Y（通常取判定带中心）。
APPROACH_Y_MIN = TRIGGER_Y_MIN - 260  # 仅跟踪接近区域的最小 Y，提高稳定性。
TAP_SELECT_BELOW_JUDGE_PX = 50  # 短按候选允许低于判定线的最大像素。
HOLD_SELECT_BELOW_JUDGE_PX = 140  # 长按候选允许低于判定线的最大像素。
DEFAULT_NOTE_SPEED_PX_PER_SEC = 2300.0  # 音符默认速度（像素/秒）。
MIN_NOTE_SPEED_PX_PER_SEC = 700.0  # 速度估计下限。
MAX_NOTE_SPEED_PX_PER_SEC = 7000.0  # 速度估计上限。
SPEED_EMA_ALPHA = 0.35  # 速度 EMA 平滑系数。
TAP_EARLY_SEC = 0.028  # 短按提前触发时间（秒）。
TAP_LATE_SEC = 0.015  # 短按最晚容忍时间（秒）。
TAP_REARM_ABOVE_JUDGE_PX = 40.0  # 短按重置所需回到判定线以上的像素。
HOLD_KEEP_EXTRA_PX = 28.0  # 长按维持时额外容忍像素。

# Lane ranges on output X (detection X + CAP_LEFT)
LANES = [
    {"name": "lane_1", "x_min": 706, "x_max": 833, "key": "d"},  # 第1轨：X范围与映射按键。
    {"name": "lane_2", "x_min": 833, "x_max": 957, "key": "f"},  # 第2轨：X范围与映射按键。
    {"name": "lane_3", "x_min": 957, "x_max": 1088, "key": "j"},  # 第3轨：X范围与映射按键。
    {"name": "lane_4", "x_min": 1088, "x_max": 1217, "key": "k"},  # 第4轨：X范围与映射按键。
]

LANES_LEFT = int(min(float(lane["x_min"]) for lane in LANES))  # 所有轨道最左边界。
LANES_RIGHT = int(max(float(lane["x_max"]) for lane in LANES))  # 所有轨道最右边界。

if CAP_LEFT is None:
    CAP_LEFT = LANES_LEFT  # 未指定时从 lane 左边界开始抓。
if CAP_WIDTH is None:
    CAP_WIDTH = max(1, LANES_RIGHT - int(CAP_LEFT))  # 未指定时覆盖全部 lane 宽度。

# 类别到动作类型映射：0=点按，1=长按
CLASS_TO_ACTION_TYPE = {
    0: 0,  # class 0 -> 点按
    1: 1,  # class 1 -> 长按
}

# Keyboard action behavior
ENABLE_KEYBOARD_ACTION = True  # 是否真实发送按键；调试期可先 False。
TRIGGER_COOLDOWN_SEC = 0  # 同一 lane 触发冷却时间（秒）。
INPUT_MODE = "scancode"  # 按键注入模式：scancode | vk。
TAP_DURATION_SEC = 0.01  # 点按按下持续时间（秒）。
PRINT_KEY_IO_LOG = False  # 是否打印按键注入明细日志。
PRINT_HOLD_REFRESH_LOG = False  # 是否打印长按续期日志。

# Per-lane tracking + ETA scheduling
TRACK_MATCH_MAX_DIST_PX = 150.0  # 轨迹匹配最大距离（像素）。
TRACK_SHORT_MISS_SEC = 0.030  # 轨迹短时丢失容忍（秒）。
TRACK_CONFIRM_FRAMES = 2  # 触发前最少确认帧数。
ONE_SHOT_CONF_THRES = 0.72  # 高置信一帧触发阈值。
ONE_SHOT_NEAR_LINE_PX = 52.0  # 高置信一帧触发的近判定线距离（像素）。
ETA_FREEZE_NEAR_LINE_PX = 28.0  # 近判定线时冻结 ETA 的距离（像素）。
KALMAN_SPEED_GAIN = 0.35  # 速度 Kalman 增益。
TRACK_SPEED_BLEND = 0.70  # 速度融合权重（EMA 与 Kalman）。

# 固定动作提前量。轨迹命中时刻已经基于抓帧时间计算，因此这里不要再包含
# 抓屏、排队或推理耗时；只填写经外部判定校准得到的输入/游戏响应提前量。
ACTION_LEAD_SEC = 0.030
TRIGGER_OFFSET_TAP_SEC = 0.000  # 短按额外时间偏移（秒）。
TRIGGER_OFFSET_HOLD_SEC = 0.000  # 长按额外时间偏移（秒）。

CHORD_MERGE_SEC = 0.004  # 和弦合并窗口（秒）。
LANE_DEDUPE_WINDOW_SEC = 0.010  # 同 lane 去重窗口（秒）。
TAP_MIN_HOLD_SEC = 0.012  # 点按最小按住时间（秒）。

LONG_TAIL_RELEASE_EARLY_PX = 20.0  # 长按尾部提前释放像素阈值。
LONG_LOST_RELEASE_SEC = 0.180  # 长按丢失后强制释放时间（秒）。
LONG_HOLD_TIMEOUT_SEC = 4.20  # 长按超时保护（秒）。
LN_MIN_DURATION_SEC = 0.05  # LN 预测长度下限（秒）。
LN_MAX_DURATION_SEC = 4.00  # LN 预测长度上限（秒）。
LN_RELEASE_TIME_EARLY_SEC = 0.010  # 按预测释放时间提前量（秒）。

ENABLE_HIGH_PRECISION_TIMER = True
WINDOWS_TIMER_RESOLUTION_MS = 1
PRECISE_WAIT_COARSE_SEC = 0.0025
PRECISE_WAIT_SPIN_SEC = 0.0010

TIMING_LOG_EVERY = 24  # 每 N 次触发打印一次时序日志。
TIMING_LOG_KEEP_MAX = 600  # 时序日志最大保留条数。

# Loop behavior
FPS = 60.0  # 主循环目标帧率；<0 表示不限速。
CAPTURE_FPS = 100.0  # 抓屏线程目标帧率；<0 表示不限速。
CAPTURE_QUEUE_MAX = 1  # 实时链路只保留最新抓帧，避免处理陈旧画面。
INFER_QUEUE_MAX = 1  # 实时链路只保留最新推理结果。
SCHEDULER_IDLE_SLEEP_SEC = 0.0015  # 调度线程空转休眠时长（秒）。
SHOW_WINDOW = False  # 是否显示可视化窗口。
PRINT_EMPTY = False  # 无触发时是否打印帧信息。
PRINT_TRIGGER_LOG = False  # 是否打印触发日志。
HEARTBEAT_EVERY = -1  # 心跳日志间隔（按帧）；<=0 关闭。

# Latency metrics: capture-start -> action-trigger
ENABLE_DECISION_LATENCY = True  # 是否统计决策延迟。
PRINT_LATENCY_PER_ACTION = False  # 是否每次触发打印延迟。
LATENCY_SUMMARY_EVERY = 20  # 每 N 次触发打印延迟汇总。
# =========================================================


# ---------------------- SendInput ------------------------
# 杩欎竴娈垫槸 Windows 鍘熺敓杈撳叆娉ㄥ叆瀹氫箟銆?
# 瀹冪粫杩囨枃鏈緭鍏ュ眰锛岀洿鎺ュ彂閫佹寜閿簨浠讹紝鏇撮€傚悎娓告垙鍦烘櫙銆?
if hasattr(wintypes, "ULONG_PTR"):
    ULONG_PTR = wintypes.ULONG_PTR
else:
    ULONG_PTR = ctypes.c_ulonglong if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_ulong

INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008

KEY_TO_VK = {
    "d": 0x44,
    "f": 0x46,
    "j": 0x4A,
    "k": 0x4B,
}


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("u", _INPUTUNION),
    ]

SendInput = ctypes.windll.user32.SendInput
SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int)
SendInput.restype = wintypes.UINT

MapVirtualKeyW = ctypes.windll.user32.MapVirtualKeyW
MapVirtualKeyW.argtypes = (wintypes.UINT, wintypes.UINT)
MapVirtualKeyW.restype = wintypes.UINT

GetAsyncKeyState = ctypes.windll.user32.GetAsyncKeyState
GetAsyncKeyState.argtypes = (ctypes.c_int,)
GetAsyncKeyState.restype = ctypes.c_short

SwitchToThread = ctypes.windll.kernel32.SwitchToThread
SwitchToThread.argtypes = ()
SwitchToThread.restype = wintypes.BOOL

MAPVK_VK_TO_VSC = 0
# ---------------------------------------------------------

def _load_detector_cls():
    # 寤惰繜瀵煎叆鎺ㄧ悊绫伙紝閬垮厤鍚姩鏃跺洜渚濊禆缂哄け鐩存帴閫€鍑恒€?
    # 浠呭湪瀹為檯鎺ㄧ悊鏃跺鍏ワ紝鎶ラ敊浼氭洿鑱氱劍銆?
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


def _lane_for_x(x_local: float) -> Optional[Dict[str, object]]:
    # 鏍规嵁鐩爣妯悜浣嶇疆鍒ゆ柇鎵€灞?lane銆?
    for lane in LANES:
        if float(lane["x_min"]) <= x_local < float(lane["x_max"]):
            return lane
    return None


def _is_y_in_trigger_band(y_local: float) -> bool:
    return TRIGGER_Y_MIN <= y_local <= TRIGGER_Y_MAX


def _long_note_trigger_y(y1_local: float, y2_local: float, hold_active: bool) -> Tuple[bool, float]:
    # 闀挎潯璧锋寜锛氱敤妗嗕笅杈圭紭杩涘叆鍒ゅ畾鍖猴紝閬垮厤闀挎潯杩囬暱鏃朵腑蹇冪偣鍋忕瀵艰嚧婕忚Е鍙戙€?
    # 闀挎潯鎸佹湁锛氬彧瑕佹浠嶄笌鍒ゅ畾鍖烘湁閲嶅彔灏辩画鏈燂紝鐩村埌灏鹃儴绂诲紑鍒ゅ畾鍖恒€?
    y_top = min(y1_local, y2_local)
    y_bottom = max(y1_local, y2_local)
    # Overlap test between [y_top, y_bottom] and [TRIGGER_Y_MIN, TRIGGER_Y_MAX].
    in_band_overlap = (y_bottom >= TRIGGER_Y_MIN) and (y_top <= TRIGGER_Y_MAX)
    if hold_active:
        return in_band_overlap, y_bottom
    # 鍒濇瑙﹀彂浠嶄互闀挎潯搴曡竟杩涘叆鍒ゅ畾甯︿负涓伙紝閬垮厤杩囨棭璧锋寜銆?
    return in_band_overlap and (y_bottom >= TRIGGER_Y_MIN), y_bottom


def _is_vk_pressed(vk_code: int) -> bool:
    return bool(GetAsyncKeyState(int(vk_code)) & 0x8000)




def _yield_thread() -> None:
    # 绛夊緟涓嬩竴甯ф椂璁╁嚭 CPU锛岄伩鍏?busy-spin 鎶㈠崰鎺ㄧ悊绾跨▼銆?
    try:
        SwitchToThread()
    except Exception:
        pass

def _send_key_event(key_name: str, key_up: bool) -> bool:
    # 缁熶竴灏佽鎸夐敭鎸変笅/鎶捣锛屾寜 INPUT_MODE 閫夋嫨鍙戦€佹柟寮忋€?
    vk = KEY_TO_VK.get(key_name.lower())  # 鏍规嵁鎸夐敭鍚嶈幏鍙栧搴旇櫄鎷熼敭鐮併€?
    if vk is None:
        return False
    flags = KEYEVENTF_KEYUP if key_up else 0
    # 鏍规嵁 key_up 鍙傛暟鍐冲畾鏄寜涓嬭繕鏄姮璧蜂簨浠躲€?
    w_vk = int(vk)  # 榛樿浣跨敤铏氭嫙閿爜銆?
    w_scan = 0  # 鎵弿鐮佹ā寮忎笅浼氳鏇挎崲涓哄疄闄?scan銆?

    if INPUT_MODE == "scancode":
        scan = int(MapVirtualKeyW(int(vk), MAPVK_VK_TO_VSC))
        # scancode 妯″紡涓嬪厛鎶婅櫄鎷熼敭鐮佽浆鎹负鎵弿鐮併€?
        if scan == 0:
            # 鎵弿鐮佽浆鎹㈠け璐ユ椂鐩存帴杩斿洖锛岄伩鍏嶅彂閫佹棤鏁堜簨浠躲€?
            if PRINT_KEY_IO_LOG:
                print(f"[keyio] key={key_name} event={'up' if key_up else 'down'} mode={INPUT_MODE} send_ok=False reason=no_scancode")
            return False
        flags |= KEYEVENTF_SCANCODE
        w_vk = 0
        w_scan = scan

    elif INPUT_MODE != "vk":
        raise ValueError("INPUT_MODE must be one of: scancode, vk")

    inp = INPUT()
    inp.type = INPUT_KEYBOARD
    inp.ki = KEYBDINPUT(
        wVk=w_vk,
        wScan=w_scan,
        dwFlags=flags,
        time=0,
        dwExtraInfo=0,
    )

    sent = SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
    ok = sent == 1

    if PRINT_KEY_IO_LOG:
        vk_state = "down" if _is_vk_pressed(vk) else "up"
        print(
            f"[keyio] key={key_name} event={'up' if key_up else 'down'} mode={INPUT_MODE} "
            f"send_ok={ok} vk_state={vk_state}"
        )

    return ok


def _key_down(key_name: str) -> bool:
    return _send_key_event(key_name, key_up=False)


def _key_up(key_name: str) -> bool:
    return _send_key_event(key_name, key_up=True)


def _key_tap(key_name: str) -> bool:
    # 闈為樆濉炵偣鎸夛細绔嬪嵆鍙戦€?down+up銆?
    ok1 = _key_down(key_name)
    ok2 = _key_up(key_name)
    return ok1 and ok2

def _is_process_admin() -> Optional[bool]:
    # 妫€鏌ュ綋鍓嶈繘绋嬫槸鍚︿负绠＄悊鍛樸€?
    # 鑻ユ父鎴忎负绠＄悊鍛樿繍琛岃€岃剼鏈笉鏄紝Windows 鍙兘鎷︽埅娉ㄥ叆銆?
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return None

def _draw_detections(frame: np.ndarray, detections: List[Dict[str, float]]) -> np.ndarray:
    # 璋冭瘯鍙鍖栵細缁樺埗妫€娴嬩腑蹇冪偣涓庣疆淇″害銆?
    out = frame.copy()
    for det in detections:
        cx = int(round(float(det["center_x"])))
        cy = int(round(float(det["center_y"])))
        conf = float(det["confidence"])
        cls_id = int(det["class_id"])
        cv2.circle(out, (cx, cy), 4, (0, 255, 0), -1)
        cv2.putText(
            out,
            f"c{cls_id} {conf:.2f}",
            (cx + 6, cy - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return out


@dataclass
class NoteObservation:
    lane_name: str
    lane: Dict[str, object]
    key_name: str
    cls_id: int
    action_type: int
    conf: float
    cx: float
    cy: float
    top: float
    bottom: float
    head_y: float
    dist_to_line: float


@dataclass
class LaneTrack:
    track_id: int
    lane_name: str
    lane: Dict[str, object]
    key_name: str
    cls_id: int
    action_type: int
    first_seen_ts: float
    last_seen_ts: float
    seen_frames: int = 0
    missed_since_ts: Optional[float] = None

    last_conf: float = 0.0
    center_x: float = 0.0
    center_y: float = 0.0
    top_y: float = 0.0
    bottom_y: float = 0.0
    head_y: float = 0.0
    dist_to_line: float = 0.0

    prev_head_y: Optional[float] = None
    prev_seen_ts: Optional[float] = None
    speed_ema: float = DEFAULT_NOTE_SPEED_PX_PER_SEC
    speed_kalman: float = DEFAULT_NOTE_SPEED_PX_PER_SEC

    eta_sec: Optional[float] = None
    predicted_hit_frozen_ts: Optional[float] = None
    predicted_hit_ts: Optional[float] = None
    scheduled_press_ts: Optional[float] = None

    press_sent_ts: Optional[float] = None
    release_sent_ts: Optional[float] = None
    hold_active: bool = False
    hold_timeout_ts: Optional[float] = None
    ln_height_px: Optional[float] = None
    predicted_release_ts: Optional[float] = None
    ln_duration_est_sec: Optional[float] = None


@dataclass
class TimingRecord:
    track_id: int
    lane_name: str
    action_type: int
    detected_ts: float
    predicted_eta_ms: Optional[float]
    predicted_hit_ts: Optional[float]
    scheduled_press_ts: Optional[float]
    actual_press_ts: float


@dataclass
class CapturePacket:
    frame_id: int
    capture_start_ts: float
    observation_ts: float
    frame: np.ndarray


@dataclass
class InferencePacket:
    frame_id: int
    capture_start_ts: float
    observation_ts: float
    infer_start_ts: float
    frame: np.ndarray
    detections: List[Dict[str, float]]
    infer_done_ts: float


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _queue_put_latest(q: "queue.Queue[Any]", item: Any) -> None:
    # 实时流水线宁可丢帧也不能积压：每次发布前清空旧包，仅保留最新包。
    while True:
        try:
            q.get_nowait()
        except queue.Empty:
            break
    q.put_nowait(item)


def _enter_high_precision_timer() -> bool:
    if not ENABLE_HIGH_PRECISION_TIMER:
        return False
    if not hasattr(ctypes.windll, "winmm"):
        return False
    try:
        return ctypes.windll.winmm.timeBeginPeriod(int(WINDOWS_TIMER_RESOLUTION_MS)) == 0
    except Exception:
        return False


def _leave_high_precision_timer(enabled: bool) -> None:
    if not enabled:
        return
    try:
        ctypes.windll.winmm.timeEndPeriod(int(WINDOWS_TIMER_RESOLUTION_MS))
    except Exception:
        pass


def _precise_wait_until(target_ts: float) -> None:
    while True:
        now = time.perf_counter()
        remain = target_ts - now
        if remain <= 0:
            return
        if remain > PRECISE_WAIT_COARSE_SEC:
            time.sleep(remain - PRECISE_WAIT_COARSE_SEC)
            continue
        if remain > PRECISE_WAIT_SPIN_SEC:
            _yield_thread()
            continue
        # Final short spin window for sub-ms alignment.
        while time.perf_counter() < target_ts:
            pass
        return


def _update_speed_ema(
    prev_y: Optional[float],
    prev_t: Optional[float],
    curr_y: float,
    curr_t: float,
    prev_speed: float,
) -> float:
    if prev_y is None or prev_t is None:
        return prev_speed
    dt = curr_t - prev_t
    if dt <= 1e-4 or dt > 0.20:
        return prev_speed
    dy = curr_y - prev_y
    if dy <= 0.4:
        return prev_speed
    inst_speed = _clamp(dy / dt, MIN_NOTE_SPEED_PX_PER_SEC, MAX_NOTE_SPEED_PX_PER_SEC)
    return (1.0 - SPEED_EMA_ALPHA) * prev_speed + SPEED_EMA_ALPHA * inst_speed


def _update_speed_kalman(prev_speed: float, inst_speed: float) -> float:
    gain = _clamp(KALMAN_SPEED_GAIN, 0.01, 1.0)
    return prev_speed + gain * (inst_speed - prev_speed)


def _track_speed(track: LaneTrack) -> float:
    blend = _clamp(TRACK_SPEED_BLEND, 0.0, 1.0)
    speed = blend * track.speed_ema + (1.0 - blend) * track.speed_kalman
    return _clamp(speed, MIN_NOTE_SPEED_PX_PER_SEC, MAX_NOTE_SPEED_PX_PER_SEC)


def _eta_to_judge_line(head_y: float, speed_px_per_sec: float) -> float:
    speed = max(MIN_NOTE_SPEED_PX_PER_SEC, speed_px_per_sec)
    return (float(JUDGE_LINE_Y) - head_y) / speed


def _is_tap_candidate_y(y_screen: float) -> bool:
    return APPROACH_Y_MIN <= y_screen <= float(JUDGE_LINE_Y) + TAP_SELECT_BELOW_JUDGE_PX


def _is_long_candidate_y(bottom_y_screen: float) -> bool:
    return APPROACH_Y_MIN <= bottom_y_screen <= float(JUDGE_LINE_Y) + HOLD_SELECT_BELOW_JUDGE_PX


def _is_hold_body_overlap(top_y_screen: float, bottom_y_screen: float) -> bool:
    keep_min = float(TRIGGER_Y_MIN) - HOLD_KEEP_EXTRA_PX
    keep_max = float(TRIGGER_Y_MAX) + HOLD_KEEP_EXTRA_PX
    return (bottom_y_screen >= keep_min) and (top_y_screen <= keep_max)


def _build_lane_observations(
    detections: List[Dict[str, float]],
    region_left: float,
    region_top: float,
) -> Dict[str, List[NoteObservation]]:
    lane_obs: Dict[str, List[NoteObservation]] = {}
    for det in detections:
        cls_id = int(det["class_id"])
        action_type = CLASS_TO_ACTION_TYPE.get(cls_id)
        if action_type not in (0, 1):
            continue

        cx = float(det["center_x"]) + region_left
        cy = float(det["center_y"]) + region_top
        lane = _lane_for_x(cx)
        if lane is None:
            continue
        lane_name = str(lane["name"])
        key_name = str(lane["key"]).lower()
        conf = float(det["confidence"])

        y1 = float(det.get("y1", det["center_y"])) + region_top
        y2 = float(det.get("y2", det["center_y"])) + region_top
        top = min(y1, y2)
        bottom = max(y1, y2)

        if action_type == 0:
            if not _is_tap_candidate_y(cy):
                continue
            head_y = cy
        else:
            if not _is_long_candidate_y(bottom) and not _is_hold_body_overlap(top, bottom):
                continue
            head_y = bottom

        obs = NoteObservation(
            lane_name=lane_name,
            lane=lane,
            key_name=key_name,
            cls_id=cls_id,
            action_type=action_type,
            conf=conf,
            cx=cx,
            cy=cy,
            top=top,
            bottom=bottom,
            head_y=head_y,
            dist_to_line=float(JUDGE_LINE_Y) - head_y,
        )
        lane_obs.setdefault(lane_name, []).append(obs)
    return lane_obs


def _association_cost(track: LaneTrack, obs: NoteObservation, now_t: float) -> float:
    dt = max(0.0, now_t - track.last_seen_ts)
    pred_y = track.head_y + _track_speed(track) * dt
    return abs(obs.head_y - pred_y)


def _associate_lane_tracks(
    tracks: List[LaneTrack],
    observations: List[NoteObservation],
    now_t: float,
) -> Tuple[List[Tuple[LaneTrack, NoteObservation]], List[LaneTrack], List[NoteObservation]]:
    if not tracks or not observations:
        return [], list(tracks), list(observations)

    pairs: List[Tuple[float, int, int]] = []
    for ti, track in enumerate(tracks):
        for oi, obs in enumerate(observations):
            if track.action_type != obs.action_type:
                continue
            cost = _association_cost(track, obs, now_t)
            if cost <= TRACK_MATCH_MAX_DIST_PX:
                pairs.append((cost, ti, oi))

    pairs.sort(key=lambda x: x[0])
    used_t: Set[int] = set()
    used_o: Set[int] = set()
    matched: List[Tuple[LaneTrack, NoteObservation]] = []
    for _, ti, oi in pairs:
        if ti in used_t or oi in used_o:
            continue
        used_t.add(ti)
        used_o.add(oi)
        matched.append((tracks[ti], observations[oi]))

    unmatched_tracks = [track for idx, track in enumerate(tracks) if idx not in used_t]
    unmatched_obs = [obs for idx, obs in enumerate(observations) if idx not in used_o]
    return matched, unmatched_tracks, unmatched_obs


def _update_track_from_observation(track: LaneTrack, obs: NoteObservation, observation_ts: float) -> None:
    prev_head = track.head_y if track.seen_frames > 0 else None
    prev_ts = track.last_seen_ts if track.seen_frames > 0 else None

    track.prev_head_y = prev_head
    track.prev_seen_ts = prev_ts
    track.last_seen_ts = observation_ts
    track.seen_frames += 1
    track.missed_since_ts = None

    track.cls_id = obs.cls_id
    track.last_conf = obs.conf
    track.center_x = obs.cx
    track.center_y = obs.cy
    track.top_y = obs.top
    track.bottom_y = obs.bottom
    track.head_y = obs.head_y
    track.dist_to_line = obs.dist_to_line
    if track.action_type == 1:
        ln_height_px = max(1.0, track.bottom_y - track.top_y)
        if track.ln_height_px is None:
            track.ln_height_px = ln_height_px
        else:
            # Keep the longest observed LN box to reduce occlusion-induced under-estimation.
            track.ln_height_px = max(track.ln_height_px, ln_height_px)

    track.speed_ema = _update_speed_ema(
        prev_y=prev_head,
        prev_t=prev_ts,
        curr_y=track.head_y,
        curr_t=observation_ts,
        prev_speed=track.speed_ema,
    )

    if prev_head is not None and prev_ts is not None:
        dt = observation_ts - prev_ts
        if 1e-4 < dt <= 0.20:
            dy = track.head_y - prev_head
            if dy > 0.4:
                inst_speed = _clamp(dy / dt, MIN_NOTE_SPEED_PX_PER_SEC, MAX_NOTE_SPEED_PX_PER_SEC)
                track.speed_kalman = _update_speed_kalman(track.speed_kalman, inst_speed)

    raw_eta = _eta_to_judge_line(track.head_y, _track_speed(track))
    raw_hit_ts = observation_ts + raw_eta
    if abs(track.dist_to_line) <= ETA_FREEZE_NEAR_LINE_PX:
        # Freeze the absolute hit timestamp. Freezing the remaining ETA and then
        # adding it to every newer frame timestamp would move the target later.
        if track.predicted_hit_frozen_ts is None:
            track.predicted_hit_frozen_ts = raw_hit_ts
        predicted_hit_ts = track.predicted_hit_frozen_ts
    else:
        track.predicted_hit_frozen_ts = None
        predicted_hit_ts = raw_hit_ts

    track.predicted_hit_ts = predicted_hit_ts
    track.eta_sec = predicted_hit_ts - observation_ts

    if track.hold_active:
        _refresh_hold_release_deadline(track)


def _is_one_shot_track(track: LaneTrack) -> bool:
    return (
        track.last_conf >= ONE_SHOT_CONF_THRES
        and abs(track.dist_to_line) <= ONE_SHOT_NEAR_LINE_PX
    )


def _schedule_press_time(track: LaneTrack, action_lead_sec: float) -> Optional[float]:
    if track.predicted_hit_ts is None:
        return None
    offset = TRIGGER_OFFSET_HOLD_SEC if track.action_type == 1 else TRIGGER_OFFSET_TAP_SEC
    return track.predicted_hit_ts - action_lead_sec - offset


def _is_press_due(track: LaneTrack, decision_now: float) -> bool:
    return (
        track.press_sent_ts is None
        and track.scheduled_press_ts is not None
        and track.scheduled_press_ts <= decision_now + CHORD_MERGE_SEC
    )


def _refresh_hold_release_deadline(track: LaneTrack) -> Optional[float]:
    """Create or monotonically extend a long-note release deadline."""
    if track.action_type != 1 or track.press_sent_ts is None or track.predicted_hit_ts is None:
        return track.predicted_release_ts

    speed_for_release = _track_speed(track)
    ln_height_px = (
        track.ln_height_px
        if track.ln_height_px is not None
        else max(1.0, track.bottom_y - track.top_y)
    )
    ln_duration = _clamp(
        ln_height_px / speed_for_release,
        LN_MIN_DURATION_SEC,
        LN_MAX_DURATION_SEC,
    )
    track.ln_duration_est_sec = ln_duration

    absolute_timeout = track.press_sent_ts + LONG_HOLD_TIMEOUT_SEC
    candidate_release_ts = max(
        track.press_sent_ts,
        track.press_sent_ts + ln_duration - LN_RELEASE_TIME_EARLY_SEC,
    )
    candidate_release_ts = min(candidate_release_ts, absolute_timeout)
    if track.predicted_release_ts is None or candidate_release_ts > track.predicted_release_ts:
        track.predicted_release_ts = candidate_release_ts
    track.hold_timeout_ts = absolute_timeout
    return track.predicted_release_ts


def _hold_release_reason(
    track: LaneTrack,
    now_t: float,
    *,
    allow_visual_release: bool,
) -> Optional[str]:
    """Return the first due release reason using the scheduler's wall clock."""
    if track.predicted_release_ts is not None and now_t >= track.predicted_release_ts:
        return "predicted_release"
    if allow_visual_release and track.top_y >= float(JUDGE_LINE_Y) - LONG_TAIL_RELEASE_EARLY_PX:
        return "tail_release_visual"
    if track.missed_since_ts is not None and now_t - track.missed_since_ts > LONG_LOST_RELEASE_SEC:
        return "lost_too_long"
    if track.hold_timeout_ts is not None and now_t >= track.hold_timeout_ts:
        return "hold_timeout"
    return None


def _validate_config() -> None:
    if NMS_MODE not in {"auto", "on", "off"}:
        raise ValueError("NMS_MODE must be one of: auto, on, off")
    if INPUT_MODE not in {"scancode", "vk"}:
        raise ValueError("INPUT_MODE must be one of: scancode, vk")
    if TAP_DURATION_SEC < 0:
        raise ValueError("TAP_DURATION_SEC must be >= 0")
    if TAP_MIN_HOLD_SEC <= 0:
        raise ValueError("TAP_MIN_HOLD_SEC must be > 0")
    if FPS == 0:
        raise ValueError("FPS cannot be 0; use negative value for unlimited")
    if CAPTURE_FPS == 0:
        raise ValueError("CAPTURE_FPS cannot be 0; use negative value for unlimited")
    if DXGI_DEVICE_INDEX < 0 or MONITOR_INDEX < 0:
        raise ValueError("DXGI_DEVICE_INDEX and MONITOR_INDEX must be >= 0")
    if CAPTURE_QUEUE_MAX < 1 or INFER_QUEUE_MAX < 1:
        raise ValueError("CAPTURE_QUEUE_MAX and INFER_QUEUE_MAX must be >= 1")
    if SCHEDULER_IDLE_SLEEP_SEC <= 0:
        raise ValueError("SCHEDULER_IDLE_SLEEP_SEC must be > 0")
    if TRIGGER_Y_MIN >= TRIGGER_Y_MAX:
        raise ValueError("TRIGGER_Y_MIN must be less than TRIGGER_Y_MAX")
    if not (TRIGGER_Y_MIN <= JUDGE_LINE_Y <= TRIGGER_Y_MAX):
        raise ValueError("JUDGE_LINE_Y must be inside trigger band")
    if APPROACH_Y_MIN >= TRIGGER_Y_MIN:
        raise ValueError("APPROACH_Y_MIN must be above TRIGGER_Y_MIN")
    if TAP_SELECT_BELOW_JUDGE_PX < 0 or HOLD_SELECT_BELOW_JUDGE_PX < 0:
        raise ValueError("*_SELECT_BELOW_JUDGE_PX must be >= 0")
    if MIN_NOTE_SPEED_PX_PER_SEC <= 0 or MAX_NOTE_SPEED_PX_PER_SEC < MIN_NOTE_SPEED_PX_PER_SEC:
        raise ValueError("Invalid note speed range")
    if not (0.0 < SPEED_EMA_ALPHA <= 1.0):
        raise ValueError("SPEED_EMA_ALPHA must be in (0, 1]")
    if TRACK_CONFIRM_FRAMES < 1:
        raise ValueError("TRACK_CONFIRM_FRAMES must be >= 1")
    if TRACK_SHORT_MISS_SEC <= 0:
        raise ValueError("TRACK_SHORT_MISS_SEC must be > 0")
    if TRACK_MATCH_MAX_DIST_PX <= 0:
        raise ValueError("TRACK_MATCH_MAX_DIST_PX must be > 0")
    if ACTION_LEAD_SEC < 0:
        raise ValueError("ACTION_LEAD_SEC must be >= 0")
    if CHORD_MERGE_SEC < 0 or LANE_DEDUPE_WINDOW_SEC < 0:
        raise ValueError("CHORD_MERGE_SEC and LANE_DEDUPE_WINDOW_SEC must be >= 0")
    if LONG_TAIL_RELEASE_EARLY_PX < 0:
        raise ValueError("LONG_TAIL_RELEASE_EARLY_PX must be >= 0")
    if LONG_LOST_RELEASE_SEC <= 0 or LONG_HOLD_TIMEOUT_SEC <= 0:
        raise ValueError("LONG_LOST_RELEASE_SEC and LONG_HOLD_TIMEOUT_SEC must be > 0")
    if LN_MIN_DURATION_SEC <= 0 or LN_MAX_DURATION_SEC < LN_MIN_DURATION_SEC:
        raise ValueError("Invalid LN duration range")
    if LN_RELEASE_TIME_EARLY_SEC < 0:
        raise ValueError("LN_RELEASE_TIME_EARLY_SEC must be >= 0")
    if WINDOWS_TIMER_RESOLUTION_MS <= 0:
        raise ValueError("WINDOWS_TIMER_RESOLUTION_MS must be > 0")
    if PRECISE_WAIT_COARSE_SEC <= 0 or PRECISE_WAIT_SPIN_SEC < 0:
        raise ValueError("Invalid precise wait configuration")
    if PRECISE_WAIT_COARSE_SEC < PRECISE_WAIT_SPIN_SEC:
        raise ValueError("PRECISE_WAIT_COARSE_SEC must be >= PRECISE_WAIT_SPIN_SEC")
    if TIMING_LOG_EVERY < 0 or TIMING_LOG_KEEP_MAX < 1:
        raise ValueError("Invalid timing log config")
    for lane in LANES:
        if float(lane["x_min"]) >= float(lane["x_max"]):
            raise ValueError(f"Invalid lane range: {lane}")
        key_name = str(lane.get("key", "")).lower()
        if key_name not in KEY_TO_VK:
            raise ValueError(f"Lane key must be one of {list(KEY_TO_VK.keys())}, got: {lane}")



def main(max_processed_frames: Optional[int] = None) -> None:
    _validate_config()
    if max_processed_frames is not None and max_processed_frames < 1:
        raise ValueError("max_processed_frames must be >= 1 when provided")
    DetectorCls = _load_detector_cls()
    detector = DetectorCls(
        model_path=MODEL_PATH,
        conf_thres=CONF_THRES,
        iou_thres=IOU_THRES,
        intra_op_threads=THREADS,
        nms_mode=NMS_MODE,
    )

    capture_interval = 0.0 if CAPTURE_FPS < 0 else 1.0 / CAPTURE_FPS
    show_window = SHOW_WINDOW

    lane_map: Dict[str, Dict[str, object]] = {str(lane["name"]): lane for lane in LANES}
    lane_key_map: Dict[str, str] = {lane_name: str(lane["key"]).lower() for lane_name, lane in lane_map.items()}
    tracks_by_lane: Dict[str, List[LaneTrack]] = {lane_name: [] for lane_name in lane_map}
    track_index: Dict[int, LaneTrack] = {}
    next_track_id = 1

    active_tap_releases: Dict[str, float] = {}
    active_tap_track: Dict[str, int] = {}
    active_hold_track: Dict[str, int] = {}
    last_press_by_lane_track: DefaultDict[str, Dict[int, float]] = defaultdict(dict)

    timing_logs: List[TimingRecord] = []

    capture_queue: "queue.Queue[CapturePacket]" = queue.Queue(maxsize=CAPTURE_QUEUE_MAX)
    infer_queue: "queue.Queue[InferencePacket]" = queue.Queue(maxsize=INFER_QUEUE_MAX)
    worker_errors: "queue.Queue[Tuple[str, str]]" = queue.Queue()
    stop_event = threading.Event()

    latency_count = 0
    latency_sum = 0.0
    latency_max = 0.0

    def emit_trigger_log(
        frame_id: int,
        track: LaneTrack,
        action_desc: str,
        send_ok: bool,
        source_observation_ts: float,
        press_ts: float,
    ) -> None:
        nonlocal latency_count, latency_sum, latency_max

        latency_ms: Optional[float] = None
        if ENABLE_DECISION_LATENCY:
            latency_ms = (press_ts - source_observation_ts) * 1000.0
            latency_count += 1
            latency_sum += latency_ms
            latency_max = max(latency_max, latency_ms)

        if not PRINT_TRIGGER_LOG:
            return

        msg = (
            f"[trigger] frame={frame_id} lane={track.lane_name} key={track.key_name} "
            f"track={track.track_id} class={track.cls_id} type={track.action_type} action={action_desc} "
            f"conf={track.last_conf:.3f} screen=({track.center_x:.1f},{track.head_y:.1f}) "
            f"send_ok={send_ok} action_lead_ms={ACTION_LEAD_SEC * 1000.0:.1f}"
        )

        if track.eta_sec is not None:
            msg += f" eta_ms={track.eta_sec * 1000.0:.1f}"
        if track.scheduled_press_ts is not None:
            msg += f" schedule_slip_ms={(press_ts - track.scheduled_press_ts) * 1000.0:.1f}"
        if ENABLE_DECISION_LATENCY and PRINT_LATENCY_PER_ACTION and latency_ms is not None:
            msg += f" latency_ms={latency_ms:.2f}"

        print(msg)

        if ENABLE_KEYBOARD_ACTION and not send_ok:
            print(f"[warn] key event injection failed for key={track.key_name} mode={INPUT_MODE}")

        if ENABLE_DECISION_LATENCY and latency_count % LATENCY_SUMMARY_EVERY == 0:
            avg = latency_sum / max(1, latency_count)
            print(f"[latency-summary] count={latency_count} avg_ms={avg:.2f} max_ms={latency_max:.2f}")

    def release_hold_lane(lane_name: str, reason: str, now_t: float, frame_id: int) -> None:
        track_id = active_hold_track.pop(lane_name, None)
        if track_id is None:
            return

        key_name = lane_key_map[lane_name]
        send_ok = True
        if ENABLE_KEYBOARD_ACTION:
            send_ok = _key_up(key_name)

        track = track_index.get(track_id)
        if track is not None:
            track.hold_active = False
            track.release_sent_ts = now_t
            track.predicted_release_ts = None

        if PRINT_TRIGGER_LOG:
            print(
                f"[release] frame={frame_id} lane={lane_name} key={key_name} "
                f"track={track_id} reason={reason} send_ok={send_ok}"
            )

    def release_due_taps(now_t: float, frame_id: int) -> None:
        for lane_name, release_at in list(active_tap_releases.items()):
            if now_t < release_at:
                continue
            if lane_name in active_hold_track:
                active_tap_releases.pop(lane_name, None)
                active_tap_track.pop(lane_name, None)
                continue

            key_name = lane_key_map[lane_name]
            send_ok = True
            if ENABLE_KEYBOARD_ACTION:
                send_ok = _key_up(key_name)

            tap_track_id = active_tap_track.pop(lane_name, None)
            if tap_track_id is not None and tap_track_id in track_index:
                track_index[tap_track_id].release_sent_ts = now_t

            active_tap_releases.pop(lane_name, None)

            if PRINT_TRIGGER_LOG and PRINT_HOLD_REFRESH_LOG:
                print(
                    f"[tap-release] frame={frame_id} lane={lane_name} key={key_name} "
                    f"track={tap_track_id} send_ok={send_ok}"
                )

    def record_timing_sample(track: LaneTrack, press_ts: float) -> None:
        # This is intentionally observation-only. Without an external game
        # judgement signal, deriving latency from our own schedule is circular.
        record = TimingRecord(
            track_id=track.track_id,
            lane_name=track.lane_name,
            action_type=track.action_type,
            detected_ts=track.first_seen_ts,
            predicted_eta_ms=None if track.eta_sec is None else track.eta_sec * 1000.0,
            predicted_hit_ts=track.predicted_hit_ts,
            scheduled_press_ts=track.scheduled_press_ts,
            actual_press_ts=press_ts,
        )
        timing_logs.append(record)
        if len(timing_logs) > TIMING_LOG_KEEP_MAX:
            del timing_logs[: len(timing_logs) - TIMING_LOG_KEEP_MAX]

        if PRINT_TRIGGER_LOG and TIMING_LOG_EVERY > 0 and len(timing_logs) % TIMING_LOG_EVERY == 0:
            lead_samples = [
                (r.predicted_hit_ts - r.actual_press_ts) * 1000.0
                for r in timing_logs
                if r.predicted_hit_ts is not None
            ]
            avg_lead = sum(lead_samples) / max(1, len(lead_samples))
            print(
                f"[timing] count={len(timing_logs)} "
                f"action_lead_ms={ACTION_LEAD_SEC * 1000.0:.2f} "
                f"avg_predicted_lead_ms={avg_lead:.2f}"
            )

    def press_track(track: LaneTrack, frame_id: int, source_observation_ts: float) -> None:
        now_t = time.perf_counter()
        lane_name = track.lane_name
        key_name = track.key_name

        lane_history = last_press_by_lane_track[lane_name]
        for old_tid, old_ts in list(lane_history.items()):
            if now_t - old_ts > 0.6:
                lane_history.pop(old_tid, None)

        last_ts = lane_history.get(track.track_id, -1e9)
        if now_t - last_ts < LANE_DEDUPE_WINDOW_SEC:
            return
        lane_history[track.track_id] = now_t

        if track.action_type == 1:
            hold_owner = active_hold_track.get(lane_name)
            if hold_owner is not None and hold_owner != track.track_id:
                release_hold_lane(lane_name, reason="replace_hold", now_t=now_t, frame_id=frame_id)

            if lane_name in active_tap_releases:
                if ENABLE_KEYBOARD_ACTION:
                    _key_up(key_name)
                old_tap_tid = active_tap_track.pop(lane_name, None)
                if old_tap_tid is not None and old_tap_tid in track_index:
                    track_index[old_tap_tid].release_sent_ts = now_t
                active_tap_releases.pop(lane_name, None)

            send_ok = True
            if ENABLE_KEYBOARD_ACTION:
                send_ok = _key_down(key_name)

            track.press_sent_ts = now_t
            track.hold_active = True
            _refresh_hold_release_deadline(track)
            active_hold_track[lane_name] = track.track_id

            record_timing_sample(track, now_t)
            emit_trigger_log(frame_id, track, "press_hold_head", send_ok, source_observation_ts, now_t)
            return

        if lane_name in active_hold_track:
            return

        if lane_name in active_tap_releases:
            if ENABLE_KEYBOARD_ACTION:
                _key_up(key_name)
            old_tap_tid = active_tap_track.get(lane_name)
            if old_tap_tid is not None and old_tap_tid in track_index:
                track_index[old_tap_tid].release_sent_ts = now_t
            active_tap_releases.pop(lane_name, None)
            active_tap_track.pop(lane_name, None)

        send_ok = True
        if ENABLE_KEYBOARD_ACTION:
            send_ok = _key_down(key_name)

        tap_hold_sec = max(TAP_MIN_HOLD_SEC, TAP_DURATION_SEC)
        active_tap_releases[lane_name] = now_t + tap_hold_sec
        active_tap_track[lane_name] = track.track_id
        track.press_sent_ts = now_t

        record_timing_sample(track, now_t)
        emit_trigger_log(
            frame_id,
            track,
            f"press_tap(hold={tap_hold_sec * 1000.0:.0f}ms)",
            send_ok,
            source_observation_ts,
            now_t,
        )

    def release_due_holds(
        now_t: float,
        frame_id: int,
        *,
        allow_visual_release: bool,
    ) -> None:
        for lane_name, hold_tid in list(active_hold_track.items()):
            track = track_index.get(hold_tid)
            if track is None:
                release_hold_lane(lane_name, reason="track_missing", now_t=now_t, frame_id=frame_id)
                continue
            reason = _hold_release_reason(
                track,
                now_t,
                allow_visual_release=allow_visual_release,
            )
            if reason is not None:
                release_hold_lane(lane_name, reason=reason, now_t=now_t, frame_id=frame_id)

    def refresh_press_schedules(decision_now: float) -> None:
        for lane_tracks in tracks_by_lane.values():
            for track in lane_tracks:
                if track.press_sent_ts is not None or track.predicted_hit_ts is None:
                    continue
                if (
                    track.missed_since_ts is not None
                    and decision_now - track.missed_since_ts > TRACK_SHORT_MISS_SEC
                ):
                    track.scheduled_press_ts = None
                    continue

                need_frames = 1 if _is_one_shot_track(track) else TRACK_CONFIRM_FRAMES
                if track.seen_frames < need_frames:
                    continue
                track.scheduled_press_ts = _schedule_press_time(track, ACTION_LEAD_SEC)

    def dispatch_due_presses(decision_now: float, frame_id: int) -> None:
        ready_tracks: List[LaneTrack] = []
        for lane_tracks in tracks_by_lane.values():
            for track in lane_tracks:
                if not _is_press_due(track, decision_now):
                    continue
                if (
                    track.missed_since_ts is not None
                    and decision_now - track.missed_since_ts > TRACK_SHORT_MISS_SEC
                ):
                    continue
                ready_tracks.append(track)

        ready_tracks.sort(
            key=lambda t: (
                1e18 if t.scheduled_press_ts is None else t.scheduled_press_ts,
                t.lane_name,
                t.track_id,
            )
        )

        idx = 0
        while idx < len(ready_tracks):
            base = ready_tracks[idx]
            base_ts = decision_now if base.scheduled_press_ts is None else base.scheduled_press_ts
            group: List[LaneTrack] = []
            while idx < len(ready_tracks):
                cur = ready_tracks[idx]
                cur_ts = decision_now if cur.scheduled_press_ts is None else cur.scheduled_press_ts
                if cur_ts > base_ts + CHORD_MERGE_SEC:
                    break
                group.append(cur)
                idx += 1

            # One action per lane in one dispatch batch; prefer the earlier
            # schedule, then a hold when timestamps are identical.
            lane_choice: Dict[str, LaneTrack] = {}
            for track in group:
                prev = lane_choice.get(track.lane_name)
                if prev is None:
                    lane_choice[track.lane_name] = track
                    continue
                prev_ts = decision_now if prev.scheduled_press_ts is None else prev.scheduled_press_ts
                curr_ts = decision_now if track.scheduled_press_ts is None else track.scheduled_press_ts
                if curr_ts < prev_ts or (
                    abs(curr_ts - prev_ts) <= 1e-6
                    and track.action_type > prev.action_type
                ):
                    lane_choice[track.lane_name] = track

            for track in sorted(
                lane_choice.values(),
                key=lambda t: (
                    1e18 if t.scheduled_press_ts is None else t.scheduled_press_ts,
                    t.lane_name,
                ),
            ):
                dispatch_target = (
                    time.perf_counter()
                    if track.scheduled_press_ts is None
                    else float(track.scheduled_press_ts)
                )
                if dispatch_target > time.perf_counter():
                    _precise_wait_until(dispatch_target)
                dispatch_now = time.perf_counter()
                release_due_taps(dispatch_now, frame_id)
                release_due_holds(
                    dispatch_now,
                    frame_id,
                    allow_visual_release=False,
                )
                press_track(track, frame_id, track.last_seen_ts)

    def capture_worker(region: Dict[str, int]) -> None:
        frame_id_local = 0
        next_tick = time.perf_counter()
        try:
            with _create_dxgi_client(DXGI_DEVICE_INDEX, MONITOR_INDEX) as capture:
                while not stop_event.is_set():
                    loop_now = time.perf_counter()
                    if capture_interval > 0 and loop_now < next_tick:
                        _precise_wait_until(next_tick)
                        continue
                    if capture_interval > 0:
                        next_tick += capture_interval
                        if next_tick < loop_now:
                            next_tick = loop_now + capture_interval

                    capture_start = time.perf_counter()
                    frame = _capture_region(capture, region)
                    capture_done = time.perf_counter()
                    # dxcam does not expose a presentation timestamp through
                    # this adapter, so use the grab interval midpoint as the
                    # best monotonic estimate of when the pixels were sampled.
                    observation_ts = (capture_start + capture_done) * 0.5
                    packet = CapturePacket(
                        frame_id=frame_id_local,
                        capture_start_ts=capture_start,
                        observation_ts=observation_ts,
                        frame=frame,
                    )
                    frame_id_local += 1
                    _queue_put_latest(capture_queue, packet)
        except Exception:
            worker_errors.put(("capture", traceback.format_exc()))
            stop_event.set()

    def infer_worker() -> None:
        try:
            while not stop_event.is_set():
                try:
                    cap_packet = capture_queue.get(timeout=0.05)
                except queue.Empty:
                    continue

                infer_start = time.perf_counter()
                detections = detector.detect(cap_packet.frame)
                infer_packet = InferencePacket(
                    frame_id=cap_packet.frame_id,
                    capture_start_ts=cap_packet.capture_start_ts,
                    observation_ts=cap_packet.observation_ts,
                    infer_start_ts=infer_start,
                    frame=cap_packet.frame,
                    detections=detections,
                    infer_done_ts=time.perf_counter(),
                )
                _queue_put_latest(infer_queue, infer_packet)
        except Exception:
            worker_errors.put(("infer", traceback.format_exc()))
            stop_event.set()

    with _create_dxgi_client(DXGI_DEVICE_INDEX, MONITOR_INDEX) as capture:
        region = _build_region(
            output=capture.output,
            left=CAP_LEFT,
            top=CAP_TOP,
            width=CAP_WIDTH,
            height=CAP_HEIGHT,
        )

    region_left = float(region["left"])
    region_top = float(region["top"])
    is_admin = _is_process_admin()

    print("capture_backend=dxgi_desktop_duplication(dxcam)")
    dxgi_outputs = _dxgi_output_info_text()
    if dxgi_outputs:
        print(f"dxgi_outputs={_format_output_info_inline(dxgi_outputs)}")
    print(
        f"capture_region={region}, device_index={DXGI_DEVICE_INDEX}, output_index={MONITOR_INDEX}, "
        f"capture_fps={CAPTURE_FPS}, queue_ab={CAPTURE_QUEUE_MAX}, queue_bc={INFER_QUEUE_MAX}"
    )
    print(f"judge_line_y={JUDGE_LINE_Y}, trigger_band=[{TRIGGER_Y_MIN},{TRIGGER_Y_MAX}]")
    print(
        "track_schedule="
        f"confirm_frames={TRACK_CONFIRM_FRAMES} "
        f"one_shot_conf={ONE_SHOT_CONF_THRES:.2f} "
        f"one_shot_near_line_px={ONE_SHOT_NEAR_LINE_PX:.1f}"
    )
    print(
        "timing="
        f"action_lead_ms={ACTION_LEAD_SEC * 1000.0:.1f} "
        f"chord_ms={CHORD_MERGE_SEC * 1000.0:.1f} "
        f"lane_dedupe_ms={LANE_DEDUPE_WINDOW_SEC * 1000.0:.1f}"
    )
    print(f"keyboard_action_enabled={ENABLE_KEYBOARD_ACTION}")
    print(
        f"input_mode={INPUT_MODE}, tap_duration_sec={TAP_DURATION_SEC:.3f}, "
        f"key_io_log={PRINT_KEY_IO_LOG}, sizeof_INPUT={ctypes.sizeof(INPUT)}"
    )
    if is_admin is not None:
        print(f"process_is_admin={is_admin}")
        if not is_admin:
            print("[warn] process is not admin. If osu is running as admin, injected keys will be blocked by Windows UIPI.")
    timer_high_precision_enabled = _enter_high_precision_timer()
    print(
        f"high_precision_timer={'on' if timer_high_precision_enabled else 'off'} "
        f"(request={WINDOWS_TIMER_RESOLUTION_MS}ms)"
    )
    print("[hint] Ensure osu key bindings match d/f/j/k and the game window is focused.")
    print("Press 'q' or ESC to quit.")

    capture_thread = threading.Thread(
        target=capture_worker,
        args=(region,),
        name="capture_worker",
        daemon=True,
    )
    infer_thread = threading.Thread(
        target=infer_worker,
        name="infer_worker",
        daemon=True,
    )
    capture_thread.start()
    infer_thread.start()

    frame_id = 0
    processed_frames = 0

    try:
        while not stop_event.is_set():
            try:
                worker_name, worker_trace = worker_errors.get_nowait()
                print(f"[error] worker={worker_name}\n{worker_trace}")
                break
            except queue.Empty:
                pass

            try:
                # If a fresh observation is already available, consume it before
                # acting on an older long-note release estimate.
                infer_packet = infer_queue.get_nowait()
            except queue.Empty:
                loop_now = time.perf_counter()
                release_due_taps(loop_now, frame_id)
                release_due_holds(
                    loop_now,
                    frame_id,
                    allow_visual_release=False,
                )
                refresh_press_schedules(loop_now)
                dispatch_due_presses(loop_now, frame_id)
                try:
                    infer_packet = infer_queue.get(timeout=SCHEDULER_IDLE_SLEEP_SEC)
                except queue.Empty:
                    continue

            frame_id = infer_packet.frame_id
            observation_ts = infer_packet.observation_ts
            frame = infer_packet.frame
            detections = infer_packet.detections
            lane_observations = _build_lane_observations(
                detections=detections,
                region_left=region_left,
                region_top=region_top,
            )
            decision_now = time.perf_counter()

            # Update lane tracks by nearest-match association.
            for lane_name in lane_map:
                lane_tracks = tracks_by_lane[lane_name]
                obs_list = lane_observations.get(lane_name, [])
                matched, unmatched_tracks, unmatched_obs = _associate_lane_tracks(
                    tracks=lane_tracks,
                    observations=obs_list,
                    now_t=observation_ts,
                )

                for track, obs in matched:
                    _update_track_from_observation(track, obs, observation_ts)

                for track in unmatched_tracks:
                    if track.missed_since_ts is None:
                        track.missed_since_ts = observation_ts

                for obs in unmatched_obs:
                    track = LaneTrack(
                        track_id=next_track_id,
                        lane_name=lane_name,
                        lane=obs.lane,
                        key_name=obs.key_name,
                        cls_id=obs.cls_id,
                        action_type=obs.action_type,
                        first_seen_ts=observation_ts,
                        last_seen_ts=observation_ts,
                    )
                    next_track_id += 1
                    _update_track_from_observation(track, obs, observation_ts)
                    lane_tracks.append(track)
                    track_index[track.track_id] = track

            # Refresh deadlines from the new observation, then execute them
            # against the scheduler wall clock rather than the packet timestamp.
            decision_now = time.perf_counter()
            release_due_taps(decision_now, frame_id)
            release_due_holds(
                decision_now,
                frame_id,
                allow_visual_release=True,
            )
            refresh_press_schedules(decision_now)
            dispatch_due_presses(decision_now, frame_id)

            # Prune stale tracks.
            decision_now = time.perf_counter()
            for lane_name, lane_tracks in list(tracks_by_lane.items()):
                kept: List[LaneTrack] = []
                for track in lane_tracks:
                    stale_sec = decision_now - track.last_seen_ts
                    remove_track = False

                    if track.hold_active:
                        kept.append(track)
                        continue

                    if track.action_type == 1:
                        if track.release_sent_ts is not None and decision_now - track.release_sent_ts > 0.08:
                            remove_track = True
                        elif track.press_sent_ts is None:
                            if stale_sec > TRACK_SHORT_MISS_SEC and (
                                track.predicted_hit_ts is None or decision_now - track.predicted_hit_ts > 0.12
                            ):
                                remove_track = True
                        elif lane_name not in active_hold_track and stale_sec > LONG_LOST_RELEASE_SEC:
                            remove_track = True
                    else:
                        if track.press_sent_ts is not None:
                            if track.release_sent_ts is not None and decision_now - track.release_sent_ts > 0.08:
                                remove_track = True
                            elif decision_now - track.press_sent_ts > 0.30:
                                remove_track = True
                        elif stale_sec > TRACK_SHORT_MISS_SEC and (
                            track.predicted_hit_ts is None or decision_now - track.predicted_hit_ts > 0.10
                        ):
                            remove_track = True

                    if remove_track:
                        track_index.pop(track.track_id, None)
                    else:
                        kept.append(track)
                tracks_by_lane[lane_name] = kept

            centers_screen: List[Tuple[float, float]] = []
            for obs_list in lane_observations.values():
                centers_screen.extend((obs.cx, obs.cy) for obs in obs_list)

            if centers_screen or PRINT_EMPTY:
                if not PRINT_TRIGGER_LOG:
                    print(f"frame={frame_id} centers_screen_xy={centers_screen}")

            infer_ms = (infer_packet.infer_done_ts - infer_packet.infer_start_ts) * 1000.0
            frame_age_ms = (time.perf_counter() - observation_ts) * 1000.0

            if HEARTBEAT_EVERY > 0 and frame_id % HEARTBEAT_EVERY == 0:
                top_det_msg = "top=none"
                if detections:
                    top_det = max(detections, key=lambda d: float(d["confidence"]))
                    top_det_msg = (
                        f"top=c{int(top_det['class_id'])}@({float(top_det['center_x']):.1f},{float(top_det['center_y']):.1f}) "
                        f"conf={float(top_det['confidence']):.3f}"
                    )
                total_tracks = sum(len(v) for v in tracks_by_lane.values())
                print(
                    f"[heartbeat] frame={frame_id} det={len(detections)} tracks={total_tracks} "
                    f"active_holds={len(active_hold_track)} taps_wait_release={len(active_tap_releases)} "
                    f"queue_ab={capture_queue.qsize()} queue_bc={infer_queue.qsize()} "
                    f"infer_ms={infer_ms:.2f} frame_age_ms={frame_age_ms:.2f} {top_det_msg}"
                )

            if show_window:
                vis = _draw_detections(frame, detections)
                cv2.putText(
                    vis,
                    f"infer={infer_ms:.2f}ms capture_fps={CAPTURE_FPS:.1f}",
                    (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                try:
                    cv2.imshow("action_infer", vis)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        stop_event.set()
                        break
                except cv2.error:
                    print("OpenCV GUI backend unavailable, auto-disable SHOW_WINDOW.")
                    show_window = False

            processed_frames += 1
            if max_processed_frames is not None and processed_frames >= max_processed_frames:
                stop_event.set()
                break
            frame_id += 1

    finally:
        stop_event.set()
        capture_thread.join(timeout=1.0)
        infer_thread.join(timeout=1.0)

        for lane_name in list(active_hold_track.keys()):
            release_hold_lane(lane_name, reason="cleanup", now_t=time.perf_counter(), frame_id=frame_id)
        active_hold_track.clear()

        for lane_name in list(active_tap_releases.keys()):
            key_name = lane_key_map[lane_name]
            if ENABLE_KEYBOARD_ACTION:
                _key_up(key_name)
            tap_tid = active_tap_track.get(lane_name)
            if tap_tid is not None and tap_tid in track_index:
                track_index[tap_tid].release_sent_ts = time.perf_counter()
            if PRINT_TRIGGER_LOG and PRINT_HOLD_REFRESH_LOG:
                print(f"[cleanup-tap-release] lane={lane_name} key={key_name} track={tap_tid}")
        active_tap_releases.clear()
        active_tap_track.clear()
        _leave_high_precision_timer(timer_high_precision_enabled)

    if show_window:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
