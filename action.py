
# -*- coding: gbk -*-

import ctypes
import os
import sys
import time
from ctypes import wintypes
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np



# ====================== User Config ======================
# 这一段是整个脚本的运行参数，建议先只改这里，不要直接改下面的核心逻辑。
# 作用范围包括模型推理、截图区域、触发判定、按键注入和日志输出。
# ONNX inference
MODEL_PATH = "yolo/best.onnx"
CONF_THRES = 0.05   # 模型置信度阈值，过高可能漏检，过低可能误触发。
NMS_MODE = "off"  # auto | on | off
THREADS = 8#推理线程数，建议根据 CPU 核心数调整，过高可能反而降低性能。
IOU_THRES = 0.5    # NMS 的 IoU 阈值，仅在 NMS_MODE=auto/on 时生效。
# Screen capture
# mss monitor index: 1=primary, 0=all-monitor virtual desktop
# 这里决定从哪个显示器抓图，以及是否限定抓图区域。
MONITOR_INDEX = 1   #
CAP_LEFT = None
CAP_TOP = None
CAP_WIDTH = None
CAP_HEIGHT = None

# Judge by position
# Use trigger line on local Y (relative to capture region).
# 短按按中心点判定；长条起按按框下边缘判定，持有后按框与触发区重叠判定。
TRIGGER_Y_MIN = 690
TRIGGER_Y_MAX = 930

# Lane ranges on local X (relative to capture region).
# 这部分把画面横向分成 4 条 lane，每条 lane 对应一个按键。
# 1,2,3,4 道分别映射按键: d,f,j,k
LANES = [
    {"name": "lane_1", "x_min": 706, "x_max": 833, "key": "d"},
    {"name": "lane_2", "x_min": 833, "x_max": 957, "key": "f"},
    {"name": "lane_3", "x_min": 957, "x_max": 1088, "key": "j"},
    {"name": "lane_4", "x_min": 1088, "x_max": 1217, "key": "k"},
]

# 判定类型映射: class_id -> action_type
# action_type: 0=click(按键点按), 1=long press(按键长按)
# 模型输出的类别会先映射成动作类型，再触发按键。
CLASS_TO_ACTION_TYPE = {
    0: 0,
    1: 1,
}

# Keyboard action behavior
# 这一组参数决定“触发后如何按键”，包括短按、长按、冷却和发送方式。
ENABLE_KEYBOARD_ACTION = True  # 建议先设为 False 验证，确认后再改 True。
LONG_PRESS_DURATION_SEC = 0.03   # 长按保活窗口（秒），仅用于丢帧容错；确认离开判定区会立刻抬起。
TRIGGER_COOLDOWN_SEC = 0.01 # 同一 lane 触发冷却时间（秒）。
INPUT_MODE = "scancode"  # scancode | vk，游戏场景建议 scancode。
TAP_DURATION_SEC = 0.01  # 点按时按下持续时间（秒），防止按下/抬起过快丢失。
PRINT_KEY_IO_LOG = False  # 打开后打印每次按键发送结果与当前按键状态。
PRINT_HOLD_REFRESH_LOG = True  # 打开后打印长按续期日志，频繁日志默认关闭。

# Loop behavior
# 这里控制主循环的刷新节奏、窗口显示和日志详细程度。
FPS = 60.0           # <0 表示不限帧率；过高可能导致检测不稳定。
SHOW_WINDOW = False # 是否显示可视化窗口，调试时建议开启。
PRINT_EMPTY = True # 是否打印无触发帧信息，调试时建议开启。
PRINT_TRIGGER_LOG = True# 是否打印触发日志，调试阶段建议开启。
HEARTBEAT_EVERY = -1   # <=0 不打印心跳；可设为每 N 帧输出运行状态。

# Latency metrics: from capture-start to action trigger
# 用于统计从“抓取这一帧”到“触发动作”之间的决策延迟。
ENABLE_DECISION_LATENCY = True# 是否启用决策延迟统计。
PRINT_LATENCY_PER_ACTION = True# 是否在每次触发日志里打印延迟。
LATENCY_SUMMARY_EVERY = 20# 每触发 N 次打印一次延迟统计摘要。
# =========================================================


# ---------------------- SendInput ------------------------
# 这一段是 Windows 原生输入注入定义。
# 它绕过文本输入层，直接发送按键事件，更适合游戏场景。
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

MAPVK_VK_TO_VSC = 0
# ---------------------------------------------------------

def _load_detector_cls():
    # 延迟导入推理类，避免启动时因依赖缺失直接退出。
    # 仅在实际推理时导入，报错会更聚焦。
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


def _norm_path(p: str) -> str:
    # 统一路径格式，避免大小写/相对绝对路径影响冲突判断。
    return os.path.normcase(os.path.abspath(p))


def _import_real_mss():
    """Import third-party mss package even when local file mss.py exists."""
    # 项目目录里有本地 mss.py，这里显式规避同名导入冲突。
    # 否则 import mss 可能导入本地文件而不是第三方库。
    script_path = Path(__file__).resolve()
    script_norm = _norm_path(str(script_path))
    script_dir_norm = _norm_path(str(script_path.parent))

    removed_paths: List[str] = []
    kept_paths: List[str] = []
    for p in sys.path:
        target = p if p else os.getcwd()
        if _norm_path(target) == script_dir_norm:
            removed_paths.append(p)
        else:
            kept_paths.append(p)

    prev = sys.modules.get("mss")
    if prev is not None:
        prev_file = getattr(prev, "__file__", None)
        if prev_file and _norm_path(prev_file) == script_norm:
            sys.modules.pop("mss", None)

    sys.path[:] = kept_paths
    try:
        import mss as mss_pkg  # type: ignore
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "mss is not installed in current environment. "
            "Run: python -m pip install mss"
        ) from exc
    finally:
        for p in reversed(removed_paths):
            sys.path.insert(0, p)

    mss_file = getattr(mss_pkg, "__file__", None)
    if mss_file and _norm_path(mss_file) == script_norm:
        raise RuntimeError("Failed to import third-party mss package due to local name conflict")

    return mss_pkg


MSS = _import_real_mss()

def _create_mss_client():
    # 兼容不同版本 mss：有的提供 mss()，有的提供 MSS()。
    if hasattr(MSS, "mss") and callable(getattr(MSS, "mss")):
        return MSS.mss()
    if hasattr(MSS, "MSS") and callable(getattr(MSS, "MSS")):
        return MSS.MSS()
    raise RuntimeError("Unsupported mss API: expected mss() or MSS class")


def _build_region(
    monitors: List[Dict[str, int]],
    monitor_index: int,
    left: Optional[int],
    top: Optional[int],
    width: Optional[int],
    height: Optional[int],
) -> Dict[str, int]:
    # 将配置区域和显示器边界裁剪，保证抓图区域合法。
    if monitor_index < 0 or monitor_index >= len(monitors):
        raise ValueError(f"MONITOR_INDEX must be in [0, {len(monitors) - 1}]")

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
    return {"left": l, "top": t, "width": w, "height": h}


def _capture_region(sct, region: Dict[str, int]) -> np.ndarray:
    # mss 返回 BGRA，这里去掉 alpha 通道并保留 BGR。
    shot = sct.grab(region)
    return np.asarray(shot, dtype=np.uint8)[:, :, :3]  # BGRA -> BGR


def _lane_for_x(x_local: float) -> Optional[Dict[str, object]]:
    # 根据目标横向位置判断所属 lane。
    for lane in LANES:
        if float(lane["x_min"]) <= x_local < float(lane["x_max"]):
            return lane
    return None


def _is_y_in_trigger_band(y_local: float) -> bool:
    return y_local <= TRIGGER_Y_MAX


def _long_note_trigger_y(y1_local: float, y2_local: float, hold_active: bool) -> Tuple[bool, float]:
    # 长条起按：用框下边缘进入判定区，避免长条过长时中心点偏离导致漏触发。
    # 长条持有：只要框仍与判定区有重叠就续期，直到尾部离开判定区。
    y_top = min(y1_local, y2_local)
    y_bottom = max(y1_local, y2_local)
    if hold_active:#如果已经在长按状态了，那么就用框上边缘离开判定区来触发，避免长条过长时中心点偏离导致漏触发
        return (y_top <= TRIGGER_Y_MIN), y_bottom
    #如果还没有长按，那么就用框下边缘进入判定区来触发，避免长条过长时中心点偏离导致漏触发
    return _is_y_in_trigger_band(y_bottom), y_bottom


def _is_vk_pressed(vk_code: int) -> bool:
    return bool(GetAsyncKeyState(int(vk_code)) & 0x8000)


def _send_key_event(key_name: str, key_up: bool) -> bool:
    # 统一封装按键按下/抬起，按 INPUT_MODE 选择发送方式。
    vk = KEY_TO_VK.get(key_name.lower())#根据按键名获取对应的虚拟键码，如果按键名不在 KEY_TO_VK 中，则返回 None。
    if vk is None:
        return False
    flags = KEYEVENTF_KEYUP if key_up else 0
    #根据 key_up 参数决定是按下还是抬起事件，KEYEVENTF_KEYUP 表示抬起事件，如果 key_up 为 True，则 flags 设置为 KEYEVENTF_KEYUP，否则为 0。
    w_vk = int(vk)#w_vk 是虚拟键码，默认为 vk 的值。
    w_scan = 0#w_scan 是扫描码，默认为 0。扫描码是物理按键的编码，有些游戏可能需要使用扫描码来正确识别按键。

    if INPUT_MODE == "scancode":
        scan = int(MapVirtualKeyW(int(vk), MAPVK_VK_TO_VSC))
        #如果 INPUT_MODE 是 "scancode"，则需要将虚拟键码转换为扫描码。MapVirtualKeyW 函数用于这个转换，参数 MAPVK_VK_TO_VSC 表示从虚拟键码转换到扫描码。
        if scan == 0:
            # 如果转换失败，scan 会是 0，这时无法发送按键事件。打印日志并返回 False。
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
    # 点按 = 按下 + 极短保持 + 抬起。
    ok1 = _key_down(key_name)
    if TAP_DURATION_SEC > 0:
        time.sleep(TAP_DURATION_SEC)
    ok2 = _key_up(key_name)
    return ok1 and ok2

def _is_process_admin() -> Optional[bool]:
    # 检查当前进程是否为管理员。
    # 若游戏为管理员运行而脚本不是，Windows 可能拦截注入。
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return None

def _draw_detections(frame: np.ndarray, detections: List[Dict[str, float]]) -> np.ndarray:
    # 调试可视化：绘制检测中心点与置信度。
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


def _validate_config() -> None:
    # 启动前检查配置是否合法。
    if NMS_MODE not in {"auto", "on", "off"}:
        raise ValueError("NMS_MODE must be one of: auto, on, off")
    if INPUT_MODE not in {"scancode", "vk"}:
        raise ValueError("INPUT_MODE must be one of: scancode, vk")
    if LONG_PRESS_DURATION_SEC <= 0:
        raise ValueError("LONG_PRESS_DURATION_SEC must be > 0")
    if TAP_DURATION_SEC < 0:
        raise ValueError("TAP_DURATION_SEC must be >= 0")
    if FPS == 0:
        raise ValueError("FPS cannot be 0; use negative value for unlimited")
    if TRIGGER_Y_MIN >= TRIGGER_Y_MAX:
        raise ValueError("TRIGGER_Y_MIN must be less than TRIGGER_Y_MAX")
    for lane in LANES:
        if float(lane["x_min"]) >= float(lane["x_max"]):
            raise ValueError(f"Invalid lane range: {lane}")
        key_name = str(lane.get("key", "")).lower()
        if key_name not in KEY_TO_VK:
            raise ValueError(f"Lane key must be one of {list(KEY_TO_VK.keys())}, got: {lane}")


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

    # lane_name -> last trigger timestamp
    last_trigger_ts: Dict[str, float] = {}#记录每条 lane 上次触发的时间戳，用于实现触发冷却，避免同一 lane 的目标在短时间内重复触发。
    # lane_name -> (release_at, key_name)
    active_holds: Dict[str, Tuple[float, str]] = {}
    #记录当前正在长按的 lane，以及对应的释放时间和按键名。当检测到长条目标进入触发区时，会在 active_holds 里记录这个 lane 的释放时间（当前时间 + 长按持续时间）。
    # 在主循环中会定期检查 active_holds，释放那些已经过了释放时间的按键。同时，如果同一 lane 持续检测到目标进入触发区，
    # 会刷新这个 lane 在 active_holds 里的释放时间，确保按键持续被按住，直到目标离开触发区。

    latency_count = 0
    latency_sum = 0.0
    latency_max = 0.0

    def release_expired_holds(now_t: float) -> None:
        # 长按不会立即抬起，而是记录 release_at，到时再释放。
        # 若同 lane 检测持续存在，会在主循环中不断续期。
        done = [lane for lane, (release_at, _) in active_holds.items() if now_t >= release_at]
        for lane in done:
            _, key_name = active_holds[lane]
            if ENABLE_KEYBOARD_ACTION:
                _key_up(key_name)
            del active_holds[lane]
            if PRINT_TRIGGER_LOG:
                print(f"[release] lane={lane} key={key_name}")

    with _create_mss_client() as sct:
        region = _build_region(
            monitors=sct.monitors,
            monitor_index=MONITOR_INDEX,
            left=CAP_LEFT,
            top=CAP_TOP,
            width=CAP_WIDTH,
            height=CAP_HEIGHT,
        )

        is_admin = _is_process_admin()

        print("capture_backend=mss")
        print(f"capture_region={region}, fps={FPS}, monitor_index={MONITOR_INDEX}")
        print(f"keyboard_action_enabled={ENABLE_KEYBOARD_ACTION}")
        print(f"input_mode={INPUT_MODE}, tap_duration_sec={TAP_DURATION_SEC:.3f}, key_io_log={PRINT_KEY_IO_LOG}, sizeof_INPUT={ctypes.sizeof(INPUT)}")
        if is_admin is not None:
            print(f"process_is_admin={is_admin}")
            if not is_admin:
                print("[warn] process is not admin. If osu is running as admin, injected keys will be blocked by Windows UIPI.")
        print("[hint] Ensure osu key bindings match d/f/j/k and the game window is focused.")
        print("Press 'q' or ESC to quit.")

        next_tick = time.perf_counter()
        frame_id = 0

        try:
            while True:
                # 抓取当前屏幕帧并执行 ONNX 推理。
                capture_start = time.perf_counter()
                frame = _capture_region(sct, region)
                detections = detector.detect(frame)

                # 同一帧每条 lane 只保留最接近触发区的目标。
                # 这样可以减少同位置多个框导致的重复触发。
                lane_best: Dict[str, Dict[str, object]] = {}
                held_long_in_trigger: Set[str] = set()
                held_long_out_trigger: Set[str] = set()
                #用于记录每条 lane 最佳的那个目标信息，包括位置、置信度、类别和动作类型等。

                for det in detections:  
                    #把检测到的所有目标挨个处理，判断是否进入触发区，以及对应的 lane 和动作类型。
                    lx = float(det["center_x"])
                    ly_center = float(det["center_y"])
                    conf = float(det["confidence"])
                    cls_id = int(det["class_id"])

                    lane = _lane_for_x(lx)#判断一个目标属于那个lane
                    if lane is None:
                        continue
                    lane_name = str(lane["name"])

                    action_type = CLASS_TO_ACTION_TYPE.get(cls_id)
                    if action_type not in (0, 1):
                        continue

                    in_trigger = False#用来判断这个目标是否进入了触发区，默认先设为 False
                    judge_y = ly_center
                    if action_type == 1:
                        #如果目标为长条，则优先使用框下边缘进行判定，避免长条过长时中心点偏离导致漏触发
                        # 同时长条持有期间只要框与判定区有重叠就续期，直到尾部离开判定区。
                        y1_local = float(det.get("y1", ly_center))
                        y2_local = float(det.get("y2", ly_center))
                        hold_active = lane_name in active_holds
                        in_trigger, judge_y = _long_note_trigger_y(y1_local, y2_local, hold_active)
                        if hold_active:
                            if in_trigger:
                                held_long_in_trigger.add(lane_name)#如果已经在长按状态了，那么就用框上边缘离开判定区来触发，避免长条过长时中心点偏离导致漏触发
                            else:
                                held_long_out_trigger.add(lane_name)
                    else:
                        in_trigger = _is_y_in_trigger_band(ly_center)

                    if not in_trigger:#如果目标没有进入触发区，就不考虑这个目标了，
                        continue

                    prev = lane_best.get(lane_name)
                    #对于同一 lane 的多个目标，只保留那个“更接近触发区”的，避免重复触发。
                    # 这里用 judge_y 来比较哪个目标更接近触发区。
                    if prev is None or judge_y > float(prev["ly"]):
                        #如果当前目标更接近触发区（judge_y 更大），
                        # 就更新 lane_best 里这个 lane 的信息，记录这个目标的相关数据。
                        lane_best[lane_name] = {
                            "lane": lane,
                            "lx": lx,
                            "ly": judge_y,  # 记录用于比较的 Y 坐标
                            "confidence": conf,
                            "class_id": cls_id,
                            "action_type": int(action_type),
                        }

                hold_now_t = time.perf_counter()
                for lane_name, (prev_release_at, key_name) in list(active_holds.items()):
                    if lane_name in held_long_out_trigger:
                        if ENABLE_KEYBOARD_ACTION:
                            _key_up(key_name)
                        del active_holds[lane_name]
                        if PRINT_TRIGGER_LOG:
                            print(
                                f"[release-immediate] frame={frame_id} lane={lane_name} key={key_name} "
                                "reason=left_trigger_range"
                            )
                        continue

                    if lane_name in held_long_in_trigger:
                        #如果同一 lane 持续检测到目标进入触发区，那么就刷新这个 lane 在 active_holds 里的释放时间，确保按键持续被按住，直到目标离开触发区。
                        new_release_at = max(prev_release_at, hold_now_t + LONG_PRESS_DURATION_SEC)
                        active_holds[lane_name] = (new_release_at, key_name)
                        if PRINT_TRIGGER_LOG and PRINT_HOLD_REFRESH_LOG:
                            print(
                                f"[hold-refresh] frame={frame_id} lane={lane_name} key={key_name} "
                                f"new_release_in={new_release_at - hold_now_t:.3f}s"
                            )
                        

                    

                centers_local: List[Tuple[float, float]] = []

                for lane_name, info in lane_best.items():
                    # 将模型输出转换为实际动作。
                    lane = info["lane"]
                    lx = float(info["lx"])
                    ly = float(info["ly"])
                    conf = float(info["confidence"])
                    cls_id = int(info["class_id"])
                    key_name = str(lane["key"]).lower()

                    action_type = int(info["action_type"])

                    centers_local.append((lx, ly))

                    now_t = time.perf_counter()

                    if lane_name in active_holds:
                        # 已处于长按持有，续期/立即释放已在检测阶段处理。
                        continue

                    last_t = last_trigger_ts.get(lane_name, 0.0)#检查同一 lane 的上次触发时间，确保满足冷却时间要求，避免同一 lane 的目标在短时间内重复触发。
                    if now_t - last_t < TRIGGER_COOLDOWN_SEC:
                        # 冷却期内跳过，避免同一目标连续触发。
                        continue

                    # Action trigger: 0=tap key, 1=long press key
                    send_ok = True
                    if action_type == 0:#如果动作类型是 0（点按），直接发送一个按键事件（按下 + 极短保持 + 抬起）。
                        if ENABLE_KEYBOARD_ACTION:
                            send_ok = _key_tap(key_name)
                        action_desc = "key_tap"
                    else:#如果动作类型是 1（长按），则发送一个按键按下事件，并在 active_holds 里记录这个 lane 的释放时间（当前时间 + 长按持续时间）。
                        #长按期间不重复触发新动作，避免抖动和重复按键。仅在持续检测到该目标时刷新释放时间，确保按键持续被按住，直到目标离开触发区。
                        if ENABLE_KEYBOARD_ACTION:
                            send_ok = _key_down(key_name)
                        active_holds[lane_name] = (now_t + LONG_PRESS_DURATION_SEC, key_name)
                        #在 active_holds 里记录这个 lane 的释放时间（当前时间 + 长按持续时间），以便后续检查和释放。
                        action_desc = f"key_hold({LONG_PRESS_DURATION_SEC:.2f}s)"

                    last_trigger_ts[lane_name] = now_t#记录这个 lane 的最新触发时间戳，用于实现触发冷却，避免同一 lane 的目标在短时间内重复触发。

                    latency_ms = None
                    if ENABLE_DECISION_LATENCY:
                        # 决策延迟从抓图开始，到动作触发时结束。
                        latency_ms = (now_t - capture_start) * 1000.0
                        latency_count += 1
                        latency_sum += latency_ms
                        latency_max = max(latency_max, latency_ms)

                    if PRINT_TRIGGER_LOG:
                        msg = (
                            f"[trigger] frame={frame_id} lane={lane_name} key={key_name} "
                            f"class={cls_id} type={action_type} action={action_desc} "
                            f"conf={conf:.3f} local=({lx:.1f},{ly:.1f}) send_ok={send_ok}"
                        )
                        if ENABLE_DECISION_LATENCY and PRINT_LATENCY_PER_ACTION and latency_ms is not None:
                            msg += f" latency_ms={latency_ms:.2f}"
                        print(msg)
                        if ENABLE_KEYBOARD_ACTION and not send_ok:
                            print(f"[warn] key event injection failed for key={key_name} mode={INPUT_MODE}")

                        if ENABLE_DECISION_LATENCY and latency_count % LATENCY_SUMMARY_EVERY == 0:
                            avg = latency_sum / max(1, latency_count)
                            print(
                                f"[latency-summary] count={latency_count} avg_ms={avg:.2f} max_ms={latency_max:.2f}"
                            )

                release_expired_holds(time.perf_counter())

                if centers_local or PRINT_EMPTY:
                    if not PRINT_TRIGGER_LOG:
                        print(f"frame={frame_id} centers_local_xy={centers_local}")

                infer_ms = (time.perf_counter() - capture_start) * 1000.0

                if HEARTBEAT_EVERY > 0 and frame_id % HEARTBEAT_EVERY == 0:
                    # 心跳日志用于观察循环状态、检测数量与耗时。
                    top_det_msg = "top=none"
                    if detections:
                        top_det = max(detections, key=lambda d: float(d["confidence"]))
                        top_det_msg = (
                            f"top=c{int(top_det['class_id'])}@({float(top_det['center_x']):.1f},{float(top_det['center_y']):.1f}) "
                            f"conf={float(top_det['confidence']):.3f}"
                        )
                    print(
                        f"[heartbeat] frame={frame_id} det={len(detections)} lane_candidates={len(lane_best)} "
                        f"candidates_after_cls={len(centers_local)} active_holds={len(active_holds)} infer_ms={infer_ms:.2f} {top_det_msg}"
                    )

                if show_window:
                    # 调试窗口仅在需要时开启，减少性能影响。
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
                        cv2.imshow("action_infer", vis)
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

        finally:
            # 退出前统一释放所有长按键，避免卡键。
            # Ensure all held keys are released on exit.
            for lane_name, (_, key_name) in list(active_holds.items()):
                if ENABLE_KEYBOARD_ACTION:
                    _key_up(key_name)
                if PRINT_TRIGGER_LOG:
                    print(f"[cleanup-release] lane={lane_name} key={key_name}")
            active_holds.clear()

    if show_window:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


