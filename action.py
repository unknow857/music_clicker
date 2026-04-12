
# -*- coding: utf-8 -*-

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
# ��һ���������ű������в�����������ֻ�������Ҫֱ�Ӹ�����ĺ����߼���
# ���÷�Χ����ģ����������ͼ���򡢴����ж�������ע�����־�����
# ONNX inference
MODEL_PATH = "yolo/best.onnx"
CONF_THRES = 0.05   # ģ�����Ŷ���ֵ�����߿���©�죬���Ϳ����󴥷���
NMS_MODE = "off"  # auto | on | off
THREADS = 8#�����߳������������ CPU ���������������߿��ܷ����������ܡ�
IOU_THRES = 0.5    # NMS �� IoU ��ֵ������ NMS_MODE=auto/on ʱ��Ч��
# Screen capture
# mss monitor index: 1=primary, 0=all-monitor virtual desktop
# ����������ĸ���ʾ��ץͼ���Լ��Ƿ��޶�ץͼ����
MONITOR_INDEX = 1   #
CAP_LEFT = None  # 默认按 LANES 自动计算横向抓屏起点
CAP_TOP = None
CAP_WIDTH = None  # 默认按 LANES 自动计算横向抓屏宽度
CAP_HEIGHT = None

# Judge by position
# Use trigger line on local Y (relative to capture region).
# �̰������ĵ��ж��������𰴰����±�Ե�ж������к󰴿��봥�����ص��ж���
TRIGGER_Y_MIN = 760
TRIGGER_Y_MAX = 950

# Lane ranges on local X (relative to capture region).
# �ⲿ�ְѻ������ֳ� 4 �� lane��ÿ�� lane ��Ӧһ��������
# 1,2,3,4 ���ֱ�ӳ�䰴��: d,f,j,k
LANES = [
    {"name": "lane_1", "x_min": 706, "x_max": 833, "key": "d"},
    {"name": "lane_2", "x_min": 833, "x_max": 957, "key": "f"},
    {"name": "lane_3", "x_min": 957, "x_max": 1088, "key": "j"},
    {"name": "lane_4", "x_min": 1088, "x_max": 1217, "key": "k"},
]

LANES_LEFT = int(min(float(lane["x_min"]) for lane in LANES))
LANES_RIGHT = int(max(float(lane["x_max"]) for lane in LANES))

if CAP_LEFT is None:
    CAP_LEFT = LANES_LEFT
if CAP_WIDTH is None:
    CAP_WIDTH = max(1, LANES_RIGHT - int(CAP_LEFT))

# �ж�����ӳ��: class_id -> action_type
# action_type: 0=click(�����㰴), 1=long press(��������)
# ģ�������������ӳ��ɶ������ͣ��ٴ���������
CLASS_TO_ACTION_TYPE = {
    0: 0,
    1: 1,
}

# Keyboard action behavior
# ��һ�������������������ΰ������������̰�����������ȴ�ͷ��ͷ�ʽ��
ENABLE_KEYBOARD_ACTION = True  # ��������Ϊ False ��֤��ȷ�Ϻ��ٸ� True��
LONG_PRESS_DURATION_SEC = 0.09   # ��������ڣ��룩�������ڶ�֡�ݴ���ȷ���뿪�ж���������̧��
TRIGGER_COOLDOWN_SEC = 0.01 # ͬһ lane ������ȴʱ�䣨�룩��
INPUT_MODE = "scancode"  # scancode | vk����Ϸ�������� scancode��
TAP_DURATION_SEC = 0.01  # �㰴ʱ���³���ʱ�䣨�룩����ֹ����/̧����춪ʧ��
PRINT_KEY_IO_LOG = False  # �򿪺��ӡÿ�ΰ������ͽ���뵱ǰ����״̬��
PRINT_HOLD_REFRESH_LOG = True  # �򿪺��ӡ����������־��Ƶ����־Ĭ�Ϲرա�

# Loop behavior
# ���������ѭ����ˢ�½��ࡢ������ʾ����־��ϸ�̶ȡ�
FPS = 60.0           # <0 ��ʾ����֡�ʣ����߿��ܵ��¼�ⲻ�ȶ���
SHOW_WINDOW = False # �Ƿ���ʾ���ӻ����ڣ�����ʱ���鿪����
PRINT_EMPTY = True # �Ƿ��ӡ�޴���֡��Ϣ������ʱ���鿪����
PRINT_TRIGGER_LOG = True# �Ƿ��ӡ������־�����Խ׶ν��鿪����
HEARTBEAT_EVERY = -1   # <=0 ����ӡ����������Ϊÿ N ֡�������״̬��

# Latency metrics: from capture-start to action trigger
# ����ͳ�ƴӡ�ץȡ��һ֡����������������֮��ľ����ӳ١�
ENABLE_DECISION_LATENCY = True# �Ƿ����þ����ӳ�ͳ�ơ�
PRINT_LATENCY_PER_ACTION = True# �Ƿ���ÿ�δ�����־���ӡ�ӳ١�
LATENCY_SUMMARY_EVERY = 20# ÿ���� N �δ�ӡһ���ӳ�ͳ��ժҪ��
# =========================================================


# ---------------------- SendInput ------------------------
# ��һ���� Windows ԭ������ע�붨�塣
# ���ƹ��ı�����㣬ֱ�ӷ��Ͱ����¼������ʺ���Ϸ������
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
    # �ӳٵ��������࣬��������ʱ������ȱʧֱ���˳���
    # ����ʵ������ʱ���룬��������۽���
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
    # ͳһ·����ʽ�������Сд/��Ծ���·��Ӱ���ͻ�жϡ�
    return os.path.normcase(os.path.abspath(p))


def _import_real_mss():
    """Import third-party mss package even when local file mss.py exists."""
    # ��ĿĿ¼���б��� mss.py��������ʽ���ͬ�������ͻ��
    # ���� import mss ���ܵ��뱾���ļ������ǵ������⡣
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
    # ���ݲ�ͬ�汾 mss���е��ṩ mss()���е��ṩ MSS()��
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
    # �������������ʾ���߽�ü�����֤ץͼ����Ϸ���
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
    # mss ���� BGRA������ȥ�� alpha ͨ�������� BGR��
    shot = sct.grab(region)
    return np.asarray(shot, dtype=np.uint8)[:, :, :3]  # BGRA -> BGR


def _lane_for_x(x_local: float) -> Optional[Dict[str, object]]:
    # ����Ŀ�����λ���ж����� lane��
    for lane in LANES:
        if float(lane["x_min"]) <= x_local < float(lane["x_max"]):
            return lane
    return None


def _is_y_in_trigger_band(y_local: float) -> bool:
    return TRIGGER_Y_MIN <= y_local <= TRIGGER_Y_MAX


def _long_note_trigger_y(y1_local: float, y2_local: float, hold_active: bool) -> Tuple[bool, float]:
    # �����𰴣��ÿ��±�Ե�����ж��������ⳤ������ʱ���ĵ�ƫ�뵼��©������
    # �������У�ֻҪ�������ж������ص������ڣ�ֱ��β���뿪�ж�����
    y_top = min(y1_local, y2_local)
    y_bottom = max(y1_local, y2_local)
    # Overlap test between [y_top, y_bottom] and [TRIGGER_Y_MIN, TRIGGER_Y_MAX].
    in_band_overlap = (y_bottom >= TRIGGER_Y_MIN) and (y_top <= TRIGGER_Y_MAX)
    if hold_active:
        return in_band_overlap, y_bottom
    #�����û�г�������ô���ÿ��±�Ե�����ж��������������ⳤ������ʱ���ĵ�ƫ�뵼��©����
    return in_band_overlap and (y_bottom >= TRIGGER_Y_MIN), y_bottom


def _is_vk_pressed(vk_code: int) -> bool:
    return bool(GetAsyncKeyState(int(vk_code)) & 0x8000)




def _yield_thread() -> None:
    # �ȴ���һ֡ʱ�ó� CPU������ busy-spin ��ռ�����̡߳�
    try:
        SwitchToThread()
    except Exception:
        pass

def _send_key_event(key_name: str, key_up: bool) -> bool:
    # ͳһ��װ��������/̧�𣬰� INPUT_MODE ѡ���ͷ�ʽ��
    vk = KEY_TO_VK.get(key_name.lower())#���ݰ�������ȡ��Ӧ��������룬������������� KEY_TO_VK �У��򷵻� None��
    if vk is None:
        return False
    flags = KEYEVENTF_KEYUP if key_up else 0
    #���� key_up ���������ǰ��»���̧���¼���KEYEVENTF_KEYUP ��ʾ̧���¼������ key_up Ϊ True���� flags ����Ϊ KEYEVENTF_KEYUP������Ϊ 0��
    w_vk = int(vk)#w_vk ��������룬Ĭ��Ϊ vk ��ֵ��
    w_scan = 0#w_scan ��ɨ���룬Ĭ��Ϊ 0��ɨ���������������ı��룬��Щ��Ϸ������Ҫʹ��ɨ��������ȷʶ�𰴼���

    if INPUT_MODE == "scancode":
        scan = int(MapVirtualKeyW(int(vk), MAPVK_VK_TO_VSC))
        #��� INPUT_MODE �� "scancode"������Ҫ���������ת��Ϊɨ���롣MapVirtualKeyW �����������ת�������� MAPVK_VK_TO_VSC ��ʾ���������ת����ɨ���롣
        if scan == 0:
            # ���ת��ʧ�ܣ�scan ���� 0����ʱ�޷����Ͱ����¼�����ӡ��־������ False��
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
    # �������㰴���������� down+up��
    ok1 = _key_down(key_name)
    ok2 = _key_up(key_name)
    return ok1 and ok2

def _is_process_admin() -> Optional[bool]:
    # ��鵱ǰ�����Ƿ�Ϊ����Ա��
    # ����ϷΪ����Ա���ж��ű����ǣ�Windows ��������ע�롣
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return None

def _draw_detections(frame: np.ndarray, detections: List[Dict[str, float]]) -> np.ndarray:
    # ���Կ��ӻ������Ƽ�����ĵ������Ŷȡ�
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
    # ����ǰ��������Ƿ�Ϸ���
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
    last_trigger_ts: Dict[str, float] = {}#��¼ÿ�� lane �ϴδ�����ʱ���������ʵ�ִ�����ȴ������ͬһ lane ��Ŀ���ڶ�ʱ�����ظ�������
    # lane_name -> (release_at, key_name)
    active_holds: Dict[str, Tuple[float, str]] = {}
    # lane_name -> queued tap count
    pending_tap_counts: Dict[str, int] = {}
    # lane_name -> (release_at, key_name)
    active_taps: Dict[str, Tuple[float, str]] = {}
    #��¼��ǰ���ڳ����� lane���Լ���Ӧ���ͷ�ʱ��Ͱ�����������⵽����Ŀ����봥����ʱ������ active_holds ���¼��� lane ���ͷ�ʱ�䣨��ǰʱ�� + ��������ʱ�䣩��
    # ����ѭ���лᶨ�ڼ�� active_holds���ͷ���Щ�Ѿ������ͷ�ʱ��İ�����ͬʱ�����ͬһ lane ������⵽Ŀ����봥������
    # ��ˢ����� lane �� active_holds ����ͷ�ʱ�䣬ȷ��������������ס��ֱ��Ŀ���뿪��������

    latency_count = 0
    latency_sum = 0.0
    latency_max = 0.0

    def release_expired_holds(now_t: float) -> None:
        # ������������̧�𣬶��Ǽ�¼ release_at����ʱ���ͷš�
        # ��ͬ lane ���������ڣ�������ѭ���в������ڡ�
        done = [lane for lane, (release_at, _) in active_holds.items() if now_t >= release_at]
        for lane in done:
            _, key_name = active_holds[lane]
            if ENABLE_KEYBOARD_ACTION:
                _key_up(key_name)
            del active_holds[lane]
            if PRINT_TRIGGER_LOG:
                print(f"[release] lane={lane} key={key_name}")

    def process_tap_queue(now_t: float) -> None:
        # ���ͷŵ��ڵ㰴
        done = [lane for lane, (release_at, _) in active_taps.items() if now_t >= release_at]
        for lane in done:
            _, key_name = active_taps[lane]
            del active_taps[lane]
            if lane in active_holds:
                continue
            if ENABLE_KEYBOARD_ACTION:
                _key_up(key_name)
            if PRINT_TRIGGER_LOG and PRINT_HOLD_REFRESH_LOG:
                print(f"[tap-release] lane={lane} key={key_name}")

        # ��������һ���Ŷӵ㰴��ͬ lane ����ִ�У�����ϲ�
        for lane in LANES:
            lane_name = str(lane["name"])
            pending = pending_tap_counts.get(lane_name, 0)
            if pending <= 0 or lane_name in active_holds or lane_name in active_taps:
                continue

            key_name = str(lane["key"]).lower()
            send_ok = True
            if ENABLE_KEYBOARD_ACTION:
                send_ok = _key_down(key_name)

            if TAP_DURATION_SEC > 0:
                active_taps[lane_name] = (now_t + TAP_DURATION_SEC, key_name)
            elif ENABLE_KEYBOARD_ACTION:
                send_ok = send_ok and _key_up(key_name)

            pending -= 1
            if pending > 0:
                pending_tap_counts[lane_name] = pending
            else:
                pending_tap_counts.pop(lane_name, None)

            if PRINT_TRIGGER_LOG and PRINT_HOLD_REFRESH_LOG:
                print(f"[tap-start] lane={lane_name} key={key_name} remaining={pending} send_ok={send_ok}")


    with _create_mss_client() as sct:
        region = _build_region(
            monitors=sct.monitors,
            monitor_index=MONITOR_INDEX,
            left=CAP_LEFT,
            top=CAP_TOP,
            width=CAP_WIDTH,
            height=CAP_HEIGHT,
        )
        region_left = float(region["left"])
        region_top = float(region["top"])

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
                loop_now = time.perf_counter()
                release_expired_holds(loop_now)
                process_tap_queue(loop_now)

                if frame_interval > 0 and loop_now < next_tick:
                    _yield_thread()
                    continue
                if frame_interval > 0:
                    next_tick += frame_interval
                    if next_tick < loop_now:
                        next_tick = loop_now + frame_interval
                # ץȡ��ǰ��Ļ֡��ִ�� ONNX ������
                capture_start = loop_now
                frame = _capture_region(sct, region)
                detections = detector.detect(frame)

                # ͬһ֡ÿ�� lane ֻ������ӽ���������Ŀ�ꡣ
                # �������Լ���ͬλ�ö�����µ��ظ�������
                lane_best: Dict[str, Dict[str, object]] = {}
                held_long_in_trigger: Set[str] = set()
                held_long_out_trigger: Set[str] = set()
                #���ڼ�¼ÿ�� lane ��ѵ��Ǹ�Ŀ����Ϣ������λ�á����Ŷȡ����Ͷ������͵ȡ�

                for det in detections:  
                    #�Ѽ�⵽������Ŀ�갤���������ж��Ƿ���봥�������Լ���Ӧ�� lane �Ͷ������͡�
                    lx = float(det["center_x"])
                    ly_center = float(det["center_y"])
                    lx_abs = lx + region_left
                    ly_center_abs = ly_center + region_top
                    conf = float(det["confidence"])
                    cls_id = int(det["class_id"])

                    lane = _lane_for_x(lx_abs)#�ж�һ��Ŀ�������Ǹ�lane
                    if lane is None:
                        continue
                    lane_name = str(lane["name"])

                    action_type = CLASS_TO_ACTION_TYPE.get(cls_id)
                    if action_type not in (0, 1):
                        continue

                    in_trigger = False#�����ж����Ŀ���Ƿ�����˴�������Ĭ������Ϊ False
                    judge_y = ly_center_abs
                    if action_type == 1:
                        #���Ŀ��Ϊ������������ʹ�ÿ��±�Ե�����ж������ⳤ������ʱ���ĵ�ƫ�뵼��©����
                        # ͬʱ���������ڼ�ֻҪ�����ж������ص������ڣ�ֱ��β���뿪�ж�����
                        y1_local = float(det.get("y1", ly_center)) + region_top
                        y2_local = float(det.get("y2", ly_center)) + region_top
                        hold_active = lane_name in active_holds
                        in_trigger, judge_y = _long_note_trigger_y(y1_local, y2_local, hold_active)
                        if hold_active:
                            if in_trigger:
                                held_long_in_trigger.add(lane_name)#����Ѿ��ڳ���״̬�ˣ���ô���ÿ��ϱ�Ե�뿪�ж��������������ⳤ������ʱ���ĵ�ƫ�뵼��©����
                            else:
                                held_long_out_trigger.add(lane_name)
                    else:
                        in_trigger = _is_y_in_trigger_band(ly_center_abs)

                    if not in_trigger:#���Ŀ��û�н��봥�������Ͳ��������Ŀ���ˣ�
                        continue

                    prev = lane_best.get(lane_name)
                    #����ͬһ lane �Ķ��Ŀ�ֻ꣬�����Ǹ������ӽ����������ģ������ظ�������
                    # ������ judge_y ���Ƚ��ĸ�Ŀ����ӽ���������
                    if prev is None or judge_y > float(prev["ly"]):
                        #�����ǰĿ����ӽ���������judge_y ���󣩣�
                        # �͸��� lane_best ����� lane ����Ϣ����¼���Ŀ���������ݡ�
                        lane_best[lane_name] = {
                            "lane": lane,
                            "lx": lx_abs,
                            "ly": judge_y,  # ��¼���ڱȽϵ� Y ����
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
                        #���ͬһ lane ������⵽Ŀ����봥��������ô��ˢ����� lane �� active_holds ����ͷ�ʱ�䣬ȷ��������������ס��ֱ��Ŀ���뿪��������
                        new_release_at = max(prev_release_at, hold_now_t + LONG_PRESS_DURATION_SEC)
                        active_holds[lane_name] = (new_release_at, key_name)
                        if PRINT_TRIGGER_LOG and PRINT_HOLD_REFRESH_LOG:
                            print(
                                f"[hold-refresh] frame={frame_id} lane={lane_name} key={key_name} "
                                f"new_release_in={new_release_at - hold_now_t:.3f}s"
                            )
                        

                    

                centers_screen: List[Tuple[float, float]] = []

                for lane_name, info in lane_best.items():
                    # ��ģ�����ת��Ϊʵ�ʶ�����
                    lane = info["lane"]
                    lx = float(info["lx"])
                    ly = float(info["ly"])
                    conf = float(info["confidence"])
                    cls_id = int(info["class_id"])
                    key_name = str(lane["key"]).lower()

                    action_type = int(info["action_type"])

                    centers_screen.append((lx, ly))

                    now_t = time.perf_counter()

                    if lane_name in active_holds:
                        # �Ѵ��ڳ������У�����/�����ͷ����ڼ��׶δ�����
                        continue

                    last_t = last_trigger_ts.get(lane_name, 0.0)#���ͬһ lane ���ϴδ���ʱ�䣬ȷ��������ȴʱ��Ҫ�󣬱���ͬһ lane ��Ŀ���ڶ�ʱ�����ظ�������
                    if now_t - last_t < TRIGGER_COOLDOWN_SEC:
                        # ��ȴ��������������ͬһĿ������������
                        continue

                    # Action trigger: 0=tap key, 1=long press key
                    send_ok = True
                    if action_type == 0:#������������� 0���㰴������ lane �ŶӴ���ִ�У�����ͬ lane �㰴���ϲ���
                        pending_tap_counts[lane_name] = pending_tap_counts.get(lane_name, 0) + 1
                        queued = pending_tap_counts[lane_name]
                        action_desc = f"key_tap_queue(total={queued})"
                    else:#������������� 1��������������һ�����������¼������� active_holds ���¼��� lane ���ͷ�ʱ�䣨��ǰʱ�� + ��������ʱ�䣩��
                        #�����ڼ䲻�ظ������¶��������ⶶ�����ظ����������ڳ�����⵽��Ŀ��ʱˢ���ͷ�ʱ�䣬ȷ��������������ס��ֱ��Ŀ���뿪��������
                        if ENABLE_KEYBOARD_ACTION:
                            send_ok = _key_down(key_name)
                        pending_tap_counts.pop(lane_name, None)
                        active_taps.pop(lane_name, None)
                        active_holds[lane_name] = (now_t + LONG_PRESS_DURATION_SEC, key_name)
                        #�� active_holds ���¼��� lane ���ͷ�ʱ�䣨��ǰʱ�� + ��������ʱ�䣩���Ա���������ͷš�
                        action_desc = f"key_hold({LONG_PRESS_DURATION_SEC:.2f}s)"

                    last_trigger_ts[lane_name] = now_t#��¼��� lane �����´���ʱ���������ʵ�ִ�����ȴ������ͬһ lane ��Ŀ���ڶ�ʱ�����ظ�������

                    latency_ms = None
                    if ENABLE_DECISION_LATENCY:
                        # �����ӳٴ�ץͼ��ʼ������������ʱ������
                        latency_ms = (now_t - capture_start) * 1000.0
                        latency_count += 1
                        latency_sum += latency_ms
                        latency_max = max(latency_max, latency_ms)

                    if PRINT_TRIGGER_LOG:
                        msg = (
                            f"[trigger] frame={frame_id} lane={lane_name} key={key_name} "
                            f"class={cls_id} type={action_type} action={action_desc} "
                            f"conf={conf:.3f} screen=({lx:.1f},{ly:.1f}) send_ok={send_ok}"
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

                # �����͵㰴�ͷ�����ѭ����㴦����

                if centers_screen or PRINT_EMPTY:
                    if not PRINT_TRIGGER_LOG:
                        print(f"frame={frame_id} centers_screen_xy={centers_screen}")

                infer_ms = (time.perf_counter() - capture_start) * 1000.0

                if HEARTBEAT_EVERY > 0 and frame_id % HEARTBEAT_EVERY == 0:
                    # ������־���ڹ۲�ѭ��״̬������������ʱ��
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
                    # ���Դ��ڽ�����Ҫʱ��������������Ӱ�졣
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


        finally:
            # �˳�ǰͳһ�ͷ����г����������⿨����
            # Ensure all held keys are released on exit.
            for lane_name, (_, key_name) in list(active_holds.items()):
                if ENABLE_KEYBOARD_ACTION:
                    _key_up(key_name)
                if PRINT_TRIGGER_LOG:
                    print(f"[cleanup-release] lane={lane_name} key={key_name}")
            active_holds.clear()

            for lane_name, (_, key_name) in list(active_taps.items()):
                if ENABLE_KEYBOARD_ACTION and lane_name not in active_holds:
                    _key_up(key_name)
                if PRINT_TRIGGER_LOG and PRINT_HOLD_REFRESH_LOG:
                    print(f"[cleanup-tap-release] lane={lane_name} key={key_name}")
            active_taps.clear()
            pending_tap_counts.clear()

    if show_window:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


