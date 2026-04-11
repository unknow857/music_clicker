import argparse
import ctypes
import time
from ctypes import wintypes


if hasattr(wintypes, "ULONG_PTR"):
    ULONG_PTR = wintypes.ULONG_PTR
else:
    ULONG_PTR = ctypes.c_ulonglong if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_ulong

INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008
MAPVK_VK_TO_VSC = 0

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


user32 = ctypes.windll.user32
SendInput = user32.SendInput
SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int)
SendInput.restype = wintypes.UINT

MapVirtualKeyW = user32.MapVirtualKeyW
MapVirtualKeyW.argtypes = (wintypes.UINT, wintypes.UINT)
MapVirtualKeyW.restype = wintypes.UINT

GetAsyncKeyState = user32.GetAsyncKeyState
GetAsyncKeyState.argtypes = (ctypes.c_int,)
GetAsyncKeyState.restype = ctypes.c_short


def _is_vk_pressed(vk_code: int) -> bool:
    return bool(GetAsyncKeyState(int(vk_code)) & 0x8000)


def _build_key_input(vk_code: int, key_up: bool, mode: str) -> tuple[INPUT, int]:
    flags = KEYEVENTF_KEYUP if key_up else 0
    scan = int(MapVirtualKeyW(int(vk_code), MAPVK_VK_TO_VSC))

    w_vk = int(vk_code)
    w_scan = 0

    if mode == "scancode":
        if scan == 0:
            raise RuntimeError(f"MapVirtualKeyW failed for vk={vk_code}")
        flags |= KEYEVENTF_SCANCODE
        w_vk = 0
        w_scan = scan
    elif mode != "vk":
        raise ValueError("mode must be one of: scancode, vk")

    inp = INPUT()
    inp.type = INPUT_KEYBOARD
    inp.ki = KEYBDINPUT(
        wVk=w_vk,
        wScan=w_scan,
        dwFlags=flags,
        time=0,
        dwExtraInfo=0,
    )
    return inp, scan


def _send_one(inp: INPUT) -> tuple[bool, int, int]:
    ctypes.set_last_error(0)
    ret = int(SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT)))
    err = int(ctypes.get_last_error())
    return ret == 1, ret, err


def _tap_key(vk_code: int, mode: str, hold_ms: int) -> dict:
    down_inp, scan = _build_key_input(vk_code, key_up=False, mode=mode)
    down_ok, down_ret, down_err = _send_one(down_inp)
    state_after_down = _is_vk_pressed(vk_code)

    if hold_ms > 0:
        time.sleep(hold_ms / 1000.0)

    up_inp, _ = _build_key_input(vk_code, key_up=True, mode=mode)
    up_ok, up_ret, up_err = _send_one(up_inp)
    state_after_up = _is_vk_pressed(vk_code)

    return {
        "scan": scan,
        "down_ok": down_ok,
        "down_ret": down_ret,
        "down_err": down_err,
        "state_after_down": state_after_down,
        "up_ok": up_ok,
        "up_ret": up_ret,
        "up_err": up_err,
        "state_after_up": state_after_up,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SendInput keyboard injection test")
    parser.add_argument("--mode", choices=["scancode", "vk"], default="scancode")
    parser.add_argument("--key", choices=sorted(KEY_TO_VK.keys()), default="d")
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--hold-ms", type=int, default=15)
    parser.add_argument("--interval-ms", type=int, default=120)
    args = parser.parse_args()

    vk = KEY_TO_VK[args.key]

    print("=== SendInput Test ===")
    print(f"mode={args.mode} key={args.key} vk=0x{vk:02X}")
    print(f"sizeof(KEYBDINPUT)={ctypes.sizeof(KEYBDINPUT)} sizeof(INPUT)={ctypes.sizeof(INPUT)}")
    print("warning: this script sends real keyboard events to the focused window")

    success = 0
    for i in range(max(1, args.count)):
        result = _tap_key(vk, args.mode, max(0, args.hold_ms))
        ok = result["down_ok"] and result["up_ok"]
        if ok:
            success += 1
        print(
            f"#{i+1} scan={result['scan']} down_ok={result['down_ok']} down_ret={result['down_ret']} down_err={result['down_err']} "
            f"state_after_down={result['state_after_down']} up_ok={result['up_ok']} up_ret={result['up_ret']} up_err={result['up_err']} "
            f"state_after_up={result['state_after_up']}"
        )
        if args.interval_ms > 0 and i < args.count - 1:
            time.sleep(args.interval_ms / 1000.0)

    print(f"summary: success={success}/{max(1, args.count)}")


if __name__ == "__main__":
    main()
