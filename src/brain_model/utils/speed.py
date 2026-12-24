"""Ask Windows to run this process at full speed.

Windows moves hidden background programs to the slow power-saving cores ("EcoQoS"). For long unattended runs that can
make a job several times slower. This switches that off for the calling process only. No effect on other systems."""
import ctypes
import os


def full_speed() -> bool:
    if os.name != "nt":
        return False

    class State(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    me, s = k.GetCurrentProcess(), State(1, 0x1, 0x0)       # take control of execution speed; throttling off
    k.SetPriorityClass(me, 0x20)                            # normal priority
    return bool(k.SetProcessInformation(me, 4, ctypes.byref(s), ctypes.sizeof(s)))   # 4 = ProcessPowerThrottling
