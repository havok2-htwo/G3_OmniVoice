from __future__ import annotations

import contextlib
import logging
import sys
import threading
from collections.abc import Iterator

from .app import create_app
from .config import get_settings
from .g3_tls import run_server

app = create_app()


@contextlib.contextmanager
def windows_timer_resolution(period_ms: int = 1) -> Iterator[None]:
    """Run with a 1 ms Windows timer tick instead of the default 15.6 ms.

    asyncio timeouts end on a timer tick, so the 30 ms batch window lasted 37 ms on average (up to 46 ms) for
    every lone request; with a 1 ms tick it is 31.5 ms. Windows 11 ignores the request for a process whose window
    is minimised or hidden unless the process opts out of that throttling, hence the second call. No-op elsewhere.
    """
    if sys.platform != 'win32':
        yield
        return
    import ctypes
    from ctypes import wintypes

    active = False
    try:
        class PowerThrottling(ctypes.Structure):
            _fields_ = [('Version', wintypes.ULONG), ('ControlMask', wintypes.ULONG), ('StateMask', wintypes.ULONG)]

        # ProcessPowerThrottling = 4, PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION = 0x4; StateMask 0 = honour it.
        state = PowerThrottling(1, 0x4, 0)
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel32.SetProcessInformation(kernel32.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state))
        active = ctypes.windll.winmm.timeBeginPeriod(period_ms) == 0
    except Exception:  # noqa: BLE001 - latency nicety only
        active = False
    try:
        yield
    finally:
        if active:
            with contextlib.suppress(Exception):
                ctypes.windll.winmm.timeEndPeriod(period_ms)


def _log_thread_crash(args: threading.ExceptHookArgs) -> None:
    """Python prints the crash of a thread with its error text, which can quote a request. Through the log it shows
    only type and place (g3_debug cleans the traceback)."""
    if args.exc_type is SystemExit:
        return
    logging.getLogger('omnivoice_tts_server').error(
        'thread %s crashed', args.thread.name if args.thread else '?',
        exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
    )


def main() -> None:
    import torch

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision('high')

    threading.excepthook = _log_thread_crash
    settings = get_settings()
    with windows_timer_resolution():
        # uvicorn.run(), plus the optional HTTPS port (G3_TLS_ENABLED, off by default).
        run_server(
            app, service='tts', host=settings.host, port=settings.port, tls_dir=settings.data_dir / 'tls', reload=False,
            # An open dashboard is an endless stream; without a limit a stop waits until systemd kills the process (90 s).
            timeout_graceful_shutdown=20,
            # No line with the IP address per request; while debug is on they go to debug.log (g3_debug).
            access_log=False,
        )


if __name__ == '__main__':
    main()

