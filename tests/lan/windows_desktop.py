"""Windows native smoke. Capture and send one W press to this program's own window."""

import os
import sys
import threading
import time


def main():
    import ctypes
    import tkinter as tk
    import numpy as np
    import win32gui
    import win32process
    import windows_capture
    from lumine2_client.env.game_env import ActionTimer, GeneralGameEnv
    from lumine2_client.model.action_protocol import parse_output

    timer = ActionTimer()
    try:
        assert not timer.wait(0.005, threading.Event())
    finally:
        timer.close()
    print("Win32 timer and Windows capture bindings loaded.", flush=True)
    if not ctypes.windll.user32.GetSystemMetrics(80):  # SM_CMONITORS
        print("No desktop monitor available for the native capture and input check.")
        return 77

    root = tk.Tk()
    game = None
    try:
        root.title("Lumine native input and capture fixture")
        root.geometry("380x260+32+32")
        root.attributes("-topmost", True)
        # The marker changes only when Windows delivers the expected key-up.
        root.configure(background="#1144d9")
        events = []
        root.bind("<KeyPress-w>", lambda _event: events.append("down"))

        def key_up(_event):
            events.append("up")
            root.configure(background="#d94411")

        root.bind("<KeyRelease-w>", key_up)
        root.update()
        root.focus_force()
        root.update()
        hwnd = win32gui.GetForegroundWindow()
        if not hwnd or win32process.GetWindowThreadProcessId(hwnd)[1] != os.getpid():
            print("The test window cannot obtain foreground focus in this desktop session.")
            return 77
        game = GeneralGameEnv(monitor_index=1)
        game.game_hwnd = hwnd

        def wait_marker(bgr):
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                root.update()
                with game.frame_lock:
                    frame = game.frame_buffer
                if frame is not None:
                    # Downsample for an inexpensive scan. The window occupies
                    # thousands of pixels and survives DPI scaling.
                    sampled = frame[::8, ::8, :3].astype("int16")
                    matches = np.all(np.abs(sampled - bgr) <= 5, axis=-1)
                    if np.count_nonzero(matches) >= 40:
                        return
                if game.capture_error:
                    raise RuntimeError("Windows capture failed") from game.capture_error
                time.sleep(0.02)
            raise RuntimeError(f"Test window marker {bgr} missing from captured frames")

        wait_marker([217, 68, 17])
        if win32gui.GetForegroundWindow() != hwnd:
            raise RuntimeError("Test window lost focus before the native input check")
        _, action = parse_output("<|action_start|>0 0 0<|action_sep|> W<|action_end|>")
        game.step(action)
        wait_marker([17, 68, 217])
        if events != ["down", "up"] or game.active_keys:
            raise RuntimeError(f"Unexpected native key delivery: {events}")
        print("Captured both marker colours and verified one native W press and release.")
    finally:
        if game is not None:
            game.close()
        root.destroy()
    return 0


if __name__ == "__main__":
    sys.exit(main())
