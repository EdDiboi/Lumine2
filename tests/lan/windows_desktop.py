"""Verify real Windows capture and input against a separate, owned game window."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time


def target_window(directory):
    import tkinter as tk
    import win32con
    import win32gui

    root = tk.Tk()
    root.title(f"Lumine native fixture {os.getpid()}")
    root.geometry("380x260+32+32")
    root.attributes("-topmost", True)
    root.configure(background="#1144d9")
    events = []

    def key_event(name):
        events.append(name)
        if name == "up":
            root.configure(background="#d94411")
            (directory / "events").write_text(",".join(events), encoding="ascii")

    root.bind("<KeyPress-w>", lambda _event: key_event("down"))
    root.bind("<KeyRelease-w>", lambda _event: key_event("up"))
    root.update()
    root.focus_force()
    root.update()
    hwnd = win32gui.GetAncestor(root.winfo_id(), win32con.GA_ROOT)
    (directory / "window.tmp").write_text(f"{hwnd} {os.getpid()}", encoding="ascii")
    (directory / "window.tmp").replace(directory / "window")
    def check_shutdown():
        if (directory / "stop").exists():
            root.destroy()
        else:
            root.after(20, check_shutdown)

    root.after(20, check_shutdown)
    root.mainloop()


def wait_marker(game, bgr):
    import numpy as np

    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        with game.frame_lock:
            frame = game.frame_buffer
        if frame is not None:
            # Allow minor display conversion differences and display scaling.
            sampled = frame[::8, ::8, :3].astype("int16")
            matches = np.all(np.abs(sampled - bgr) <= 5, axis=-1)
            if np.count_nonzero(matches) >= 40:
                return
        if game.capture_error:
            raise RuntimeError("Windows capture failed") from game.capture_error
        time.sleep(0.02)
    raise RuntimeError(f"Test window marker {bgr} missing from captured frames")


def main():
    import ctypes
    import psutil
    import win32gui
    import win32process
    from lumine2_client.env.game_env import ActionTimer, GeneralGameEnv
    from lumine2_client.model.action_protocol import parse_output

    timer = ActionTimer()
    try:
        assert not timer.wait(0.005, threading.Event())
    finally:
        timer.close()
    if not ctypes.windll.user32.GetSystemMetrics(80):  # SM_CMONITORS
        print("No desktop monitor available for the native capture and input check.")
        return 77

    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        child = subprocess.Popen([sys.executable, __file__, "--target", temp])
        game = hwnd = None
        try:
            startup = directory / "window"
            deadline = time.monotonic() + 10
            while not startup.exists():
                if child.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("The test window failed to start")
                time.sleep(0.02)
            hwnd, actual_pid = map(int, startup.read_text(encoding="ascii").split())
            # Windows' venv python.exe can be a launcher whose child runs Tk.
            descendant_pids = {p.pid for p in psutil.Process(child.pid).children(recursive=True)}
            if (actual_pid not in {child.pid, *descendant_pids} or not hwnd
                    or win32process.GetWindowThreadProcessId(hwnd)[1] != actual_pid):
                raise RuntimeError(f"Unexpected window {hwnd}, target PID {actual_pid}, "
                                   f"launcher {child.pid}, descendants {descendant_pids}")
            if win32gui.GetForegroundWindow() != hwnd:
                print("The test window cannot obtain foreground focus in this desktop session.")
                return 77
            game = GeneralGameEnv(monitor_index=1)
            game.game_hwnd = hwnd
            wait_marker(game, [217, 68, 17])
            if win32gui.GetForegroundWindow() != hwnd:
                raise RuntimeError("Test window lost focus before the native input check")
            _, action = parse_output("<|action_start|>0 0 0<|action_sep|> W<|action_end|>")
            game.step(action)
            wait_marker(game, [17, 68, 217])
            events = (directory / "events").read_text(encoding="ascii")
            if events != "down,up" or game.active_keys:
                raise RuntimeError(f"Unexpected native key delivery: {events}")
        finally:
            try:
                if game is not None:
                    game.close()
                    print("Windows capture and action timer closed.", flush=True)
            finally:
                (directory / "stop").touch()
                try:
                    child.wait(5)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    child.wait(5)
                    raise RuntimeError("The game fixture failed to close")
                if child.returncode:
                    raise RuntimeError(f"The game fixture exited with status {child.returncode}")
        print("Captured both marker colours and verified one native W press and release.", flush=True)
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--target":
        target_window(Path(sys.argv[2]))
    else:
        sys.exit(main())
