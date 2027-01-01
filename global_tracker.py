"""
NeuroAlign — optional desktop keystroke tracker.

Captures key *timings only* (never which characters were typed beyond the
key code) across all applications while toggled ON, and streams them to the
backend so the rolling typing baseline keeps learning outside the browser.

Usage:
    pip install pynput requests
    python global_tracker.py [--url http://localhost:8000] [--session <id>]

Use the same session id as the browser (shown in the web UI header tooltip,
or pin one by opening http://localhost:8000/?session=<id>) so both feed the
same baseline.
"""
import argparse
import os
import threading
import time
import tkinter as tk

import requests
from pynput import keyboard

SEND_INTERVAL_S = 2.0
MAX_BUFFER = 2000

parser = argparse.ArgumentParser(description="NeuroAlign global keystroke tracker")
parser.add_argument("--url", default=os.getenv("NEUROALIGN_URL", "http://localhost:8000"))
parser.add_argument("--session", default=os.getenv("NEUROALIGN_SESSION_ID", "default"))
args = parser.parse_args()

ENDPOINT = args.url.rstrip("/") + "/api/telemetry/keystrokes"

# ── Shared state (guarded by _lock) ──
_lock = threading.Lock()
tracking_enabled = False
keystroke_buffer: list[dict] = []
keydown_times: dict = {}


def _key_code(key) -> int:
    """Best-effort Windows-style virtual key code, matching browser keyCode."""
    vk = getattr(key, "vk", None)
    if vk is None and hasattr(key, "value"):
        vk = getattr(key.value, "vk", None)
    if vk is None:
        char = getattr(key, "char", None)
        if char:
            vk = ord(char.upper()) if char.isalnum() else ord(char)
    return int(vk or 0) & 0x3FF


def send_to_backend() -> None:
    with _lock:
        if not keystroke_buffer:
            return
        payload = keystroke_buffer[:]
        keystroke_buffer.clear()
    try:
        resp = requests.post(
            ENDPOINT,
            json={"events": payload, "session_id": args.session},
            headers={"X-Session-ID": args.session},
            timeout=5,
        )
        resp.raise_for_status()
        print(f"Synced {resp.json().get('accepted', 0)}/{len(payload)} keystrokes.")
    except Exception as e:
        print(f"Backend unreachable, could not sync: {e}")


# ── pynput listeners ──
def on_press(key):
    with _lock:
        if not tracking_enabled:
            return
        code = _key_code(key)
        keydown_times.setdefault(code, time.perf_counter())   # ignore auto-repeat


def on_release(key):
    with _lock:
        code = _key_code(key)
        press_time = keydown_times.pop(code, None)
        if not tracking_enabled or press_time is None:
            return
        keystroke_buffer.append({
            "keyCode": code,
            "keyDown": press_time,             # seconds
            "keyUp":   time.perf_counter(),    # seconds
        })
        if len(keystroke_buffer) > MAX_BUFFER:
            del keystroke_buffer[:-MAX_BUFFER]


def buffer_sender():
    while True:
        time.sleep(SEND_INTERVAL_S)
        send_to_backend()


# ── Tkinter UI ──
def toggle_tracking():
    global tracking_enabled
    with _lock:
        tracking_enabled = not tracking_enabled
        enabled = tracking_enabled
        if not enabled:
            keydown_times.clear()
    if enabled:
        btn.config(text="Global Tracking: ON", bg="#27ae60")
        print("Global tracking enabled.")
    else:
        btn.config(text="Global Tracking: OFF", bg="#e74c3c")
        print("Global tracking disabled.")


def main():
    global btn
    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.daemon = True
    listener.start()
    threading.Thread(target=buffer_sender, daemon=True).start()

    root = tk.Tk()
    root.title("NeuroAlign Sync")
    root.geometry("250x80")
    root.attributes("-topmost", True)

    btn = tk.Button(root, text="Global Tracking: OFF", command=toggle_tracking,
                    bg="#e74c3c", fg="white", font=("Arial", 14, "bold"))
    btn.pack(expand=True, fill="both")

    print(f"Tracker started → {ENDPOINT} (session={args.session}). Toggle ON to sync.")
    root.mainloop()


if __name__ == "__main__":
    main()
