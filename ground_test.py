"""Tello ground test: checks the connection, battery and camera.

This script never sends a takeoff command, so the propellers stay still.
Join the drone's Wi-Fi (TELLO-XXXXXX) first, then run:  python ground_test.py
"""
import logging
import subprocess
import sys
import time

from djitellopy import Tello
from PIL import Image

PHOTO = "test_photo.png"


def main():
    Tello.LOGGER.setLevel(logging.ERROR)
    tello = Tello()

    print("1. Connecting to the drone...")
    try:
        tello.connect()
    except Exception as error:
        print(f"   FAILED: {error}")
        print("   Check that the drone is on, this Mac is on the TELLO Wi-Fi,")
        print("   any VPN is off, and the Tello phone app is closed.")
        return 1
    print("   OK")

    battery = tello.get_battery()
    print(f"2. Battery: {battery}%   Temperature: {tello.get_temperature():.0f} C")
    if battery < 30:
        print("   Charge it before flying.")

    print("3. Starting the camera (can take about 10 seconds)...")
    try:
        tello.streamon()
        reader = tello.get_frame_read()
        # The library shows a blank 400x300 placeholder until real video arrives.
        deadline = time.time() + 10
        while reader.frame.shape[:2] == (300, 400) and time.time() < deadline:
            time.sleep(0.1)
        time.sleep(1.5)  # let the exposure settle
        frame = reader.frame
        if frame.shape[:2] == (300, 400):
            raise RuntimeError("the drone connected but sent no video")
    except Exception as error:
        print(f"   FAILED: {error}")
        print("   Allow Python if macOS asks about incoming connections (or check")
        print("   System Settings > Network > Firewall), restart the drone, retry.")
        tello.end()
        return 1

    Image.fromarray(frame).save(PHOTO)
    print(f"   OK: {frame.shape[1]}x{frame.shape[0]} video, saved {PHOTO}")
    if frame.mean() < 10:
        print("   The picture is almost black. Uncover the lens, add light, retry.")
    if sys.platform == "darwin":
        subprocess.run(["open", PHOTO], check=False)

    tello.end()
    print("Done. If the photo looks right, the drone's camera works.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
