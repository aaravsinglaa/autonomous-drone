"""Measures how much of the drone's video reaches this Mac, without decoding it.
Never takes off. Join the TELLO Wi-Fi first, then run:  python video_check.py
"""
import socket
import sys
import time

DRONE = ("192.168.10.1", 8889)
VIDEO_PORT = 11111
SECONDS = 12
RAW_VIDEO = "raw_video.h264"
FRAMES_PER_SECOND = 30  # what the Tello normally sends


def count_frames(video):
    """Count (all frames, keyframes) whose beginning is present in raw H.264 video."""
    frames = keyframes = 0
    position = video.find(b"\x00\x00\x01")
    while position != -1 and position + 4 < len(video):
        kind = video[position + 3] & 0x1F
        starts_picture = video[position + 4] & 0x80  # first piece of a new picture
        if kind in (1, 5) and starts_picture:
            frames += 1
            keyframes += kind == 5
        position = video.find(b"\x00\x00\x01", position + 3)
    return frames, keyframes


def ask(control, command, tries=3, wait=3):
    """Send a command and return the drone's text reply, or None."""
    for _ in range(tries):
        control.sendto(command.encode(), DRONE)
        deadline = time.time() + wait
        while time.time() < deadline:
            try:
                reply = control.recv(2048)
            except socket.timeout:
                continue
            if reply.isascii():  # skip the drone's occasional binary messages
                return reply.decode().strip()
    return None


def main():
    control = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    control.bind(("", 8889))
    control.settimeout(0.5)
    video = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    video.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2 * 1024 * 1024)
    video.bind(("", VIDEO_PORT))
    video.settimeout(0.2)

    try:
        reply = ask(control, "command")
    except OSError as error:
        reply = None
        print(f"Network error: {error}")
    if reply is None:
        print("The drone did not answer. Check it is on and you are on its Wi-Fi.")
        return 1
    # Which of this Mac's addresses talks to the drone (matters with a hotspot).
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.connect(DRONE)
    print(f"This Mac's address: {probe.getsockname()[0]} (should be 192.168.10.x)")
    probe.close()
    for question in ("battery?", "wifi?", "sdk?"):
        print(f"{question:9} {ask(control, question, tries=1)}")
    print(f"streamon  {ask(control, 'streamon')}")

    print(f"Counting video for {SECONDS} seconds...")
    packets, sizes = [0] * SECONDS, [0] * SECONDS
    start = time.time()
    with open(RAW_VIDEO, "wb") as raw:
        while (elapsed := time.time() - start) < SECONDS:
            try:
                data = video.recv(4096)
            except socket.timeout:
                continue
            raw.write(data)
            packets[int(elapsed)] += 1
            sizes[int(elapsed)] += len(data)
    for second in range(SECONDS):
        print(f"  second {second + 1:2}: {packets[second]:4} packets {sizes[second] / 1024:7.1f} KB")
    print(f"battery?  {ask(control, 'battery?', tries=1)}")
    print(f"streamoff {ask(control, 'streamoff', tries=1)}")

    if sum(packets) == 0:
        print("RESULT: no video arrived at all.")
        return 0
    with open(RAW_VIDEO, "rb") as raw:
        frames, keyframes = count_frames(raw.read())
    expected = SECONDS * FRAMES_PER_SECOND
    share = min(100, 100 * frames // expected)
    print(f"Frames that arrived: {frames} of about {expected} ({share}%), {keyframes} keyframes")
    # A full picture needs a keyframe. The frames in between only hold changes.
    if share >= 90 and keyframes:
        print("RESULT: good, nearly all of the video is arriving.")
    elif keyframes:
        print("RESULT: some video is being lost over Wi-Fi.")
    else:
        print("RESULT: most of the video is being lost over Wi-Fi.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
