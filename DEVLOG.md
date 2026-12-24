# Development log

## 2026-12-23: First version

**Why:** The Tello phone app connected on an iPhone 18 Pro Max but showed no camera picture, so the plan became a custom remote on a Mac.

**Built**
- `ground_test.py`: checks the connection, battery and camera without taking off.
- `tello_remote.py`: keyboard flight with live video.

**Design choices**
- Python with DJITelloPy, a community library built on the official Tello SDK.
- Takeoff, land and emergency are sent without waiting for a reply. The library's own takeoff call can block for up to 20 seconds and retries, which could get in the way of an emergency stop.
- The remote sends stick positions 30 times a second in flight, because the drone lands itself after 15 seconds without commands.
- The drone is told to land if the window closes or the program crashes.

**Tested:** against a simulated drone only (takeoff, flying, photo, landing, emergency stop, low battery, stopping mid-flight).

**Next:** run the ground test on the real drone.

## 2026-12-24: Python 3.14 support

- Switched from `pygame` to `pygame-ce`, because `pygame` has no ready-made build for Python 3.14.
- Reran the simulated flight and ground test on Python 3.14. Both passed.
