# Autonomous Drone

Fly a Ryze Tello drone from a computer, using Python. The goal is to grow this from a keyboard remote into a drone that uses computer vision and AI.

## Setup (on your normal Wi-Fi)

Use Python 3.11 to 3.13, in the Mac's own Terminal app.

```
python3 --version
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 1. Ground test

Turn the drone on and join its Wi-Fi (`TELLO-XXXXXX`). That Wi-Fi has no internet, so keep this page open. Then run:

```
python ground_test.py
```

It checks the connection, battery and camera, and saves `test_photo.png`. It never takes off.

## 2. Keyboard remote

Fly in an open, well-lit room, away from people and pets.

```
python tello_remote.py
```

| Key | Action |
| --- | --- |
| T | Take off |
| L or Esc | Land |
| W / S / A / D | Forward / back / left / right |
| Up / Down | Climb / sink |
| Left / Right | Turn |
| 1 / 2 / 3 | Slow / medium / fast |
| P | Save a photo |
| Backspace | Emergency: motors off, the drone falls |

Let go of the keys to hover. Closing the window lands the drone.

## Roadmap

- [x] Ground test
- [x] Keyboard remote with live video
- [ ] Computer vision: detect and follow objects
- [ ] AI: let the drone make its own flight decisions

Built with [DJITelloPy](https://github.com/damiafuentes/DJITelloPy).
