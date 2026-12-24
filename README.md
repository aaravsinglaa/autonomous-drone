# Autonomous Drone

The Tello app connected to my drone but the camera feed stayed black on my phone, so I'm writing my own controls for it in Python.

The first version is a keyboard remote for my Mac, with the camera feed in a window. Next I want it to recognise objects and follow them, and eventually fly itself.

## Setup (on your normal Wi-Fi)

Use Python 3.12 to 3.14, in the Mac's own Terminal app.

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

## 3. Follow me, hand signals and voice (webcam only for now)

```
python face_tracker.py
python gestures.py
python voice.py
```

- **Hand signals:** palm to the camera to stop, thumbs up for a photo, fist to land, flat hand to land on your hand, move your hand in a big circle to spin.
- **Voice:** "follow me", "come back", "stop", "land". It works offline, but needs the [small Vosk model](https://alphacephei.com/vosk/models) unzipped into `~/models`.

## Roadmap

Everything so far has been tested on a simulated drone. Real flights are next.

- [x] Ground test
- [x] Keyboard remote with live video
- [ ] Detect and follow objects with the camera
- [ ] Autonomous flight

Built with [DJITelloPy](https://github.com/damiafuentes/DJITelloPy).
