# Autonomous Drone

The Tello app connected to my drone but the camera feed stayed black on my phone, so I'm writing my own controls for it in Python.

The first version is a keyboard remote for my Mac, with the camera feed in a window. Next I want it to recognise objects and follow them, and eventually fly itself.

The plan for flying itself is in [DESIGN.md](DESIGN.md).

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

To watch the camera live, keep the drone on the ground and run:

```
python live_video.py
```

It only shows video and can't fly the drone. The top line says how much of the video is arriving. Press Q to stop.

If the video is bad, this runs a set of tests to find out why, still on the ground. Turn the drone off and on first:

```
python video_tests.py
```

It takes about 3 minutes and saves the results to `video_tests.json`.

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

## 4. Everything together, with a pretend drone

```
python pilot.py
```

A fist has to be held for 5 seconds to land.

Press T to take off, then use your voice, hand signals and face. A small map shows where the drone would go. It never connects to the real drone.

Check the decision logic with `python -m unittest discover tests`.

## 5. Follow objects (webcam only for now)

Download the YOLOX model once, then name any of the 80 COCO objects:

```
mkdir -p ~/models
curl -L -o ~/models/yolox.onnx https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx
python objects.py bottle
```

## 6. Background blur and flight log

```
python background.py
python flight_log.py flights/FILE.csv
```

The first blurs everything behind you on the webcam. The second turns a recorded flight into a picture with its path, height, time and distance. Neither is connected to `pilot.py` yet.

## 7. Find anything you describe, and judge distance

Both use AI models that run on the Mac. Download them once, then they work without internet:

```
python finder.py --download
python depth.py --download
```

Then try them on the webcam:

```
python finder.py "red backpack"
python depth.py
```

`mission.py` decides what to do with them: look around in steps, wait for three sightings that agree, move closer, and hover when it's as close as is safe. Distance from one camera is only an estimate.

To see how good they really are, take photos with a tape measure, about 10 with the thing and 10 without, then mark both models:

```
python visioncheck.py --take "red backpack" --metres 2
python visioncheck.py --empty "red backpack"
python visioncheck.py --run
```

The photos stay on your Mac.

## 8. Find something and come back, in simulation

```
python thinker.py
```

Type an order such as `find the red backpack then come back`, and it prints each decision with its reason. `python world.py` lets you fly the simulated room yourself, and `python occupancy.py` shows the map filling in.

The brain also understands `go to the left door` and `the chair next to the bed`. If two things fit, it asks which one, and `no, the other one` works too. That part is tested on its own: the simulated room only has one of each thing.

Results on simulated rooms it had never seen, with no crashes in any of these:

| | Found it and came back |
| --- | --- |
| Exact position, perfect camera | 75 of 80 |
| The position drifts, the camera makes mistakes and mixes things up | 38 of 42 |

## 9. See what it knows in 3D

```
python view3d.py
```

It plays a whole search mission in simulation. Press 1, 2 or 3 to change the camera, and add `--video` to save it. `python view3d.py --street` shows a made-up street.

## 10. The learned pilot

`network.py` is a small neural network from depth pictures to a path and stick movements. `python network.py` trains it on simple made-up pictures to show that it can learn. It hasn't been trained to fly yet.

## 11. Game controller (pretend drone for now)

```
python controller.py
```

Works with Xbox, PlayStation and Switch Pro controllers, and with the keyboard when none is plugged in. Moving a stick takes over from the autopilot at once. Unknown controllers get a short setup.

## Roadmap

Everything so far has been tested on a simulated drone. Real flights are next.

- [x] Ground test
- [x] Keyboard remote with live video
- [x] Follow a face, hand signals and voice (webcam)
- [ ] Connect them to the real drone
- [ ] Autonomous flight

Built with [DJITelloPy](https://github.com/damiafuentes/DJITelloPy).
