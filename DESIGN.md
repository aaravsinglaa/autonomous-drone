# Design

The goal is a drone that can be told "find the red backpack", then look around, build a map, plan a safe route and go to it by itself. A self-driving car has to solve the same four problems: see, understand, plan, control. This is a small version of that, with one camera on a Tello.

It all runs against a simulated world first. The real drone comes last.

## How the parts connect

```
camera picture
   |
   +--> finder.py      where is the thing I asked for?
   +--> objects.py     what everyday objects can I see?
   +--> depth.py       how far away is everything?
            |
            +--> scanmatch.py  line up known walls, to correct drift
            +--> tracks.py     which object is which, and where is it heading?
            +--> occupancy.py  top-down map: free, blocked or unknown
                     |
                 thinker.py    what am I trying to do now? (whichone.py: which door?)
                     |
                 planner.py    safest route there
                     |
                 safety.py     final limits, nothing gets past this
                     |
                 drone (world.py simulates it)
```

Files marked here but missing from the repo are still being built.

## Two ways to fly

**The step by step pilot** is the diagram above. Every decision can be explained, so it comes first.

**The learned pilot** is the main goal. One small neural network goes from what the drone sees to how it moves, inspired by how Tesla has described its end-to-end driving system. Tesla hasn't released that code, so this is our own much smaller version.

- It learns by copying. In the simulated world, `planner.py` can use the perfect map to fly well. The network only sees what the camera would see, and learns to do the same.
- It sees depth, not colour. Simulated colour pictures look nothing like a real room, but simulated depth is close to what `depth.py` gives.
- It also predicts its path, the space around it and its crash risk, so a person can see why it moved.
- `safety.py` still has the last word.
- Both pilots fly the same unseen rooms, and the results are written down, even if the learned one loses.

## Shared rules

Every file uses these, so the parts fit together.

- **Distances** are in metres, **angles** in degrees, **time** in seconds. The time is always passed in as `now`. Logic never reads the clock itself.
- **Map:** `x` is right (east), `y` is up the map (north). Heading 0 points along +y and grows clockwise, so heading 90 points along +x.
- **Pose** is a plain tuple: `(x, y, height, heading)`.
- **Sticks** come from `follow.py`: `Sticks(sideways, forward, climb, turn)`, from -100 to 100. Positive means right, forward, up and turn right. All zero means hover.
- **Speed:** full stick is taken as 1 metre per second, or 90 degrees per second for turning. The real drone will differ.
- **Pictures** are OpenCV BGR arrays. Boxes are `(x, y, width, height)` in pixels from the top left.
- **Camera:** 960x720, 70 degrees wide, level, facing forward. That makes the focal length about 686 pixels. A point `right` metres to the side and `ahead` metres in front appears at column `480 + 686 * right / ahead`.
- **Depth maps** are float arrays the same size as the picture, holding metres straight ahead (not along the ray). `nan` means unknown.
- **Map grid:** a 2D `int8` array called `cells`, where `cells[row, column]` is -1 for unknown, 0 for free and 100 for blocked. Columns follow x and rows follow y. `origin` is the `(x, y)` of the outer corner of `cells[0, 0]`, and `cell_size` is 0.1 metres. The simulated room runs from 0 to 8 metres, so centre its map on `(4, 4)`.

## The scene

Everything the drone knows at one moment is a plain dictionary. The pilots fill it in, and the 3D view, the brain and the flight log read it. Any part can be missing, so readers must cope without it.

| Key | What it holds |
| --- | --- |
| `time` | seconds |
| `pose` | `(x, y, height, heading)` |
| `pose_error` | how far off the position could be, in metres |
| `things` | list of dictionaries: `id`, `name`, `x`, `y`, `x_speed`, `y_speed`, `uncertainty`, `last_seen`, `confirmed` |
| `cells`, `origin`, `cell_size` | the map grid |
| `path` | list of `(x, y)` points still to fly |
| `goal` | `(x, y)` or `None` |
| `target` | what it was asked to find, such as "red backpack", or `None` |
| `state` | one word, such as `SCAN` |
| `reason` | one short sentence saying why |
| `crash_risk` | 0 to 1, or `None` |
| `battery` | percent, or `None` |

## Safety

- Unknown is never treated as safe.
- Old information counts as no information.
- When unsure, hover.
- Stop and land beat everything else.
- Only a person can take off: by pressing T, or by holding two controller buttons for a second.
- Only `ground_test.py`, `tello_remote.py`, `video_check.py`, `live_video.py`, `video_tests.py`, `dronelink.py` and `preflight.py` may talk to the real drone. Everything else, including the game controller, only suggests `Sticks`.
- `stop_short()` in `planner.py` blocks flying forward into anything close in the newest depth picture, even if the map says it's free.
- The drone waits for anyone within 1 m. If they stand still for 5 seconds, it goes around them instead, except when it's following them.

## Testing

- Logic files need no camera, model or internet, and have tests for normal use, edge cases and bad input.
- Anything with an AI model is also run on real pictures, including one with nothing in it. Made-up scores have hidden real bugs here before.
- Tests use fixed random seeds, so a failure can be repeated.
