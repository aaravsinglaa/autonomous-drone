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

## 2026-12-24: First ground test on the real drone

- Connection worked, battery 51%, temperature 78 C, 960x720 video.
- The photo showed a real picture at the top, but about 65% of it was flat green, which means video data was missing. It was taken 1.5 seconds after the video started.
- The library logged one "can't decode byte 0xcc" error. The drone's first reply wasn't text, and the retry worked.
- `ground_test.py` now watches the video for 8 seconds, saves the latest frame without green areas, and reports how many frames had them. It doesn't detect smeared frames, so the photo still needs a look.

**Next:** rerun it to see if the green was only at the start.

## 2026-12-24: Second ground test, video still broken

- Only 1 frame arrived in 8 seconds and it was mostly green. The library then timed out waiting for video.
- Commands work: battery 48%, temperature 65 C.
- The drone flashed red, which the manual lists as low battery, even though it reported 48%.
- The Tello phone app had no picture either, so the drone's own video is now a suspect. That corrects the earlier guess that the app or phone was at fault.
- Added `video_check.py`, which counts raw video data without decoding it.

**Next:** charge fully, then run `video_check.py`. No flying until the video is steady.

## 2026-12-24: Most of the video is lost over Wi-Fi

- With a fresh battery (78%), video data arrived in all 12 seconds, but very little of it. The raw recording holds the start of only about 6% of the expected frames, and no keyframes, so no full picture can be built.
- `video_check.py` first called this "steady", which was wrong: it only counted packets. It now counts the frames that arrive.
- The drone reported a strong signal (90), so distance isn't the likely cause. Suspects: interference from nearby hotspot, Bluetooth or AirDrop radios, or the drone's own Wi-Fi.

**Next:** turn the nearby radios off and run it again.

## 2026-12-24: Ruled out the phone hotspot

- Ran the video check three more times: 7%, 7% and 5% of frames, no keyframes. The last run was with the iPhone unplugged, so the hotspot isn't the cause.
- Only about 20 to 40 KB arrives each second. The small header packets get through every second while the large picture packets don't, which looks like a very slow Wi-Fi link rather than random loss.
- After a restart, the drone flashed its normal yellow, not red.

**Next:** check the Mac's link speed and how busy the channel is, then test away from the home router.

## 2026-12-24: Crowded Wi-Fi, and starting on computer vision

- The Mac's link to the drone looks fine: -28 dBm signal, 65 Mbps, channel 8. About 24 other networks overlap that channel. Next video test is somewhere with few networks.
- Started `face_tracker.py` on the Mac's webcam while the drone's video is unreliable. It finds faces with YuNet, a small pretrained model (MIT license, from OpenCV's model zoo).

## 2026-12-24: Follow me, on the webcam

- The tracker now picks the biggest face as the one to follow.
- `follow.py` turns that face's position into drone movements: turn to centre it, climb or sink to level it, and move forward or back to keep a set distance. No face means hover.
- The movement shows on the webcam picture. Nothing is sent to the drone yet.

**Next:** hand signals, then try it on the drone once its video works.

## 2026-12-24: Hand signals and voice

- Built `gestures.py` and `voice.py` in parallel with two VS Code agents, each in its own Git worktree.
- Review caught three bugs in the voice code: "I'll follow up later" triggered follow, one phrase fired five times, and "follow me stop" stopped and then followed again. All fixed. Stop and land now cancel anything else in the same sentence.
- Checked with typed phrases and made-up hand shapes. Neither is connected to the drone.

**Next:** try both with a real hand and voice.

## 2026-12-24: First real hand signal test

- Open palm (stop), thumbs up (photo) and a sideways fist (land) worked on the webcam.
- Bug found by testing: an upright fist read as "photo" instead of "land".
- Fix: a thumbs up now needs the thumb clearly above and away from the fingers, compared with palm size. The limits come from measurements on seven real photos.
- Checked on those photos, turned and mirrored: 202 of 202 correct, up from 146. All from one person in one room, so it needs more hands and lighting.

## 2026-12-24: Land on hand

- New sign: a hand held out flat means "land on hand", like the Tello app's palm landing. A fist still means land where it is.
- It uses the 3D direction of the palm: facing the camera means stop, facing up means land on hand.
- Checked on 12 real photos, turned, mirrored and resized: 634 of 640 correct. There is only one photo of a flat hand so far, so this sign needs the most live testing.
- The drone part isn't built. A camera that looks forward can't see a hand underneath, so the drone will need another way to find it.

## 2026-12-24: Spin

- New sign: circle a finger to make the drone spin. This is the first sign that uses movement, so the code follows the fingertip for up to 3 seconds and looks for one and a quarter turns.
- Tests: made-up circles at five speeds and sizes all worked. Waving, raising a hand and half loops never set it off. Random hand movement did 3 times in 300.
- Found while testing: a moving hand passes through other signs, and pointing at the camera read as "land on hand". Now every sign except stop needs a still hand, and "land on hand" needs the thumb out.
- Not tried live yet, and not connected to the drone.

## 2026-12-24: Second live test

- "Land on hand" stopped working live. The new thumb check was too strict, because it was tuned on one photo. It now adds up thumb and middle finger reach, and allows more tilt.
- Spin was too easy to set off with a finger. It now follows the knuckle, so the whole hand has to move in a big circle.
- Pressing C in the camera window saves 20 photos of a sign to `gesture_samples/` (kept off GitHub), to tune the rules on more real examples.

## 2026-12-24: Everything in one program

- `pilot.py` combines face following, hand signals and voice, and shows a pretend drone on a small map.
- `brain.py` makes the decisions and has its own tests, separate from the camera and microphone.
- Safety rules: only the T key can take off, stop cancels everything except a landing, a lost face means hover, and a held sign counts once.
- Live webcam results before this: all five hand signs and all four voice commands worked. "I'll follow up later" was ignored.
- The voice commands obey anyone nearby, including a speaker.

## 2026-12-24: First live pretend flight

- Every step of the full test list worked live on the webcam.
- A fist now has to be held for 5 seconds to land, with a countdown on screen, because closing a hand kept landing it. Saying "land" or pressing L is still instant.
- **To fix before a real flight:** the follow and come back distances are set for sitting at a desk. By a rough estimate they'd bring the real drone to about 0.75 m and 0.5 m from the face, which is too close.

## 2026-12-24: Object tracking and safety rules

- Two more VS Code agents built `objects.py` (YOLOX, 80 kinds of object) and `safety.py` (battery, signal, height and speed limits).
- Review found that the object tracker reported a ball, a bottle and a dog in a blank grey picture. The model's scores were already between 0 and 1, but the code squashed them a second time, so everything passed. All its tests passed too, because they used made-up scores. Fixed, and checked with the real model on real photos.
- Safety gap fixed: changing direction kept moving the old way for two more steps, and it could keep climbing above 250 cm after a height jump. Both now stop at once.
- Neither is connected to `pilot.py` yet.

## 2026-12-24: Background blur and flight log

- Two more VS Code agents built `background.py` (blurs the room behind a person) and `flight_log.py` (records a flight and draws it).
- Blur fixes: with nobody in view, parts of the room stayed sharp, and a person filling the whole picture got blurred. Both came from stretching the model's scores to always run from 0 to 1. The blur is also stronger now, and takes about 15 ms a frame on a test computer instead of 35.
- Log fixes: the map stretched to fill its box, so a round flight looked like an oval. It now uses one scale, with a 1 m marker. Broken numbers in a damaged file crashed it and are now skipped.
- The blur was checked on a real photo with an older copy of the same kind of model, not the exact one it downloads. It still needs a live try.
- Next: search for anything described in words, and judge distance from one camera.

## 2026-12-24: Find it missions and depth

- Three VS Code agents built `finder.py` (finds anything described in words), `depth.py` (distance from one camera) and `mission.py` (search, confirm, approach). A fourth wrote tests for `pilot.py`.
- **Mission:** its tests passed, but it reached the target in 0 of 200 simulated searches. One missing distance ended the mission for good, it aimed to stop before the point it counted as arrived, and one picture seen three times counted as three sightings. Now 200 of 200 arrive, and 200 of 200 empty rooms with occasional false sightings end in "not found".
- That simulation is a simple one: a single object, no walls, and a made-up detector. It tests the logic, not the AI.
- **Depth:** it missed a thin pole 0.6 m ahead, called a zone clear when 99.9% of it was unknown, and hid the error when its model was missing. All fixed.
- **Finder:** boxes drawn on the video could get into the picture the model was looking at, and an answer about the last search could count for the next one. Both fixed. Box positions are right on wide, square-ish and tall pictures.
- **Pilot:** the new tests found that the microphone stayed open if voice crashed. Fixed.
- **Not tested here:** the real finder and depth models, for accuracy or speed. If one look takes much over half a second, distances count as unknown and the drone won't move forward.

## 2026-12-24: A world to practise in, a map and moving things

- Three more VS Code agents built `world.py` (a simulated room), `occupancy.py` (the map) and `tracks.py` (follows moving things). All their own tests passed.
- **World:** a flat wall read 2.0 m in the middle of the picture and 2.4 m at the edges, anything behind a small object disappeared, and 4 of 150 targets had no wide enough route. The drone also "hit" boxes it was flying over.
- **Map:** forgetting one old wall wiped every free space, 278 cells to 0. It couldn't see a table edge 13 cm below the drone. One of its safety tests never tested anything, because its map had no free space.
- **Tracks:** one false sighting 2.5 m away dragged a still person by 1.1 m, and the matching got slower very quickly with more things in view. It now uses the real Hungarian method, checked against trying every combination.
- Flown together through 20 simulated rooms: of 66,000 cells marked free, none was really solid. It was given the drone's true position, so drift isn't tested yet.

## 2026-12-24: It finds things by itself

- "Find the red backpack then come back" now works from start to finish in simulation: `thinker.py` decides, `occupancy.py` maps, `planner.py` finds the way.
- **Result:** in 80 rooms it had never seen, it found the backpack and came back in 75. No crashes. The other 5 ran out of time or said it couldn't find it.
- The simulation is kind to it: it knows its exact position, and the detector never makes mistakes. Drift and a real camera will make this much harder.
- **Planner:** the agent's version finished 1 of 50 trips in its own test, which only checked for crashes, so it passed. Route following is rewritten.
- **Thinker:** the agent's version chose a new destination on every update, so it never arrived anywhere. Rewritten. It now remembers places, explores the edge of the map, and only picks places it can reach.
- **Best bug of the day:** a person walking past left a trail of ghost walls on the map, which blocked doorways. Boxes around people are now left out of the wall map.
- An inspector agent found four smaller bugs. The real one: the keyboard remote kept sending movement after the drone's signal was lost. It now hovers.

## 2026-12-24: 3D view, position and the learned pilot

- **3D view:** `view3d.py` draws what the drone knows, with walls, people, the target and its path. The agent's version turned a room's outer wall into one solid block and dropped any wall that was partly behind the camera. Rewritten around the real search mission, at about 50 pictures a second on a test computer.
- **Position:** `locate.py` ignored sideways flight, and its correction moved the drone onto the landmark instead of shifting it by the difference. Rewritten. In 200 made-up flights it's off by 0.6 m on average after a minute with only the drone's sensors, and 0.1 m with landmarks. The true position is inside its stated error 96% of the time.
- The units and directions of the Tello's speed readings aren't documented clearly, so they still need checking on the real drone.
- **Learned pilot:** in the agent's version, training crashed on the first step, and its demo gave the network the answer in its input. Rewritten, about 650,000 numbers.
- **Proof that it can learn:** on made-up pictures of a post, it goes round the correct side on over 99% of new ones. With shuffled answers it only guesses, so nothing leaks. It warned about 91 to 100% of crashes over four training runs, with 1 to 13% false alarms.
- It hasn't learned to fly yet. That needs thousands of simulated flights.
- All of these passed their own tests before review.

## 2026-12-24: Drift, the first realistic problem

Every number before this used the simulator's exact position and a detector that never makes mistakes. `practise()` in `thinker.py` can now turn on drift, and a camera that misses 25% of things, imagines the target now and then, and answers 0.4 s late.

| Find the backpack and come back | Worked | Crashes |
| --- | --- | --- |
| Perfect position and camera | 24 of 24 | 0 |
| Camera mistakes only | 20 of 20 | 0 |
| Drift only, nothing done about it | 19 of 24 | 0 |
| Drift, matched to the map grid (first try) | 10 of 24 | 0 |
| Drift, matched to exact wall points (`scanmatch.py`) | 22 of 24 | 0 |

- **Why the first try made it worse:** each picture lined up slightly inside the wall, the wall then grew there, and the next picture followed it. It walked 1.3 m off in 15 seconds. The new version compares with points from old views, which never change.
- After 85 seconds of exploring, it's 0.22 m off on average, against 0.36 m without it. The worst flight was still 0.55 m off.
- Agent 31 built `mapfix.py` for the same job. On the same flights it ended 1.25 m off, for the same reason as the first try, and its check for two places that look alike was switched off in the code. Not used.
- "Come back" counts as working when it really ends within 1 m of the start.

## 2026-12-24: Game controller

- `controller.py` flies the pretend drone with a real game controller. It was built in a separate chat and needed no fixes.
- Checked with 160,000 random readings: moving a stick or pressing stop always turned the autopilot off within the same reading, and nothing moved while it was unplugged.
- `safety.py` limits every stick to 40%, so the controller's normal (50) and fast (70) settings are the same for now. That's a decision for after the first real flights.
- Only tested with fake controllers so far.

## 2026-12-24: Look-alikes, "which one?" and marking the real models

Checked the next four agents' files (32 to 35).

- **Look-alikes:** I made the pretend camera call the suitcase "red backpack" in half of its looks. The drone flew to the wrong thing in 3 of 30 rooms, and in 12 of 30 when it was 70% of looks. The brain now keeps count of what each thing gets called, and rules it out once it's too often something else.

| How often the suitcase is misread | Went to the wrong thing before | After |
| --- | --- | --- |
| 50% | 3 of 30 | 0 of 30 |
| 70% | 12 of 30 | 5 of 30 |

- With camera mistakes and no look-alike, it still finds and returns in 29 of 30 new rooms.
- That came from agent 32's idea (`surecheck.py`). Its own code gave up on a real backpack 29% of the time if the camera missed 1 look in 4, and its test never flew a mission, so I used the idea and not the file.
- **Which one:** "the left door", "the chair next to the bed", "that one", "no, the other one". If two things fit, it asks. Agent 34's version got 24 of my 90 test orders wrong, and "not the red backpack" flew to the red backpack. `whichone.py` is rewritten and connected to the brain.
- **Marking the real models:** `visioncheck.py` tests the finder and depth on photos I take and measure. Agent 35's version was 850 lines, ran the model 56 times per photo to choose a limit, and its own test ran for minutes. Rewritten in 250.
- **Not used:** agent 33's `depthscale.py`, which works out the depth error from the floor. With the floor in clear view, only about half of its answers were within 5%, the worst was 39% off, and a low table always fooled it. Measuring the error once with a tape is simpler and better.
- **Found on the way:** a person walking past could leave a wall on the map that isn't there. Once, it hovered 3 minutes because it saw no way home. It now looks around again.
- **A crash into a person:** one flight, before these changes, set off again with a still person half a metre ahead, because the camera had missed them for 2 seconds. It now also waits for people it isn't sure about, and never flies forward into something close in the newest picture, whatever the map says.
- **All of it together** (drift, camera mistakes, 50% look-alike): 38 of 42 rooms, no crashes. Two of the others ended away from home and two didn't find it. Before this, drift with mistakes was 17 of 20.
- Still all in simulation. The numbers for how often a camera mixes things up are guesses until `visioncheck.py` is run on real photos.

## 2026-12-24: Three newer agent files, not used

- **`rollout.py`** (tries 256 short flights in its head and picks the best) arrived on 1 of 30 trips and crashed on 3. The current planner arrived on all 30.
- **The longer `tracks.py`** did no better in full missions, 21 of 22 rooms, the same as the current one, with more than twice the code.
- **`autopilot.py`** joins everything in one loop, but one mission took 6 minutes to simulate and ran out of time. `practise()` already does this job. Its use of `locate.py` is worth coming back to.
- That trip test also showed a weak spot: when the position it was given wobbled by 15 cm, the current planner crashed on 3 of 30 trips. That test didn't include the new last-moment stop, so it needs running again with it.

## 2026-12-24: Fixing what the review found

A second chat reviewed seven of the agents' files by running them. No new features, only fixes.

- **The planner's "3 crashes in 30 trips" came from the test, not the planner.** The map given to it was exactly as big as the room, so the left and bottom outer walls fell off its edge, and it planned routes through a 45 cm gap beside them. `tests/test_planner.py` had the same mistake. With all the walls, and a position that wanders by up to 15 cm, 60 of 60 trips arrive, with and without `stop_short()`.
- With a position that is always wrong by the same amount, `stop_short()` leaves 3 of 60 trips stuck behind a corner. I tried sliding sideways after a second. That only saved 1 of the 3, so I left it out.
- **People were placed at their front.** Depth measures the front of a thing, so `to_map()` now adds half its width. The typical error for a person went from 0.24 m to 0.07 m, and for the backpack from 0.17 m to 0.02 m. Doors and other flat things stay where they are.
- **`visioncheck.py`** no longer crashes on a damaged `labels.json` or loses the new photo. It names the bad labels, and keeps a damaged file under another name.
- **The simulator** started the person inside a target in 8 of 200 rooms. They could never move, so the drone waited for them until the time ran out.

| Full missions: drift, camera mistakes, 50% look-alike | Before | After |
| --- | --- | --- |
| Rooms 9000 to 9023 | 22 of 24 | 21 of 24 |
| Rooms 9100 to 9139 | 37 of 40 | 38 of 40 |

- No crashes in any of them. So the positions are better, but the drone doesn't find things more often.
- Rooms 9000 to 9023 were flown before the simulator fix.
- **Still open:** it waits for ever if someone stands still right next to it. (Fixed below.)

## 2026-12-24: Going around someone who stands still

- The drone waited for anyone within 1 m, with no end. If they walked up and stayed, it hovered until its time ran out.
- Now, if they haven't moved more than half a metre in 5 seconds, it carries on and `planner.py` finds a way around them. If they move, it waits again. When following someone, it always waits.
- The route planner in `practise()` now also keeps away from people the camera isn't sure about yet.

| Someone walks up and stands still, 16 rooms | Before | After |
| --- | --- | --- |
| Stuck waiting | 10 | 0 |
| Found the backpack and came back | 6 | 10 |

- While moving, it never came closer than 0.59 m to the middle of a person, in 96 flights. The old code's closest was 0.60 m. No crashes.
- In 80 normal missions, 71 worked against 74 before. 7 rooms only worked with the old code and 4 only with the new, so that's probably chance. (Over 176 flights each, it was 157 with the change and 158 without.)
- **Found on the way:** three of the failed rooms had nothing to do with people. In two, the drone's own position jumped by 1.5 to 2.5 m, which is fixed below. In the third it saw no way home for 3 minutes.

## 2026-12-24: The position crept while hovering

- In two failed rooms the drone thought it was 1.5 to 2.5 m from where it really was. It wasn't a sudden jump. While it hovered, `scanmatch.py` moved its position 1 or 2 cm along a wall in every picture, and that added up.
- It used the whole of every correction, so small mistakes built up and one bad match could turn it by 10 degrees at once. Drift is slow, so it now uses a tenth of each correction.

| 32 recorded flights, position error | No correction | Before | After |
| --- | --- | --- | --- |
| Average | 0.22 m | 0.32 m | 0.13 m |
| Flights that were ever over 1 m off | 4 | 6 | 0 |

- So on these flights the old matching was worse than none. Four of them were rooms I picked because they had failed.
- With drift three times faster, it averages 0.40 m, against 0.49 m before and 0.66 m with no correction.
- The matching itself takes about 5 ms a picture instead of 18.
- Full missions in 48 new rooms, flown with and without the change that goes around people: 87 of 96 worked, against 84 before. No crashes. That gap could be chance.
- I chose the tenth on the same 32 flights, but anything from 0.05 to 0.3 did about as well.

## 2026-12-25: Finding things faster

- In half of 40 test rooms the drone took over 77 seconds to find the backpack, and in some 4 or 5 minutes. Often it had already seen it early on.
- **It forgot too easily.** If the camera missed the backpack for 1.5 seconds, it forgot the place and went exploring, however sure it had been. The camera misses 1 look in 4, so that happened a lot. Now it takes 5 seconds if it was sure.
- **It flew too close to check.** Within about 1.3 m, something on the floor is below the picture. If it wasn't sure by then, it couldn't see it any more and left. Now it stops 2 m away until it knows.
- **It kept the newest place, not the best one.** One odd sighting across the room could replace a place it had seen ten times. Two looks that agree are now enough to go and check a place.
- **It won't accept a spot it just looked at and saw nothing.** Something half hidden behind a chair can look closer than it is.
- `distance_to()` in `tracks.py` measures half-hidden things from the part that shows.

Holding on to things made it pick the wrong one in 3 of 34 rooms at first, against 0 before. That was mostly the simulator:

- It reported things hidden behind other things, and things too close to be in the picture. Now at least 30% has to show.
- Its boxes didn't match the shapes it drew, so part of a suitcase could be measured as the backpack behind it.
- The person could start right on top of the drone, which counted as a crash.

| Full missions in 80 new rooms, same simulator | Before | After |
| --- | --- | --- |
| Found it and came back | 74 | 79 |
| Average search | 91 s | 51 s |
| Searches over 150 s | 16 | 4 |
| Picked the wrong thing | 1 | 1 |
| Crashes | 0 | 0 |

- The simulator changed, so don't compare these with older tables.
- 5 rooms more out of 80 could partly be chance. The shorter searches aren't: they go down in both halves of the rooms.
- **No way home:** the earlier position fix also cured the room where it saw no way back. It got home in 45 of 45 rooms.
- **Still open:** room 9767, where it picks something 4 m from the backpack.

## 2026-12-25: Picking the wrong thing

- In room 9767 the camera called the suitcase a suitcase twice, then a red backpack 13 times out of 14. The drone threw the first two looks away, because it only started counting once something had been called the target. Now they count.
- If the target and something else are seen side by side in one picture, they're two things. So a backpack beside a chair it saw first is still found.
- **Imagined sightings** all land on the same spot when it's right in front of a wall, and added up. It can't see small things on the floor within 1 m, so those looks no longer count. Doors, furniture and people still do.
- **One look could be enough.** With nothing recorded about a place, it said "found" straight away. Now it always has to be sure first.
- **Simulator:** the top of the pretend camera's boxes was up to 15 pixels too low, so a strip of suitcase could be measured as the backpack behind it.

Wrong picks are too rare to judge from flights, so I tested the deciding part alone, with 1,500 made-up searches of each kind:

| Quick trials | Before | After |
| --- | --- | --- |
| Picked wrong, with a look-alike called the wrong name half the time | 0.8% | 0.3% |
| Picked something imagined on a near wall | 1.3% | 0% |
| Found a real backpack | 99.7% | 99.7% |
| Found a backpack beside a chair | 97.7% | 99.1% |

- Full missions in 80 new rooms, same simulator: 74 worked against 73, and 2 picked wrong against 3. That's no real difference. No crashes, and searches take as long as before.
- **Still open:** room 10032, where the camera is wrong 10 times out of 11, and room 10014, where the backpack is so close that only its top shows and the floor behind it gets measured.
