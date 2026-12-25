"""Object tracking and prediction for 2-D map coordinates."""

import math
import sys

import cv2
import numpy as np


CAMERA_WIDTH = 960
CAMERA_HEIGHT = 720
CAMERA_FOV_DEGREES = 70.0
FOCAL_LENGTH = 686.0
MAX_MATCH_DISTANCE = 3.0
MATCH_SIGMAS = 3.5  # how surprising a position can be and still be the same thing
MEASUREMENT_SPREAD = 0.15  # metres
SPEED_CHANGE = 0.1  # how quickly things are expected to change speed
TRACK_LIFETIME = 1.5
ENOUGH_LEFT = 0.2  # least of a box, next to its middle, to measure a distance from
MOST_DEPTH = 0.3  # metres from a thing's front to its middle, at most
FLAT = {"door", "doorway", "window", "picture", "poster", "mirror", "tv", "television"}
UNPROVEN_LOOKS = 4  # drop a new, unproven track after this many looks without seeing it


def distance_to(box, depth, others=()):
    """Middle distance to the thing in a box, or None. others are the picture's other boxes.

    When something stands partly behind something else, their boxes overlap, and the overlap
    shows the one in front. So this uses the part that's in this box alone, if there's enough.
    """
    left, top, width, height = (int(value) for value in box)
    whole = np.zeros(depth.shape, bool)
    whole[max(0, top):top + height, max(0, left):left + width] = True
    middle = np.zeros(depth.shape, bool)  # the edges of a box are often background
    middle[max(0, top + height // 4):max(0, top + 3 * height // 4 + 1),
           max(0, left + width // 3):max(0, left + 2 * width // 3 + 1)] = True
    alone = np.ones(depth.shape, bool)
    for x, y, wide, tall in others:
        alone[max(0, int(y)):max(0, int(y + tall)), max(0, int(x)):max(0, int(x + wide))] = False
    for part in (middle & alone, whole & alone, middle):
        values = depth[part]
        values = values[np.isfinite(values)]
        if values.size and values.size >= ENOUGH_LEFT * middle.sum():
            return float(np.median(values))
    return None


def to_map(box, distance, pose, name=""):
    """Convert a pixel box and straight-ahead distance to the map point of a thing's middle.

    The distance is to its front. Most things are about as deep as they are wide, so the
    middle is half a width further on. Flat things, and ones cut off by the edge of the
    picture, stay at their front.
    """
    try:
        left, width = float(box[0]), float(box[2])
        cx = left + width / 2.0
        ahead = float(distance)
        px = float(pose[0])
        py = float(pose[1])
        heading = float(pose[3])
    except (IndexError, TypeError, ValueError):
        return (float("nan"), float("nan"))

    values = (cx, ahead, px, py, heading)
    if not all(np.isfinite(value) for value in values) or ahead <= 0:
        return (float("nan"), float("nan"))

    if (left > 0 and left + width < CAMERA_WIDTH
            and not FLAT.intersection(str(name).lower().split())):
        ahead += min(MOST_DEPTH, max(0.0, width * ahead / FOCAL_LENGTH / 2.0))
    right = (cx - CAMERA_WIDTH / 2.0) / FOCAL_LENGTH * ahead
    angle = math.radians(heading)

    # Rotate the camera-relative (right, ahead) vector into the map frame.
    map_x = px + math.sin(angle) * ahead + math.cos(angle) * right
    map_y = py + math.cos(angle) * ahead - math.sin(angle) * right
    return (float(map_x), float(map_y))


def motion(seconds):
    """Constant-velocity step, and the doubt it adds.

    Position moves by speed x time. People speed up and turn, so the longer the
    step, the less sure the position and speed become.
    """
    t = seconds
    step = np.array([[1, 0, t, 0], [0, 1, 0, t], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
    doubt = SPEED_CHANGE * np.array([
        [t ** 3 / 3, 0, t ** 2 / 2, 0], [0, t ** 3 / 3, 0, t ** 2 / 2],
        [t ** 2 / 2, 0, t, 0], [0, t ** 2 / 2, 0, t],
    ])
    return step, doubt


class Track:
    """One tracked object and its four-state constant-velocity Kalman filter."""

    def __init__(self, track_id, name, position, now):
        self.id = int(track_id)
        self.number = self.id
        self.name = str(name)
        self.match_count = 0
        self.missed = 0  # looks in a row without seeing it
        self.confirmed = False
        self.first_seen = float(now)
        self.last_seen = float(now)

        x, y = float(position[0]), float(position[1])
        self.state = np.array([x, y, 0.0, 0.0], dtype=float)
        self.covariance = np.diag([MEASUREMENT_SPREAD ** 2] * 2 + [1.0, 1.0])
        self.score = 0.0

    @property
    def position(self):
        return (float(self.state[0]), float(self.state[1]))

    @position.setter
    def position(self, value):
        self.state[0] = float(value[0])
        self.state[1] = float(value[1])

    @property
    def velocity(self):
        return (float(self.state[2]), float(self.state[3]))

    @velocity.setter
    def velocity(self, value):
        self.state[2] = float(value[0])
        self.state[3] = float(value[1])

    @property
    def uncertainty(self):
        # One scalar metre value: the RMS of x/y covariance standard deviations.
        sx = math.sqrt(max(0.0, float(self.covariance[0, 0])))
        sy = math.sqrt(max(0.0, float(self.covariance[1, 1])))
        return float(math.sqrt((sx * sx + sy * sy) / 2.0))

    @uncertainty.setter
    def uncertainty(self, value):
        value = max(0.0, float(value))
        self.covariance[0, 0] = value * value
        self.covariance[1, 1] = value * value

    @property
    def covariance_matrix(self):
        return self.covariance


def predict(track, seconds):
    """Return predicted (x, y) position and scalar uncertainty."""
    try:
        dt = float(seconds)
    except (TypeError, ValueError):
        dt = 0.0
    if not math.isfinite(dt) or dt < 0:
        dt = 0.0

    step, doubt = motion(dt)
    position = (step @ track.state)[:2]
    covariance = step @ track.covariance @ step.T + doubt
    sx = math.sqrt(max(0.0, float(covariance[0, 0])))
    sy = math.sqrt(max(0.0, float(covariance[1, 1])))
    uncertainty = float(math.sqrt((sx * sx + sy * sy) / 2.0))
    return ((float(position[0]), float(position[1])), uncertainty)


def time_to_closest(track, pose, drone_velocity):
    """Return (seconds to closest approach, closest distance in metres)."""
    if pose is None or len(pose) < 2:
        return (0.0, float("nan"))

    try:
        relative = np.array([
            float(track.state[0]) - float(pose[0]),
            float(track.state[1]) - float(pose[1]),
        ], dtype=float)
        velocity = np.array([
            float(track.state[2]) - float(drone_velocity[0]),
            float(track.state[3]) - float(drone_velocity[1]),
        ], dtype=float)
    except (IndexError, TypeError, ValueError):
        return (0.0, float("nan"))

    if not np.all(np.isfinite(relative)) or not np.all(np.isfinite(velocity)):
        return (0.0, float("nan"))

    speed_squared = float(velocity @ velocity)
    if speed_squared < 1e-12:
        return (0.0, float(np.linalg.norm(relative)))

    # Project the relative position backwards along relative velocity.
    closest_time = max(0.0, -float(relative @ velocity) / speed_squared)
    closest_position = relative + velocity * closest_time
    return (float(closest_time), float(np.linalg.norm(closest_position)))


IMPOSSIBLE = 1e6


def _best_assignment(track_count, detection_count, costs):
    """Hungarian method: the pairs with the lowest total cost.

    Taking the closest pair first can force a bad match for someone else. This adds
    tracks one at a time, and lets earlier ones swap if the total gets better.
    """
    if track_count == 0 or detection_count == 0:
        return []
    table = np.where(np.isfinite(costs), costs, IMPOSSIBLE).astype(float)
    flipped = track_count > detection_count
    if flipped:
        table = table.T
    rows, columns = table.shape
    row_price, column_price = np.zeros(rows + 1), np.zeros(columns + 1)
    owner = np.zeros(columns + 1, dtype=int)  # which row has each column, 0 for none
    for row in range(1, rows + 1):
        owner[0], here = row, 0
        cheapest = np.full(columns + 1, np.inf)
        came_from = np.zeros(columns + 1, dtype=int)
        done = np.zeros(columns + 1, dtype=bool)
        while owner[here] != 0:
            done[here] = True
            current = owner[here]
            slack = table[current - 1] - row_price[current] - column_price[1:]
            better = ~done[1:] & (slack < cheapest[1:])
            cheapest[1:][better] = slack[better]
            came_from[1:][better] = here
            following = int(np.argmin(np.where(done, np.inf, cheapest)[1:])) + 1
            change = cheapest[following]
            row_price[owner[done]] += change
            column_price[done] -= change
            cheapest[~done] -= change
            here = following
        while here:  # walk back, moving each column to its new owner
            owner[here] = owner[came_from[here]]
            here = came_from[here]
    pairs = [(owner[c] - 1, c - 1) for c in range(1, columns + 1) if owner[c]]
    if flipped:
        pairs = [(b, a) for a, b in pairs]
    return sorted((int(a), int(b)) for a, b in pairs if np.isfinite(costs[a][b]))


class Tracker:
    """Match map detections to tracks and maintain Kalman filters."""

    def __init__(self, max_match_distance=MAX_MATCH_DISTANCE,
                 track_lifetime=TRACK_LIFETIME):
        self.max_match_distance = float(max_match_distance)
        self.track_lifetime = float(track_lifetime)
        self.tracks = []
        self._next_id = 1
        self._last_update = None

    def _predict_tracks(self, dt):
        if dt <= 0:
            return
        for track in self.tracks:
            step, doubt = motion(dt)
            track.state = step @ track.state
            track.covariance = step @ track.covariance @ step.T + doubt

    def update(self, detections, now):
        try:
            now = float(now)
        except (TypeError, ValueError):
            now = float("nan")

        if not math.isfinite(now):
            now = None

        if now is None:
            return list(self.tracks)
        if (self._last_update is not None
                and math.isfinite(self._last_update)
                and now < self._last_update):
            return list(self.tracks)

        if now is not None:
            dt = 0.0
            if (self._last_update is not None
                    and math.isfinite(self._last_update)
                    and now >= self._last_update):
                dt = now - self._last_update
            self._predict_tracks(dt)
            if (self._last_update is None
                    or not math.isfinite(self._last_update)
                    or now >= self._last_update):
                self._last_update = now

            kept = []
            for track in self.tracks:
                if now >= track.last_seen - 1e-12:
                    age = now - track.last_seen
                    unproven = not track.confirmed and track.missed >= UNPROVEN_LOOKS
                    if math.isfinite(age) and age <= self.track_lifetime and not unproven:
                        kept.append(track)
            self.tracks = kept

        clean_detections = []
        if detections is not None:
            for detection in detections:
                try:
                    name = str(detection[0])
                    position = np.asarray(detection[1], dtype=float)
                    score = float(detection[2]) if len(detection) > 2 else 0.0
                except (IndexError, TypeError, ValueError):
                    continue
                if (position.shape == (2,) and
                        np.all(np.isfinite(position))):
                    clean_detections.append((name, position, score))

        costs = []
        eligible_tracks = []
        for track_index, track in enumerate(self.tracks):
            row = []
            eligible_tracks.append(track_index)
            for detection in clean_detections:
                if track.name != detection[0]:
                    row.append(np.inf)
                    continue
                # Judge the distance against how unsure the track is: 1 metre off is
                # normal after a long gap, but not a tenth of a second later.
                off = detection[1] - track.state[:2]
                spread = track.covariance[:2, :2] + np.eye(2) * MEASUREMENT_SPREAD ** 2
                surprise = float(off @ np.linalg.solve(spread, off))
                possible = (surprise <= MATCH_SIGMAS ** 2
                            and np.linalg.norm(off) <= self.max_match_distance)
                row.append(surprise + math.log(np.linalg.det(spread)) if possible
                           else np.inf)
            costs.append(row)

        assignments = []
        if costs:
            assignments = _best_assignment(
                len(self.tracks), len(clean_detections),
                costs
            )

        matched_track_indexes = set()
        matched_detection_indexes = set()
        for track_index, detection_index in assignments:
            if not np.isfinite(costs[track_index][detection_index]):
                continue
            track = self.tracks[track_index]
            name, position, score = clean_detections[detection_index]

            # Measurement update: measurement matrix extracts x and y.
            measurement = np.array([
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ], dtype=float)
            measurement_noise = np.eye(2) * MEASUREMENT_SPREAD ** 2
            innovation = position - measurement @ track.state
            innovation_covariance = (
                measurement @ track.covariance @ measurement.T
                + measurement_noise
            )
            gain = (
                track.covariance @ measurement.T
                @ np.linalg.inv(innovation_covariance)
            )
            track.state = track.state + gain @ innovation
            track.covariance = (
                np.eye(4) - gain @ measurement
            ) @ track.covariance

            track.match_count += 1
            track.missed = -1  # counted up to 0 below
            track.confirmed = track.match_count >= 3
            track.score = score
            if now is not None:
                track.last_seen = now
            matched_track_indexes.add(track_index)
            matched_detection_indexes.add(detection_index)

        for track in self.tracks:
            track.missed += 1

        for detection_index, detection in enumerate(clean_detections):
            if detection_index in matched_detection_indexes:
                continue
            name, position, score = detection
            if now is None:
                first_seen = 0.0
            else:
                first_seen = now
            track = Track(self._next_id, name, position, first_seen)
            track.score = score
            self.tracks.append(track)
            self._next_id += 1

        if now is not None:
            self.tracks = [
                track for track in self.tracks
                if now - track.last_seen <= self.track_lifetime
            ]
        return list(self.tracks)


def _demo():
    print("Tracks demo: closing window or pressing q ends the animation.")
    tracker = Tracker()
    trails = {}
    rng = np.random.default_rng(7)
    pose = (0.0, 0.0, 0.0, 0.0)

    for frame_number in range(220):
        now = frame_number * 0.1
        detections = []

        if frame_number < 180:
            x1 = -3.0 + frame_number * 0.05
            y1 = 2.0 + frame_number * 0.03
            detections.append(("person", (x1, y1), 0.95))

        if frame_number >= 20:
            x2 = 3.0 - max(0, frame_number - 20) * 0.05
            y2 = 2.5 + max(0, frame_number - 20) * 0.01
            detections.append(("person", (x2, y2), 0.92))

        detections = [
            (name, (position[0] + rng.normal(0, 0.015),
                     position[1] + rng.normal(0, 0.015)), score)
            for name, position, score in detections
        ]
        if 85 <= frame_number <= 89:
            detections = detections[:1]
        if frame_number == 130:
            detections.append(("person", (0.0, 5.0), 0.3))

        active = tracker.update(detections, now)
        canvas = np.zeros((720, 960, 3), dtype=np.uint8)
        canvas[:] = (18, 18, 18)
        scale = 55.0
        center = np.array([480.0, 620.0])

        for track in active:
            point = center + np.array([track.position[0] * scale,
                                       -track.position[1] * scale])
            trails.setdefault(track.id, []).append(point.copy())
            trails[track.id] = trails[track.id][-40:]
            trail = np.array(trails[track.id], dtype=np.int32)
            if len(trail) > 1:
                cv2.polylines(canvas, [trail], False, (80, 80, 80), 2)

            color = (0, 230, 120) if track.confirmed else (0, 180, 255)
            cv2.circle(canvas, tuple(np.rint(point).astype(int)), 7,
                       color, -1)
            cv2.putText(canvas, str(track.id),
                        (int(point[0]) + 9, int(point[1]) - 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            future, _ = predict(track, 2.0)
            future_point = center + np.array([future[0] * scale,
                                              -future[1] * scale])
            cv2.arrowedLine(
                canvas,
                tuple(np.rint(point).astype(int)),
                tuple(np.rint(future_point).astype(int)),
                (80, 160, 255),
                2,
                tipLength=0.12,
            )

        cv2.imshow("Object tracks", canvas)
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()


def main():
    _demo()
    return 0


if __name__ == "__main__":
    sys.exit(main())
