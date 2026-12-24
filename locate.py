"""Works out where the drone is, and how wrong that could be, without GPS.

The Tello only reports a rough speed, its heading and its height. Adding those up drifts,
so this also tracks its own doubt and accepts corrections from things seen in known places.

What djitellopy 2.5.0 shows about the readings: yaw is in degrees, h and tof in cm, and
baro in metres above sea level (get_barometer() multiplies by 100). It calls the speeds
cm/s, but owners often report dm/s, and it doesn't say which way each axis points.
Check the settings below on the real drone before trusting any of this.
"""

import math

import cv2
import numpy as np

SPEED_UNIT = 0.1  # metres per second for each 1 in vgx and vgy
FORWARD_KEY, FORWARD_SIGN = "vgx", 1.0
RIGHT_KEY, RIGHT_SIGN = "vgy", 1.0
YAW_SIGN = 1.0  # 1 if turning right makes yaw go up

SPEED_NOISE = 0.08  # m/s, mostly from rounding
YAW_NOISE = 1.0  # degrees
HEIGHT_NOISE = 0.05  # metres
LANDMARK_NOISE = 0.15  # metres
LOST_METRES = 0.5
LOST_SECONDS = 0.5
JUMP_METRES = 0.25  # a bigger step in tof means the floor changed, not the drone
SURPRISE = 3.5  # ignore landmarks this many spreads away from possible

# What it keeps track of. The last three are how wrong the sensors themselves are:
# without them it would be far too sure of itself after a minute.
X, Y, HEIGHT, HEADING, RIGHT, FORWARD, YAW_OFF, RIGHT_OFF, FORWARD_OFF = range(9)


def _wrap(degrees):
    return (degrees + 180.0) % 360.0 - 180.0


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _point(value):
    if isinstance(value, (tuple, list, np.ndarray)) and len(value) >= 2:
        x, y = _number(value[0]), _number(value[1])
        if x is not None and y is not None:
            return np.array([x, y])
    return None


class Locator:
    """An extended Kalman filter: guess where it moved, then correct with each reading."""

    def __init__(self, start=(0.0, 0.0, 0.0, 0.0)):
        self.state = np.zeros(9)
        self.state[:4] = start
        # How unsure each one is at the start, as variances (spread squared).
        self.doubt = np.diag([0.02, 0.02, 0.05, 1.0, 0.05, 0.05, 1.0, 0.03, 0.03]) ** 2
        self._now = self._last_reading = None
        self._yaw_start = None
        self._start_heading = float(start[3])
        self._baro_offset = self._tof_offset = self._last_tof = None

    @property
    def pose(self):
        x, y, height, heading = (float(v) for v in self.state[:4])
        return x, y, height, heading % 360.0

    @property
    def pose_error(self):
        """Metres. The true position should be inside this about 95% of the time."""
        widest = np.linalg.eigvalsh(self.doubt[:2, :2])[-1]
        return float(2.45 * math.sqrt(max(widest, 0.0)))

    def is_lost(self, now=None):
        now = self._now if now is None else now
        return (self._last_reading is None or self.pose_error > LOST_METRES
                or now - self._last_reading > LOST_SECONDS)

    def _move(self, seconds):
        """Predict: carry on at the same speed, and become a little less sure."""
        angle = math.radians(self.state[HEADING])
        sin, cos = math.sin(angle), math.cos(angle)
        right, forward = self.state[RIGHT], self.state[FORWARD]
        self.state[X] += (cos * right + sin * forward) * seconds
        self.state[Y] += (cos * forward - sin * right) * seconds

        # How a small error in each value spreads to the position.
        spread = np.eye(9)
        spread[X, RIGHT], spread[X, FORWARD] = cos * seconds, sin * seconds
        spread[Y, RIGHT], spread[Y, FORWARD] = -sin * seconds, cos * seconds
        per_degree = math.radians(1) * seconds
        spread[X, HEADING] = (cos * forward - sin * right) * per_degree
        spread[Y, HEADING] = -(sin * forward + cos * right) * per_degree
        # Speed and heading can change between readings; sensor errors creep slowly.
        added = np.array([1e-5, 1e-5, 0.05, 400.0, 1.0, 1.0, 0.03, 2e-5, 2e-5]) * seconds
        self.doubt = spread @ self.doubt @ spread.T + np.diag(added)

    def _correct(self, which, error, noise, limit=None):
        """Pull the state towards a reading, more strongly the less sure it was."""
        look = np.zeros(9)
        look[list(which)] = 1.0
        total = float(look @ self.doubt @ look) + noise ** 2
        if limit is not None and error ** 2 > limit ** 2 * total:
            return False
        gain = self.doubt @ look / total
        self.state += gain * error
        self.doubt -= np.outer(gain, look @ self.doubt)
        self.doubt = (self.doubt + self.doubt.T) / 2
        return True

    def update(self, reading, now):
        """reading looks like djitellopy's get_current_state(). Late ones are ignored."""
        now = _number(now)
        if now is None or (self._now is not None and now <= self._now):
            return self.pose
        if self._now is not None:
            self._move(min(now - self._now, 5.0))
        self._now = now
        reading = reading if isinstance(reading, dict) else {}
        value = {key: _number(reading.get(key))
                 for key in ("yaw", FORWARD_KEY, RIGHT_KEY, "h", "tof", "baro")}

        yaw = value["yaw"]
        if yaw is not None and abs(yaw) <= 360:
            if self._yaw_start is None:
                self._yaw_start = yaw
            seen = self._start_heading + YAW_SIGN * (yaw - self._yaw_start)
            self._correct((HEADING, YAW_OFF),
                          _wrap(seen - self.state[HEADING] - self.state[YAW_OFF]), YAW_NOISE)
            self._last_reading = now
        for key, sign, speed, off in ((FORWARD_KEY, FORWARD_SIGN, FORWARD, FORWARD_OFF),
                                      (RIGHT_KEY, RIGHT_SIGN, RIGHT, RIGHT_OFF)):
            if value[key] is not None and abs(value[key] * SPEED_UNIT) <= 8:
                seen = sign * value[key] * SPEED_UNIT
                self._correct((speed, off), seen - self.state[speed] - self.state[off],
                              SPEED_NOISE)
        self._update_height(value["h"], value["tof"], value["baro"])
        return self.pose

    def _update_height(self, h, tof, baro):
        height = self.state[HEIGHT]
        if h is not None and -50 <= h <= 1000:
            self._correct((HEIGHT,), h / 100 - height, HEIGHT_NOISE, SURPRISE * 2)
        if baro is not None:
            if self._baro_offset is None:
                self._baro_offset = height - baro  # only changes in height are useful
            self._correct((HEIGHT,), baro + self._baro_offset - height, 0.3, SURPRISE)
        if tof is not None and 10 <= tof <= 800:  # it can't see closer than about 10 cm
            tof /= 100
            if self._last_tof is None or abs(tof - self._last_tof) > JUMP_METRES:
                self._tof_offset = self.state[HEIGHT] - tof  # over a table, or off it again
            else:
                self._correct((HEIGHT,), tof + self._tof_offset - self.state[HEIGHT],
                              HEIGHT_NOISE)
            self._last_tof = tof

    def correct(self, landmark_seen_at, landmark_known_at, now=None):
        """Something that never moves was seen in one place but is known to be in another.

        The landmark is right, so the drone must be off by the same amount. Returns False
        when the difference is too big to believe.
        """
        seen, known = _point(landmark_seen_at), _point(landmark_known_at)
        if seen is None or known is None:
            return False
        off = known - seen
        total = self.doubt[:2, :2] + np.eye(2) * LANDMARK_NOISE ** 2
        if off @ np.linalg.solve(total, off) > SURPRISE ** 2:
            return False
        before = self.state[:2].copy()
        self._correct((X,), off[0], LANDMARK_NOISE)
        # The first step can also move y, so take that into account.
        self._correct((Y,), off[1] - (self.state[Y] - before[1]), LANDMARK_NOISE)
        return True


def camera_turn(before, after, width_degrees=70.0):
    """Degrees the camera turned right between two pictures, or None if it can't tell.

    Turning right makes everything slide left by the same angle. Things also slide when
    the drone moves, so this is best while hovering. Locator doesn't use it yet.
    """
    pictures = []
    for picture in (before, after):
        if not isinstance(picture, np.ndarray) or picture.dtype != np.uint8 or picture.size == 0:
            return None
        pictures.append(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY) if picture.ndim == 3 else picture)
    if pictures[0].shape != pictures[1].shape:
        return None
    finder = cv2.ORB_create(800)
    (spots, marks), (new_spots, new_marks) = (finder.detectAndCompute(p, None) for p in pictures)
    if marks is None or new_marks is None:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(marks, new_marks)
    pairs = [pair for pair in pairs if pair.distance < 50]
    if len(pairs) < 20:
        return None
    height, width = pictures[0].shape
    focal = width / 2 / math.tan(math.radians(width_degrees / 2))
    old = np.array([spots[pair.queryIdx].pt for pair in pairs])
    new = np.array([new_spots[pair.trainIdx].pt for pair in pairs])
    old_angle = np.degrees(np.arctan((old[:, 0] - width / 2) / focal))
    new_angle = np.degrees(np.arctan((new[:, 0] - width / 2) / focal))
    turns = old_angle - new_angle
    middle = float(np.median(turns))
    agree = np.abs(turns - middle) < 1.0
    if agree.sum() < 15 or agree.mean() < 0.5:
        return None
    return float(turns[agree].mean())


def pretend_flight(seed, seconds=60.0, corrections=True, step=0.1):
    """Fly a made-up path with sensor errors. Returns true and guessed (x, y) and the error."""
    rng = np.random.default_rng(seed)
    locator = Locator()
    true = np.zeros(2)
    heading = yaw_off = right = forward = 0.0
    speed_off = rng.normal(0, 0.03, 2)
    marks = rng.uniform(-4, 4, (4, 2))
    rows = []
    for tick in range(int(seconds / step)):
        now = tick * step
        if tick % 30 == 0:
            want = rng.uniform(-0.4, 0.4), rng.uniform(-0.2, 0.5), rng.uniform(-60, 60)
        right += (want[0] - right) * 0.3
        forward += (want[1] - forward) * 0.3
        heading += want[2] * step
        yaw_off += rng.normal(0, 0.15 * math.sqrt(step))
        angle = math.radians(heading)
        true = true + step * np.array([math.cos(angle) * right + math.sin(angle) * forward,
                                       math.cos(angle) * forward - math.sin(angle) * right])
        noisy = np.array([right, forward]) + speed_off + rng.normal(0, 0.04, 2)
        locator.update({RIGHT_KEY: round(noisy[0] / SPEED_UNIT) / RIGHT_SIGN,
                        FORWARD_KEY: round(noisy[1] / SPEED_UNIT) / FORWARD_SIGN,
                        "yaw": YAW_SIGN * round(_wrap(heading + yaw_off + rng.normal(0, 0.5))),
                        "h": 100, "tof": 100 if tick % 200 < 150 else 40, "baro": 120.0}, now)
        if corrections and tick % 50 == 49:
            mark = marks[rng.integers(4)]
            guess = np.array(locator.pose[:2])
            # Seen from the guessed position, so it's wrong by as much as the guess is.
            locator.correct(guess + (mark - true) + rng.normal(0, 0.1, 2), mark, now)
        rows.append((*true, *locator.pose[:2], locator.pose_error))
    return np.array(rows)


def main():
    seed = 0
    while True:
        plain, fixed = pretend_flight(seed, corrections=False), pretend_flight(seed)
        middle = plain[:, :2].mean(axis=0)
        scale = 300 / max(2.0, np.abs(plain[:, :2] - middle).max())

        def spots(points):
            return np.int32((points - middle) * (scale, -scale) + (400, 350))

        for tick in range(0, len(plain), 3):
            canvas = np.full((700, 800, 3), 30, np.uint8)
            for points, colour in ((plain[:, :2], (230, 230, 230)), (plain[:, 2:4], (80, 80, 220)),
                                   (fixed[:, 2:4], (90, 200, 90))):
                cv2.polylines(canvas, [spots(points[:tick + 1])], False, colour, 2, cv2.LINE_AA)
            for rows, colour in ((plain, (80, 80, 220)), (fixed, (90, 200, 90))):
                centre = tuple(int(v) for v in spots(rows[tick, 2:4]))
                cv2.circle(canvas, centre, int(rows[tick, 4] * scale), colour, 1, cv2.LINE_AA)
            for line, (words, colour) in enumerate((("True path", (230, 230, 230)),
                                                    ("Sensors only", (80, 80, 220)),
                                                    ("With landmarks", (90, 200, 90)))):
                cv2.putText(canvas, words, (20, 35 + 28 * line), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                            colour, 1, cv2.LINE_AA)
            cv2.imshow("Where am I?", canvas)
            if cv2.waitKey(20) & 0xFF == ord("q"):
                cv2.destroyAllWindows()
                return
        seed += 1


if __name__ == "__main__":
    main()
