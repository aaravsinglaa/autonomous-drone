"""A clean 3D view of what the drone knows: walls, things, people and its planned path.

draw(scene) takes the scene dictionary from DESIGN.md. Any part of it can be missing.
Everything is drawn with numpy and OpenCV, from the furthest thing to the nearest.
"""

import argparse
import functools
import math

import cv2
import numpy as np

BACKGROUND = np.array((40, 38, 37))  # colours are blue, green, red
FREE, UNKNOWN, LINES = (74, 71, 69), (46, 44, 43), (92, 88, 86)
WALL, THING, PERSON = (150, 146, 143), (176, 172, 168), (205, 202, 200)
BLUE = (235, 150, 60)
TEXT, FAINT = (232, 230, 228), (150, 146, 143)
LIGHT = np.array((-0.35, -0.5, 0.79))  # where light comes from

NEAR = 0.15  # metres; anything closer to the camera is cut off
FLOOR_METRES, FLOOR_DETAIL = 24.0, 28  # size of the floor picture, and pixels per metre
WALL_HEIGHT = 1.1  # lower than real walls, so you can see over them
FADE_SECONDS = 0.5  # new things fade in, and lost ones fade out
OLD_SECONDS = 1.0
GLIDE = 8.0  # higher follows changes faster


def _number(value, default=None):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return value if math.isfinite(value) else default


def _points(values):
    points = []
    for value in values if isinstance(values, (list, tuple, np.ndarray)) else ():
        if isinstance(value, (list, tuple, np.ndarray)) and len(value) >= 2:
            x, y = _number(value[0]), _number(value[1])
            if x is not None and y is not None:
                points.append((x, y))
    return points


def _turn(change):
    return (change + 180.0) % 360.0 - 180.0


# --- shapes. Each is a list of (corners, colour), with corners anticlockwise from outside.
def box(size, bottom=0.0, colour=THING, at=(0.0, 0.0), top_scale=1.0):
    """at and size are (right, ahead) of the thing's middle, in metres."""
    w, d, h = (v / 2 for v in size)
    low = [(-w, -d), (w, -d), (w, d), (-w, d)]
    base = np.array([(at[0] + x, at[1] + y, bottom) for x, y in low])
    top = np.array([(at[0] + x * top_scale, at[1] + y * top_scale, bottom + 2 * h)
                    for x, y in low])
    faces = [(top, colour), (base[::-1], colour)]
    for i in range(4):
        j = (i + 1) % 4
        faces.append((np.array([base[i], base[j], top[j], top[i]]), colour))
    return faces


def tube(start, end, radius, end_radius=None, colour=THING, sides=12):
    start, end = np.array(start, float), np.array(end, float)
    end_radius = radius if end_radius is None else end_radius
    along = (end - start) / max(np.linalg.norm(end - start), 1e-6)
    side = np.cross(along, (0.0, 0.0, 1.0) if abs(along[2]) < 0.9 else (1.0, 0.0, 0.0))
    side /= np.linalg.norm(side)
    other = np.cross(along, side)
    ring = [math.cos(a) * side + math.sin(a) * other
            for a in np.linspace(0, 2 * math.pi, sides, endpoint=False)]
    first = np.array([start + r * radius for r in ring])
    last = np.array([end + r * end_radius for r in ring])
    faces = [(first[::-1], colour), (last, colour)]
    for i in range(sides):
        j = (i + 1) % sides
        faces.append((np.array([first[i], first[j], last[j], last[i]]), colour))
    return faces


def ball(middle, radius, colour=THING, stretch=(1.0, 1.0, 1.0), sides=12, rings=7):
    middle, stretch = np.array(middle, float), np.array(stretch)

    def spot(ring, side):
        up, round_ = math.pi * ring / rings, 2 * math.pi * side / sides
        return middle + radius * stretch * (math.sin(up) * math.cos(round_),
                                            math.sin(up) * math.sin(round_), math.cos(up))

    faces = []
    for ring in range(rings):
        for side in range(sides):
            corners = [spot(ring, side), spot(ring + 1, side), spot(ring + 1, side + 1),
                       spot(ring, side + 1)]
            if ring == 0:
                corners = corners[:3]
            elif ring == rings - 1:
                corners = [corners[0], corners[1], corners[3]]
            faces.append((np.array(corners), colour))
    return faces


def person(step=0.0):
    swing = 0.28 * math.sin(step)
    faces = []
    for side in (-1, 1):
        x, move = 0.1 * side, swing * side
        faces += tube((x, 0, 0.88), (x, move * 0.5, 0.46), 0.085, 0.07, PERSON, 8)
        faces += tube((x, move * 0.5, 0.46), (x, move, 0.04), 0.07, 0.05, PERSON, 8)
        arm = 0.25 * side
        faces += tube((arm, 0, 1.38), (arm * 1.12, -move * 0.7, 0.88), 0.055, 0.045, PERSON, 8)
    faces += tube((0, 0, 0.84), (0, 0, 1.42), 0.17, 0.21, PERSON)
    faces += ball((0, 0, 1.42), 0.21, PERSON, (1.0, 0.8, 0.45))
    return faces + ball((0, 0, 1.66), 0.125, PERSON, (0.9, 1.0, 1.15))


def car(_step=0.0):
    dark, glass = (70, 68, 66), (118, 112, 106)
    faces = box((1.8, 4.4, 0.62), 0.32, THING, top_scale=0.96)
    faces += box((1.6, 2.5, 0.55), 0.94, glass, (0, -0.2), 0.78)
    for x in (-0.82, 0.82):
        for y in (-1.35, 1.35):
            wheel = tube((x - 0.12, y, 0.33), (x + 0.12, y, 0.33), 0.33, None, dark, 14)
            del wheel[0 if x > 0 else 1]  # the inside is never seen
            faces += wheel
    return faces


def dog(step=0.0):
    swing = 0.1 * math.sin(step * 2)
    faces = tube((0, -0.3, 0.46), (0, 0.24, 0.5), 0.12, 0.14) + ball((0, 0.24, 0.5), 0.14)
    faces += tube((0, 0.26, 0.54), (0, 0.42, 0.7), 0.08, 0.07) + ball((0, 0.46, 0.74), 0.1)
    faces += tube((0, 0.5, 0.72), (0, 0.64, 0.69), 0.055, 0.04)
    faces += tube((0, -0.3, 0.52), (0, -0.52, 0.72), 0.03, 0.02, sides=6)
    for x in (-0.08, 0.08):
        for y, way in ((-0.24, 1), (0.2, -1)):
            move = swing * way * (1 if x > 0 else -1)
            faces += tube((x, y, 0.42), (x, y + move, 0.0), 0.04, 0.03, sides=6)
    return faces


def chair(_step=0.0):
    faces = box((0.46, 0.46, 0.06), 0.44) + box((0.46, 0.05, 0.5), 0.5, THING, (0, -0.2))
    for x in (-0.19, 0.19):
        for y in (-0.19, 0.19):
            faces += box((0.045, 0.045, 0.44), 0.0, THING, (x, y))
    return faces


def table(_step=0.0):
    faces = box((1.3, 0.8, 0.05), 0.7)
    for x in (-0.58, 0.58):
        for y in (-0.33, 0.33):
            faces += box((0.06, 0.06, 0.7), 0.0, THING, (x, y))
    return faces


def backpack(_step=0.0):
    faces = box((0.34, 0.2, 0.4), 0.0, THING, top_scale=0.86) + ball((0, 0, 0.4), 0.145, THING,
                                                                  (1.0, 0.6, 0.45))
    return faces + box((0.24, 0.08, 0.2), 0.05, THING, (0, 0.13), 0.9)


def bottle(_step=0.0):
    return (tube((0, 0, 0), (0, 0, 0.18), 0.04) + tube((0, 0, 0.18), (0, 0, 0.23), 0.04, 0.015)
            + tube((0, 0, 0.23), (0, 0, 0.27), 0.017))


def bicycle(_step=0.0):
    faces = []
    for y in (-0.5, 0.5):
        rim = [(0, y + 0.33 * math.cos(a), 0.34 + 0.33 * math.sin(a))
               for a in np.linspace(0, 2 * math.pi, 17)]
        for a, b in zip(rim, rim[1:]):
            faces += tube(a, b, 0.02, sides=5)
    for a, b in (((0, -0.5, 0.34), (0, -0.15, 0.8)), ((0, -0.15, 0.75), (0, 0.38, 0.8)),
                 ((0, 0.5, 0.34), (0, 0.36, 0.95)), ((0, -0.05, 0.34), (0, 0.38, 0.8)),
                 ((0, -0.5, 0.34), (0, -0.05, 0.34)), ((-0.25, 0.36, 0.95), (0.25, 0.36, 0.95))):
        faces += tube(a, b, 0.022, sides=6)
    return faces + box((0.14, 0.25, 0.05), 0.82, THING, (0, -0.17))


def traffic_light(_step=0.0, lit=None):
    faces = tube((0, 0, 0), (0, 0, 2.4), 0.05) + box((0.3, 0.2, 0.86), 2.4, (88, 85, 83))
    for name, height, colour in (("red", 3.1, (70, 70, 225)), ("yellow", 2.83, (70, 200, 235)),
                                 ("green", 2.56, (110, 200, 90))):
        shown = colour if lit == name else (62, 60, 58)
        faces += ball((0, -0.1, height), 0.09, shown) + ball((0, 0.1, height), 0.09, shown)
    return faces


def stop_sign(_step=0.0):
    red = (80, 80, 205)
    return (tube((0, 0, 0), (0, 0, 2.1), 0.035)
            + tube((0, -0.02, 2.2), (0, 0.02, 2.2), 0.36, None, red, 8))


def drone_shape(spin=0.0):
    body, dark = (215, 212, 210), (105, 102, 100)
    faces = box((0.17, 0.26, 0.07), -0.035, body, top_scale=0.8)
    for x in (-1, 1):
        for y in (-1, 1):
            tip = (0.2 * x, 0.2 * y, 0.02)
            faces += tube((0.05 * x, 0.07 * y, 0.0), tip, 0.016, None, dark, 6)
            faces += tube((tip[0], tip[1], 0.0), (tip[0], tip[1], 0.05), 0.022, None, dark, 8)
            faces += tube((tip[0], tip[1], 0.05), (tip[0], tip[1], 0.055), 0.125, None, body, 16)
    return faces


SHAPES = {"person": person, "car": car, "truck": car, "dog": dog, "cat": dog, "chair": chair,
          "table": table, "dining table": table, "desk": table, "backpack": backpack,
          "suitcase": backpack, "bottle": bottle, "bicycle": bicycle, "stop sign": stop_sign,
          "traffic light": traffic_light}


def _shape_for(name):
    """The shape and whether it needs a label: "red backpack" is a backpack."""
    words = name.split()
    for start in range(len(words)):
        if " ".join(words[start:]) in SHAPES:
            return SHAPES[" ".join(words[start:])], False
    return _labelled, True


STEPS = 24  # pictures in one walking cycle


@functools.lru_cache(maxsize=512)
def _model(shape, phase, light=None):
    """Shapes are slow to build, so keep the ones already made."""
    step = 2 * math.pi * phase / STEPS
    return shape(step, light) if shape is traffic_light else shape(step)


def _labelled(_step=0.0):
    return box((0.4, 0.4, 0.4))


class View3D:
    def __init__(self, width=1280, height=720):
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        self.width, self.height = int(width), int(height)
        self.focal = self.width / 2 / math.tan(math.radians(32))
        self.mode = "follow"
        self.orbit = [0.0, 30.0]  # degrees round and above, for the free camera
        self._time = None
        self._pose = None
        self._tilt = [0.0, 0.0]
        self._things = {}
        self._walls_for = None
        self._walls = []
        pixels = int(FLOOR_METRES * FLOOR_DETAIL)
        across, down = np.meshgrid(*[(np.arange(pixels) - pixels / 2) / FLOOR_DETAIL] * 2)
        fade = np.clip((np.hypot(across, down) - 6.5) / 5.0, 0, 1)[..., None]
        self._near = np.repeat((255 * (1 - fade)).astype(np.uint8), 3, axis=2)
        self._far = (BACKGROUND * fade).astype(np.uint8)

    def set_camera(self, mode):
        if mode not in ("follow", "top", "free"):
            raise ValueError("camera mode must be follow, top or free")
        self.mode = mode

    def drag(self, right, down):
        """Move the free camera by this many pixels."""
        self.orbit[0] += right * 0.3
        self.orbit[1] = min(89.0, max(5.0, self.orbit[1] + down * 0.3))

    # --- camera ------------------------------------------------------------
    def _aim(self):
        x, y, height, heading = self._pose
        distance, above, down_at = 5.6, 24.0, 1.9
        if self.mode == "top":
            distance, above, down_at = 13.0, 89.9, 0.0
        elif self.mode == "free":
            heading += self.orbit[0]
            distance, above, down_at = 8.0, self.orbit[1], 0.0
        angle, up = math.radians(heading), math.radians(above)
        ahead = np.array((math.sin(angle), math.cos(angle), 0.0))
        look_at = np.array((x, y, min(height, 1.0))) + ahead * down_at
        self.eye = look_at + distance * (np.array((0, 0, math.sin(up))) - ahead * math.cos(up))
        forward = look_at - self.eye
        forward /= np.linalg.norm(forward)
        right = np.array((math.cos(angle), -math.sin(angle), 0.0))
        self.view = np.array((right, np.cross(forward, right), forward))  # right, down, forward

    def project(self, point):
        """(column, row, distance) of a point on the map, or None behind the camera."""
        x, y, depth = self.view @ (np.array(point, float) - self.eye)
        if depth < NEAR:
            return None
        return (self.width / 2 + self.focal * x / depth,
                self.height / 2 + self.focal * y / depth, depth)

    def _face(self, corners):
        """Corners in the picture, after cutting off anything too close, plus the distance."""
        points = (corners - self.eye) @ self.view.T
        if points[:, 2].min() < NEAR:
            kept = []
            for a, b in zip(points, np.roll(points, -1, axis=0)):
                if a[2] >= NEAR:
                    kept.append(a)
                if (a[2] >= NEAR) != (b[2] >= NEAR):
                    kept.append(a + (b - a) * (NEAR - a[2]) / (b[2] - a[2]))
            if len(kept) < 3:
                return None
            points = np.array(kept)
        spots = points[:, :2] / points[:, 2:] * self.focal + (self.width / 2, self.height / 2)
        return np.clip(spots, -20000, 20000), points[:, 2].mean()

    # --- drawing -----------------------------------------------------------
    def _solid(self, image, faces, opacity=1.0, tint=None):
        """Draw one shape: faces that point away are skipped, the rest go far to near."""
        ready = []
        # Work out every face's direction at once: it's much faster than one at a time.
        a, b, c = (np.array([corners[k] for corners, _ in faces]) for k in range(3))
        outward = np.cross(b - a, c - b)
        length = np.sqrt((outward ** 2).sum(axis=1))
        towards = ((outward * (a - self.eye)).sum(axis=1) < 0) & (length > 1e-9)
        bright = 0.62 + 0.42 * np.maximum(0, outward @ LIGHT / np.maximum(length, 1e-9))
        for index in np.flatnonzero(towards):
            corners, colour = faces[index]
            face = self._face(corners)
            if face is None:
                continue
            haze = min(1.0, max(0.0, (face[1] - 7.0) / 13.0))
            colour = np.array(colour if tint is None else tint) * bright[index]
            colour = colour * (1 - haze) + BACKGROUND * haze
            ready.append((face[1], face[0], tuple(np.minimum(colour, 255).tolist())))
        if not ready or opacity <= 0.02:
            return
        ready.sort(key=lambda item: -item[0])
        everything = np.concatenate([spots for _, spots, _ in ready])
        left, top = np.maximum(0, np.floor(everything.min(axis=0)) - 2).astype(int)
        right, bottom = np.minimum((self.width, self.height),
                                   np.ceil(everything.max(axis=0)) + 3).astype(int)
        if left >= right or top >= bottom:
            return
        area = image[top:bottom, left:right]
        canvas = area if opacity >= 0.98 else area.copy()
        for _, spots, colour in ready:
            corners = np.round((spots - (left, top)) * 16).astype(np.int32)
            cv2.fillConvexPoly(canvas, corners, colour, cv2.LINE_AA, 4)
        if canvas is not area:
            cv2.addWeighted(canvas, opacity, area, 1 - opacity, 0, dst=area)

    @staticmethod
    def _place(faces, x, y, heading=0.0, height=0.0, pitch=0.0, roll=0.0):
        angle = math.radians(heading)
        spin = np.array(((math.cos(angle), math.sin(angle), 0),
                         (-math.sin(angle), math.cos(angle), 0), (0, 0, 1)))
        p, r = math.radians(pitch), math.radians(roll)
        lean = (np.array(((1, 0, 0), (0, math.cos(p), math.sin(p)), (0, -math.sin(p), math.cos(p))))
                @ np.array(((math.cos(r), 0, math.sin(r)), (0, 1, 0), (-math.sin(r), 0, math.cos(r)))))
        turn = (spin @ lean).T
        return [(corners @ turn + (x, y, height), colour) for corners, colour in faces]

    def _grid(self, scene):
        cells, size = scene.get("cells"), _number(scene.get("cell_size"))
        origin = _points([scene.get("origin")])
        if not isinstance(cells, np.ndarray) or cells.ndim != 2 or not size or size <= 0 or not origin:
            return None
        return cells, origin[0], size

    def _floor(self, image, scene, things):
        """Paint a flat picture of the floor, then lay it down in perspective."""
        x, y = self._pose[:2]
        pixels = int(FLOOR_METRES * FLOOR_DETAIL)
        left, top = x - FLOOR_METRES / 2, y + FLOOR_METRES / 2
        floor = np.full((pixels, pixels, 3), UNKNOWN, np.uint8)

        def spot(px, py):
            return ((px - left) * FLOOR_DETAIL, (top - py) * FLOOR_DETAIL)

        grid = self._grid(scene)
        if grid:
            cells, origin, size = grid
            known = np.where(cells >= 0, 255, 0).astype(np.uint8)
            scale = size * FLOOR_DETAIL
            corner = spot(origin[0], origin[1])
            place = np.float32(((scale, 0, corner[0] + scale / 2 - 0.5),
                                (0, -scale, corner[1] - scale / 2 - 0.5)))
            known = cv2.warpAffine(known, place, (pixels, pixels), flags=cv2.INTER_LINEAR)
            known = cv2.blur(cv2.blur(known, (9, 9)), (9, 9))
            floor = cv2.merge([cv2.LUT(known, np.linspace(a, b, 256).astype(np.uint8))
                               for a, b in zip(UNKNOWN, FREE)])
        else:
            floor[:] = FREE
        lines = floor.copy()
        for metre in range(math.ceil(left), math.ceil(left + FLOOR_METRES)):
            column = int(spot(metre, 0)[0])
            cv2.line(lines, (column, 0), (column, pixels), LINES, 1)
        for metre in range(math.ceil(top - FLOOR_METRES), math.ceil(top)):
            row = int(spot(0, metre)[1])
            cv2.line(lines, (0, row), (pixels, row), LINES, 1)
        cv2.addWeighted(lines, 0.45, floor, 0.55, 0, dst=floor)

        def fixed(points):
            return np.round(np.array([spot(*p) for p in points]) * 16).astype(np.int32)

        shadows = floor.copy()
        for shown in things + [dict(x=x, y=y, name="drone", opacity=1.0)]:
            size = {"car": 1.3, "person": 0.3, "drone": 0.25}.get(shown["name"], 0.3)
            cv2.circle(shadows, tuple(int(v) for v in fixed([(shown["x"], shown["y"])])[0]),
                       int(size * FLOOR_DETAIL * 16), (30, 29, 28), -1, cv2.LINE_AA, 4)
        cv2.addWeighted(cv2.blur(shadows, (7, 7)), 0.6, floor, 0.4, 0, dst=floor)

        moves = floor.copy()
        for shown in things:
            if math.hypot(shown["x_speed"], shown["y_speed"]) > 0.15:
                ends = [(shown["x"], shown["y"]), (shown["x"] + 2 * shown["x_speed"],
                                                   shown["y"] + 2 * shown["y_speed"])]
                cv2.polylines(moves, [fixed(ends)], False, (190, 186, 182), 3, cv2.LINE_AA, 4)
            if shown["target"]:
                middle = tuple(int(v) for v in fixed([(shown["x"], shown["y"])])[0])
                for wide in (0.55, 0.42):
                    cv2.circle(moves, middle, int(wide * FLOOR_DETAIL * 16), BLUE, 2,
                               cv2.LINE_AA, 4)
        cv2.addWeighted(moves, 0.55, floor, 0.45, 0, dst=floor)
        self._ribbon(floor, scene, fixed)

        # Fade into the background with distance.
        floor = cv2.add(cv2.multiply(floor, self._near, scale=1 / 255), self._far)

        # Where floor pixel (u, v) lands in the picture.
        to_map = np.array(((1 / FLOOR_DETAIL, 0, left), (0, -1 / FLOOR_DETAIL, top), (0, 0, 0),
                           (0, 0, 1)))
        lens = np.array(((self.focal, 0, self.width / 2), (0, self.focal, self.height / 2),
                         (0, 0, 1)))
        laid = lens @ np.column_stack((self.view, -self.view @ self.eye)) @ to_map
        flat = cv2.warpPerspective(floor, laid, (self.width, self.height), flags=cv2.INTER_AREA,
                                   borderMode=cv2.BORDER_CONSTANT,
                                   borderValue=tuple(int(v) for v in BACKGROUND))
        # Above the horizon there is no floor. The camera never rolls, so that's one row.
        slope = -self.view[2, 2] / max(1e-6, math.hypot(self.view[2, 0], self.view[2, 1]))
        horizon = int(min(self.height, max(0, self.height / 2 - self.focal * slope + 1)))
        image[horizon:] = flat[horizon:]

    def _ribbon(self, floor, scene, fixed):
        path = _points(scene.get("path"))
        if len(path) < 2:
            return
        x, y = self._pose[:2]
        # Start at the drone, not at places it has already passed.
        nearest = min(range(len(path)), key=lambda i: math.dist(path[i], (x, y)))
        path = [(x, y)] + path[nearest + 1:]
        if len(path) < 2:
            return
        steps = [np.linspace(a, b, max(2, int(math.dist(a, b) / 0.08)), endpoint=False)
                 for a, b in zip(path, path[1:])]
        smooth = np.vstack(steps + [np.array([path[-1]])])
        if len(smooth) > 9:  # round off the corners
            padded = np.vstack(([smooth[0]] * 4, smooth, [smooth[-1]] * 4))
            smooth = np.column_stack([np.convolve(padded[:, k], np.ones(9) / 9, "valid")
                                      for k in (0, 1)])
        far = np.concatenate(([0], np.cumsum(np.hypot(*np.diff(smooth, axis=0).T))))
        paint = floor.copy()
        cv2.polylines(paint, [fixed(smooth)], False, BLUE, int(0.3 * FLOOR_DETAIL),
                      cv2.LINE_AA, 4)
        strength = np.zeros(floor.shape[:2], np.uint8)
        spots = fixed(smooth)
        for i in range(len(smooth) - 1, 0, -1):  # weakest first, so it only gets stronger
            cv2.line(strength, tuple(map(int, spots[i])), tuple(map(int, spots[i - 1])),
                     int(230 * max(0.18, 1 - far[i] / 7)), int(0.36 * FLOOR_DETAIL), 8, 4)
        rows, columns = np.where(strength)
        if len(rows) == 0:
            return
        area = np.s_[max(0, rows.min() - 3):rows.max() + 4, max(0, columns.min() - 3):columns.max() + 4]
        mixed = cv2.blur(strength[area], (3, 3))[..., None].astype(np.uint16)
        floor[area] = (floor[area] * (255 - mixed) + paint[area] * mixed) // 255

    def _wall_blocks(self, scene):
        """Join blocked cells into a few long boxes, cut into pieces that sort correctly."""
        grid = self._grid(scene)
        if grid is None:
            return []
        cells, origin, size = grid
        key = (cells.tobytes(), origin, size)
        if key != self._walls_for:
            self._walls_for, self._walls = key, []
            left = cells == 100
            longest = max(1, int(round(0.8 / size)))
            for row, column in zip(*np.where(left)):
                if not left[row, column]:
                    continue
                wide = tall = 1
                while (wide < longest and column + wide < left.shape[1]
                       and left[row, column + wide]):
                    wide += 1
                while (tall < longest and row + tall < left.shape[0]
                       and left[row + tall, column:column + wide].all()):
                    tall += 1
                left[row:row + tall, column:column + wide] = False
                middle = (origin[0] + (column + wide / 2) * size,
                          origin[1] + (row + tall / 2) * size)
                self._walls.append((middle, box((wide * size, tall * size, WALL_HEIGHT),
                                                0.0, WALL, middle)))
        return self._walls

    # --- moving smoothly ---------------------------------------------------
    def _glide(self, scene):
        """Move towards the newest scene instead of jumping to it."""
        now = _number(scene.get("time"))
        step = 0.0 if now is None or self._time is None else now - self._time
        restart = step < 0 or step > 2 or self._pose is None
        if now is not None:
            self._time = now
        share = 1.0 if restart else 1 - math.exp(-GLIDE * step)

        pose = scene.get("pose")
        pose = [_number(v) for v in pose] if isinstance(pose, (list, tuple)) and len(pose) >= 4 else []
        if len(pose) < 4 or None in pose[:4]:
            pose = list(self._pose or (0.0, 0.0, 1.0, 0.0))
        old = self._pose or pose
        turn = _turn(pose[3] - old[3])
        moved = [a + (b - a) * share for a, b in zip(old[:3], pose[:3])]
        self._pose = (*moved, old[3] + turn * share)
        if step > 0 and not restart:  # lean into the movement, like a real drone
            angle = math.radians(self._pose[3])
            dx, dy = (moved[0] - old[0]) / step, (moved[1] - old[1]) / step
            lean = (dx * math.sin(angle) + dy * math.cos(angle),
                    dx * math.cos(angle) - dy * math.sin(angle))
            self._tilt = [t + (max(-1.0, min(1.0, v)) * 14 - t) * share
                          for t, v in zip(self._tilt, lean)]

        if restart:
            self._things = {}
        seen = set()
        target = str(scene.get("target") or "").lower().strip()
        things = scene.get("things")
        for number, thing in enumerate(things if isinstance(things, (list, tuple)) else ()):
            if not isinstance(thing, dict) or thing.get("confirmed", True) is False:
                continue
            x, y = _number(thing.get("x")), _number(thing.get("y"))
            if x is None or y is None:
                continue
            name = str(thing.get("name") or "thing").lower().strip()
            key = (thing.get("id", f"{name} {number}"), name)
            seen.add(key)
            first = restart or key not in self._things
            shown = self._things.setdefault(key, dict(x=x, y=y, heading=0.0, step=0.0,
                                                      opacity=1.0 if restart else 0.0))
            part = 1.0 if first else share
            walked = math.hypot(x - shown["x"], y - shown["y"]) * part
            shown["x"] += (x - shown["x"]) * part
            shown["y"] += (y - shown["y"]) * part
            speed_x, speed_y = _number(thing.get("x_speed"), 0.0), _number(thing.get("y_speed"), 0.0)
            if math.hypot(speed_x, speed_y) > 0.15:
                facing = math.degrees(math.atan2(speed_x, speed_y))
                shown["heading"] += _turn(facing - shown["heading"]) * part
                shown["step"] += walked * 7
            sure = 1 - min(0.6, max(0.0, _number(thing.get("uncertainty"), 0.0) - 0.1))
            since = 0.0 if now is None else now - _number(thing.get("last_seen"), now)
            sure *= 1 - 0.75 * min(1.0, max(0.0, since - 0.5))
            shown["opacity"] += (sure - shown["opacity"]) * (
                1.0 if restart else min(1.0, step / FADE_SECONDS))
            shown.update(name=name, x_speed=speed_x, y_speed=speed_y, light=thing.get("light"),
                         target=bool(target) and (target == name or target.endswith(" " + name)
                                                  or name.endswith(" " + target)))
        for key in [key for key in self._things if key not in seen]:
            self._things[key]["opacity"] -= step / FADE_SECONDS
            if self._things[key]["opacity"] <= 0:
                del self._things[key]
        return list(self._things.values())

    def draw(self, scene, now=None):
        scene = scene if isinstance(scene, dict) else {}
        things = self._glide(scene)
        self._aim()
        image = np.empty((self.height, self.width, 3), np.uint8)
        image[:] = BACKGROUND
        self._floor(image, scene, things)

        jobs = []
        for middle, faces in self._wall_blocks(scene):
            jobs.append((middle, WALL_HEIGHT / 2, faces, 1.0, None))
        for shown in things:
            shape, label = _shape_for(shown["name"])
            light = shown["light"] if isinstance(shown["light"], str) else None
            faces = _model(shape, int(shown["step"] / (2 * math.pi) * STEPS) % STEPS, light)
            jobs.append(((shown["x"], shown["y"]), 0.5,
                         self._place(faces, shown["x"], shown["y"], shown["heading"]),
                         shown["opacity"], BLUE if shown["target"] else None))
            if label or shown["target"]:
                shown["label"] = shown["name"]
        x, y, height, heading = self._pose
        jobs.append(((x, y), height, self._place(_model(drone_shape, 0), x, y, heading, height,
                                                 self._tilt[0], self._tilt[1]), 1.0, None))
        # Leave out anything too far away to see, or well behind the camera.
        jobs = [job for job in jobs if math.dist((*job[0], job[1]), self.eye) < 20
                and self.view[2] @ ((*job[0], job[1]) - self.eye) > -3]
        jobs.sort(key=lambda job: -np.linalg.norm((*job[0], job[1]) - self.eye))
        for _, _, faces, opacity, tint in jobs:
            self._solid(image, faces, opacity, tint)
        for shown in things:
            spot = self.project((shown["x"], shown["y"], 0.75)) if shown.get("label") else None
            if spot and shown["opacity"] > 0.3:
                self._words(image, shown["label"], (int(spot[0]) + 12, int(spot[1])), 0.5, TEXT)
        self._panel(image, scene)
        time_now, scene_time = _number(now), _number(scene.get("time"))
        if time_now is not None and (scene_time is None or time_now - scene_time > OLD_SECONDS):
            image[:] = image // 3
            self._words(image, "No new data", (self.width // 2 - 105, self.height // 2), 1.1, TEXT)
        return image

    @staticmethod
    def _words(image, words, where, size, colour):
        cv2.putText(image, str(words), where, cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)

    def _panel(self, image, scene):
        rows = []
        if scene.get("target"):
            rows.append(("Finding", scene["target"]))
        battery, risk = _number(scene.get("battery")), _number(scene.get("crash_risk"))
        if battery is not None:
            rows.append(("Battery", f"{battery:.0f}%"))
        if risk is not None:
            rows.append(("Crash risk", f"{100 * risk:.0f}%"))
        state = str(scene.get("state") or "").replace("_", " ").capitalize()
        if state:
            self._words(image, state, (28, 48), 0.85, TEXT)
        if scene.get("reason"):
            self._words(image, scene["reason"], (28, 78), 0.55, FAINT)
        for number, (name, value) in enumerate(rows):
            self._words(image, name, (28, 112 + 24 * number), 0.48, FAINT)
            self._words(image, value, (118, 112 + 24 * number), 0.48, TEXT)


def street(seconds):
    """A made-up street, to show the other shapes."""
    cells = np.zeros((160, 60), np.int8)
    cells[:, :3] = cells[:, -3:] = 100
    y = seconds * 0.8
    go = seconds % 12 > 5

    def thing(number, name, x, at, x_speed=0.0, y_speed=0.0, **more):
        return dict(id=number, name=name, x=x, y=at, x_speed=x_speed, y_speed=y_speed,
                    uncertainty=0.05, last_seen=seconds, confirmed=True, **more)

    return dict(
        time=seconds, pose=(0.0, y, 1.3, 0.0), cells=cells, origin=(-6.0, -4.0), cell_size=0.2,
        things=[thing(1, "car", -2.6, 26 - seconds * 1.6, 0, -1.6), thing(2, "car", 3.1, 7.5),
                thing(3, "person", -4.6, 2 + seconds * 0.9, 0, 0.9),
                thing(4, "person", 4.6 - 0.6 * (seconds % 14), 11.5, -0.6, 0),
                thing(5, "traffic light", 4.7, 13.0, light="green" if go else "red"),
                thing(6, "dog", -4.0, 2.4 + seconds * 0.9, 0, 0.9),
                thing(7, "bicycle", 4.6, 4.5), thing(8, "stop sign", -4.8, 15.0)],
        path=[(0.0, y + step * 0.5) for step in range(18)], state="Driving",
        reason="The road ahead is clear.", crash_risk=0.02, battery=88 - seconds / 6)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--street", action="store_true", help="show a made-up street instead")
    parser.add_argument("--video", action="store_true", help="save demo.mp4 as well")
    parser.add_argument("--seed", type=int, default=2, help="which simulated room")
    options = parser.parse_args(argv)
    view, writer = View3D(), None
    if options.video:
        writer = cv2.VideoWriter("demo.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 20, (1280, 720))

    def show(scene, _world=None):
        picture = view.draw(scene)
        view._words(picture, "Simulated", (view.width - 118, view.height - 24), 0.55, FAINT)
        if writer:
            writer.write(picture)
        cv2.imshow("What the drone knows", picture)
        key = cv2.waitKey(1 if writer else 25) & 0xFF
        for letter, mode in (("1", "follow"), ("2", "top"), ("3", "free")):
            if key == ord(letter):
                view.set_camera(mode)
        return key not in (27, ord("q"))

    cv2.namedWindow("What the drone knows")
    held = []

    def mouse(event, x, y, _flags, _extra):
        if event == cv2.EVENT_LBUTTONDOWN:
            held[:] = [x, y]
        elif event == cv2.EVENT_LBUTTONUP:
            held.clear()
        elif event == cv2.EVENT_MOUSEMOVE and held:
            view.drag(x - held[0], y - held[1])
            held[:] = [x, y]

    cv2.setMouseCallback("What the drone knows", mouse)
    print("1: follow   2: from above   3: free, drag to move it   Q: quit")
    try:
        if options.street:
            for tick in range(800):
                if not show(street(tick / 20)):
                    break
        else:
            from thinker import practise
            practise("find the red backpack then come back", options.seed, show=show)
    finally:
        if writer:
            writer.release()
            print("Saved demo.mp4")
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
