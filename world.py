"""A small, repeatable indoor world for testing autonomous drone code."""

import math
import random
import sys
import time

import cv2
import numpy as np

from follow import Sticks


WIDTH_PIXELS = 960
HEIGHT_PIXELS = 720
FOCAL_LENGTH = 686
RADIUS = 0.1
CEILING = 3.0
ROUTE_WIDTH = 0.8  # every target can be reached through gaps at least this wide
PERSON_GAP = 0.6  # people don't walk into the drone
START_GAP = 1.0  # or start next to it
SEEN_SHARE = 0.3  # least of a thing that has to show for the camera to spot it


class MovingPerson:
    def __init__(self, x, y, rng):
        self.x = float(x)
        self.y = float(y)
        self.height = 1.7
        self.radius = 0.22
        self.target_x = float(x)
        self.target_y = float(y)
        self.rng = rng

    @property
    def position(self):
        return (self.x, self.y)

    def __getitem__(self, index):
        return (self.x, self.y)[index]


class World:
    """A metre-scaled room with fixed-size objects and a moving person."""

    def __init__(self, seed, width=8, depth=8, missed_sightings=0.0,
                 false_sightings=0.0, **options):
        if not isinstance(seed, (int, np.integer)):
            raise ValueError("seed must be an integer")
        if not isinstance(width, (int, float)) or not isinstance(depth, (int, float)):
            raise ValueError("width and depth must be numbers")
        if width < 2 or depth < 2:
            raise ValueError("room must be at least 2 metres wide and deep")

        self.seed = int(seed)
        self.width = float(width)
        self.depth = float(depth)
        self.missed_sightings = float(options.pop("miss", missed_sightings))
        self.false_sightings = float(options.pop("false", false_sightings))
        if options:
            raise TypeError("Unknown World options: {}".format(", ".join(sorted(options))))

        self.rng = random.Random(self.seed)
        self.noise_rng = np.random.default_rng(self.seed)
        # Separate, so looking more often doesn't change where the person walks.
        self.sighting_rng = random.Random(self.seed + 1)
        self.cell_size = 0.1
        self.origin = (0.0, 0.0)
        self.cells = np.full(
            (int(math.ceil(self.depth / self.cell_size)),
             int(math.ceil(self.width / self.cell_size))),
            -1,
            dtype=np.int8,
        )

        self._x = 0.8
        self._y = 0.8
        self._height = 1.2
        self._heading = 0.0
        self._velocity = np.zeros(4, dtype=np.float64)
        self.trail = [(self._x, self._y)]
        self.elapsed = 0.0

        self.outer_walls = [
            (0.0, -0.05, self.width, 0.05),
            (0.0, self.depth - 0.05, self.width, 0.05),
            (-0.05, 0.0, 0.05, self.depth),
            (self.width - 0.05, 0.0, 0.05, self.depth),
        ]
        for attempt in range(60):
            self.walls = list(self.outer_walls)
            self.boxes = []
            self.targets = []
            self._make_inner_walls()
            if attempt < 50:
                self._make_boxes()
            self._make_targets()
            if self._targets_reachable():
                break

        self.person = MovingPerson(0.0, 0.0, self.rng)
        for _ in range(100):
            person_x, person_y = self._random_free_point(margin=0.35)
            if (self._point_free_person(person_x, person_y)
                    and math.dist((person_x, person_y), (self._x, self._y)) > START_GAP):
                break  # someone standing in a target could never walk away
        self.person = MovingPerson(person_x, person_y, self.rng)
        self._choose_person_destination()

        self._update_cells()

        self.collided = False
        self.collision = None
        self.collision_info = None
        self.collided_with = None
        self.collision_time = None
        self.what_hit = None
        self.hit_at = None
        self._measured_drift = np.array([0.0, 0.0, 0.0, 0.0])

    @property
    def pose(self):
        return (self._x, self._y, self._height, self._heading)

    @pose.setter
    def pose(self, value):
        if not isinstance(value, (tuple, list, np.ndarray)) or len(value) != 4:
            raise ValueError("pose must be (x, y, height, heading)")
        x, y, height, heading = value
        if not all(isinstance(v, (int, float, np.integer, np.floating)) and
                   math.isfinite(float(v)) for v in value):
            raise ValueError("pose numbers must be finite")
        self._x = float(x)
        self._y = float(y)
        self._height = float(height)
        self._heading = float(heading) % 360.0

    @property
    def drone_pose(self):
        return self.pose

    @property
    def x(self):
        return self._x

    @x.setter
    def x(self, value):
        self._x = float(value)

    @property
    def y(self):
        return self._y

    @y.setter
    def y(self, value):
        self._y = float(value)

    @property
    def height(self):
        return self._height

    @height.setter
    def height(self, value):
        self._height = float(value)

    @property
    def heading(self):
        return self._heading

    @heading.setter
    def heading(self, value):
        self._heading = float(value) % 360.0

    @property
    def start(self):
        return (0.8, 0.8, 1.2, 0.0)

    def _wall_rect(self, x0, y0, x1, y1):
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        return (x0, y0, x1 - x0, y1 - y0)

    def _make_inner_walls(self):
        if self.width >= 4:
            x = self.rng.uniform(0.35 * self.width, 0.55 * self.width)
            gap = self.rng.uniform(1.0, min(1.8, self.depth * 0.28))
            gap_y = self.rng.uniform(0.45 * self.depth - gap / 2,
                                      0.55 * self.depth - gap / 2)
            gap_y = max(0.8, min(self.depth - gap - 0.8, gap_y))
            if gap_y > 0.8:
                self.walls.append(self._wall_rect(x, 0.5, x + 0.10, gap_y))
            if gap_y + gap < self.depth - 0.5:
                self.walls.append(self._wall_rect(
                    x, gap_y + gap, x + 0.10, self.depth - 0.5
                ))
        if self.depth >= 4:
            y = self.rng.uniform(0.55 * self.depth, 0.65 * self.depth)
            length = self.rng.uniform(0.8, min(2.2, self.width * 0.35))
            x = self.rng.uniform(0.4, max(0.4, self.width - length - 0.4))
            self.walls.append(self._wall_rect(x, y, x + length, y + 0.10))

    def _point_free(self, x, y, margin=0.0):
        if x < RADIUS + margin or x > self.width - RADIUS - margin:
            return False
        if y < RADIUS + margin or y > self.depth - RADIUS - margin:
            return False
        for obstacle in self._xy_obstacles(include_walls=True, include_boxes=True,
                                           include_targets=False):
            x0, y0, x1, y1 = obstacle
            if (x + RADIUS + margin >= x0 and x - RADIUS - margin <= x1 and
                    y + RADIUS + margin >= y0 and y - RADIUS - margin <= y1):
                return False
        return True

    def _random_free_point(self, margin=0.25):
        for _ in range(1000):
            x = self.rng.uniform(0.5, self.width - 0.5)
            y = self.rng.uniform(0.5, self.depth - 0.5)
            if self._point_free(x, y, margin=margin):
                return x, y
        for row in range(1, int(self.depth - 1)):
            for col in range(1, int(self.width - 1)):
                x, y = col + 0.5, row + 0.5
                if self._point_free(x, y, margin=margin):
                    return x, y
        return 0.8, 0.8

    def _make_boxes(self):
        count = 2 if max(self.width, self.depth) < 5 else 3
        for _ in range(count):
            for _attempt in range(100):
                size = self.rng.uniform(0.45, 0.75)
                x, y = self._random_free_point(margin=size)
                if math.dist((x, y), (self._x, self._y)) > 0.8:
                    self.boxes.append({
                        "name": "box",
                        "x": x - size / 2,
                        "y": y - size / 2,
                        "width": size,
                        "depth": size,
                        "height": self.rng.uniform(0.5, 1.3),
                    })
                    break

    def _make_targets(self):
        names = ("red backpack", "blue chair", "yellow suitcase")
        count = 2 if max(self.width, self.depth) < 5 else 3
        for index in range(count):
            for _attempt in range(100):
                x, y = self._random_free_point(margin=0.25)
                if math.dist((x, y), (self._x, self._y)) > 1.0:
                    self.targets.append({
                        "name": names[index],
                        "x": x,
                        "y": y,
                        "width": 0.30 if index == 0 else 0.45,
                        "height": 0.38 if index == 0 else 0.55,
                        "center_height": 0.55 if index == 0 else 0.65,
                    })
                    break

    def _xy_obstacles(self, include_walls=True, include_boxes=True,
                      include_targets=False):
        result = []
        if include_walls:
            for x, y, w, h in self.walls:
                result.append((x, y, x + w, y + h))
        if include_boxes:
            for box in self.boxes:
                x, y = box["x"], box["y"]
                result.append((x, y, x + box["width"], y + box["depth"]))
        if include_targets:
            for target in self.targets:
                x, y = target["x"], target["y"]
                r = target["width"] / 2
                result.append((x - r, y - r, x + r, y + r))
        return result

    def _update_cells(self):
        rows, cols = self.cells.shape
        self.cells[:] = 0
        for row in range(rows):
            y = (row + 0.5) * self.cell_size
            for col in range(cols):
                x = (col + 0.5) * self.cell_size
                blocked = not self._point_free(x, y, margin=0.0)
                self.cells[row, col] = 100 if blocked else 0
        self.cells[:, 0] = 100
        self.cells[:, -1] = 100
        self.cells[0, :] = 100
        self.cells[-1, :] = 100

    def _targets_reachable(self):
        """True if a gap of ROUTE_WIDTH leads from the start to beside every target."""
        cell = self.cell_size
        rows, cols = self.cells.shape
        ys, xs = np.mgrid[0:rows, 0:cols]
        xs, ys = (xs + 0.5) * cell, (ys + 0.5) * cell
        room = np.ones((rows, cols), dtype=bool)
        for x0, y0, x1, y1 in self._xy_obstacles(include_targets=True):
            gap = np.hypot(xs - np.clip(xs, x0, x1), ys - np.clip(ys, y0, y1))
            room &= gap >= ROUTE_WIDTH / 2
        _, areas = cv2.connectedComponents(room.astype(np.uint8), connectivity=4)
        start = areas[np.hypot(xs - self._x, ys - self._y) < 0.15]
        start = set(start[start > 0].tolist())
        return bool(start) and all(
            start & set(areas[np.hypot(xs - t["x"], ys - t["y"]) < ROUTE_WIDTH].tolist())
            for t in self.targets)

    def measured_pose(self):
        values = np.asarray((self._x, self._y, self._height, self._heading),
                            dtype=np.float64)
        noise = np.array([self.noise_rng.normal(0, 0.025),
                          self.noise_rng.normal(0, 0.025),
                          self.noise_rng.normal(0, 0.02),
                          self.noise_rng.normal(0, 0.8)])
        measured = values + self._measured_drift + noise
        measured[3] %= 360.0
        return tuple(float(value) for value in measured)

    def _set_collision(self, touched):
        if not self.collided:
            self.collided = True
            self.collided_with = touched
            self.collision = touched
            self.collision_info = {
                "touched": touched,
                "time": self.elapsed,
                "pose": self.pose,
            }
            self.collision_time = self.elapsed
            self.what_hit = touched
            self.hit_at = self.elapsed

    def _circle_hits(self, x, y):
        for name, x0, y0, x1, y1, top in self._solid_things():
            if self._height - RADIUS >= top:
                continue  # flying over it
            closest_x = max(x0, min(x, x1))
            closest_y = max(y0, min(y, y1))
            if math.hypot(x - closest_x, y - closest_y) < RADIUS:
                return name
        return None

    def _solid_things(self):
        """Everything that can be hit: name, corners and how high it reaches."""
        for x, y, w, h in self.walls:
            yield "wall", x, y, x + w, y + h, CEILING
        for box in self.boxes:
            x, y = box["x"], box["y"]
            yield "box", x, y, x + box["width"], y + box["depth"], box["height"]
        for target in self.targets:
            x, y, r = target["x"], target["y"], target["width"] / 2
            yield (target["name"], x - r, y - r, x + r, y + r,
                   target["center_height"] + target["height"] / 2)
        x, y, r = self.person.x, self.person.y, self.person.radius
        yield "person", x - r, y - r, x + r, y + r, self.person.height

    def _choose_person_destination(self):
        for _ in range(100):
            x, y = self._random_free_point(margin=0.30)
            if math.dist((x, y), (self.person.x, self.person.y)) > 0.5:
                self.person.target_x = x
                self.person.target_y = y
                return

    def _move_person(self, seconds):
        remaining = max(0.0, float(seconds))
        while remaining > 0:
            dt = min(0.02, remaining)
            dx = self.person.target_x - self.person.x
            dy = self.person.target_y - self.person.y
            distance = math.hypot(dx, dy)
            if distance < 0.03:
                self._choose_person_destination()
                remaining -= dt
                continue
            speed = min(1.0, self.person.rng.uniform(0.35, 0.75))
            step = min(distance, speed * dt)
            nx = self.person.x + dx / distance * step
            ny = self.person.y + dy / distance * step
            gap = math.dist((nx, ny), (self._x, self._y))
            towards = gap < math.dist((self.person.x, self.person.y), (self._x, self._y))
            if self._point_free_person(nx, ny) and not (gap < PERSON_GAP and towards):
                self.person.x, self.person.y = nx, ny
            else:
                self._choose_person_destination()
            remaining -= dt

    def _point_free_person(self, x, y):
        if x < self.person.radius or x > self.width - self.person.radius:
            return False
        if y < self.person.radius or y > self.depth - self.person.radius:
            return False
        for x0, y0, x1, y1 in self._xy_obstacles(include_walls=True,
                                                  include_boxes=True,
                                                  include_targets=True):
            closest_x = max(x0, min(x, x1))
            closest_y = max(y0, min(y, y1))
            if math.hypot(x - closest_x, y - closest_y) < self.person.radius:
                return False
        return True

    def step(self, sticks, seconds):
        if not isinstance(sticks, (Sticks, tuple, list, np.ndarray)):
            sticks = Sticks()
        if isinstance(sticks, np.ndarray):
            if sticks.size != 4:
                sticks = Sticks()
            else:
                sticks = Sticks(*[float(v) for v in sticks.ravel()])
        elif isinstance(sticks, (tuple, list)):
            sticks = Sticks(*([float(v) for v in sticks][:4] +
                              [0] * max(0, 4 - len(sticks))))

        seconds = float(seconds)
        if not math.isfinite(seconds) or seconds < 0:
            seconds = 0.0

        target = np.array([
            max(-100, min(100, float(sticks.sideways))) / 100,
            max(-100, min(100, float(sticks.forward))) / 100,
            max(-100, min(100, float(sticks.climb))) / 100,
            max(-100, min(100, float(sticks.turn))) / 100,
        ])
        target_velocity = target

        remaining = seconds
        while remaining > 0:
            dt = min(0.02, remaining)
            blend = 1.0 - math.exp(-dt / 0.10)
            self._velocity += (target_velocity - self._velocity) * blend

            heading_before = math.radians(self._heading)
            turn = self._velocity[3] * 90 * dt
            candidate_heading = (self._heading + turn) % 360.0

            sideways = self._velocity[0]
            forward = self._velocity[1]
            angle = heading_before
            dx = (math.cos(angle) * sideways + math.sin(angle) * forward)
            dy = (-math.sin(angle) * sideways + math.cos(angle) * forward)

            nx = self._x + dx * dt
            ny = self._y + dy * dt
            nh = max(0.5, min(2.5, self._height + self._velocity[2] * dt))
            touched = self._circle_hits(nx, ny)
            if touched is not None:
                self._set_collision(touched)
            else:
                self._x, self._y = nx, ny
            self._heading = candidate_heading
            self._height = nh

            if math.dist((self._x, self._y), self.trail[-1]) > 0.03:
                self.trail.append((self._x, self._y))
                if len(self.trail) > 200:
                    self.trail.pop(0)

            # Drift builds up with time flown, however often it is measured.
            self._measured_drift += (self.noise_rng.normal(size=4)
                                     * (0.03, 0.03, 0.01, 0.7) * math.sqrt(dt))
            remaining -= dt
            self.elapsed += dt

        self._move_person(seconds)
        return self.pose

    def _ray_depths(self, ray_x, ray_y, x0, y0, x1, y1):
        """Depth at which each ray enters a rectangle, or inf if it misses."""
        with np.errstate(divide="ignore", invalid="ignore"):
            across = np.sort([(x0 - self._x) / ray_x, (x1 - self._x) / ray_x], axis=0)
            along = np.sort([(y0 - self._y) / ray_y, (y1 - self._y) / ray_y], axis=0)
        enter = np.fmax(across[0], along[0])
        leave = np.fmin(across[1], along[1])
        return np.where((leave >= np.maximum(enter, 0)), np.maximum(enter, 0), np.inf)

    def _ray_hit(self, origin_x, origin_y, dx, dy, max_distance=20.0,
                 include_targets=True, include_person=True):
        best = max_distance
        for x, y, w, h in self.walls:
            distance = self._ray_rectangle(origin_x, origin_y, dx, dy,
                                           x, y, x + w, y + h)
            if distance is not None:
                best = min(best, distance)
        for box in self.boxes:
            x, y = box["x"], box["y"]
            distance = self._ray_rectangle(origin_x, origin_y, dx, dy,
                                           x, y, x + box["width"],
                                           y + box["depth"])
            if distance is not None:
                best = min(best, distance)
        if include_targets:
            for target in self.targets:
                x, y = target["x"], target["y"]
                r = target["width"] / 2
                distance = self._ray_rectangle(origin_x, origin_y, dx, dy,
                                               x - r, y - r, x + r, y + r)
                if distance is not None:
                    best = min(best, distance)
        if include_person:
            px, py = self.person.x, self.person.y
            r = self.person.radius
            distance = self._ray_rectangle(origin_x, origin_y, dx, dy,
                                           px - r, py - r, px + r, py + r)
            if distance is not None:
                best = min(best, distance)
        return best if best < max_distance else None

    @staticmethod
    def _ray_rectangle(origin_x, origin_y, dx, dy, x0, y0, x1, y1):
        tx0 = (x0 - origin_x) / dx if abs(dx) > 1e-9 else (
            -math.inf if origin_x >= x0 else math.inf
        )
        tx1 = (x1 - origin_x) / dx if abs(dx) > 1e-9 else (
            -math.inf if origin_x <= x1 else math.inf
        )
        ty0 = (y0 - origin_y) / dy if abs(dy) > 1e-9 else (
            -math.inf if origin_y >= y0 else math.inf
        )
        ty1 = (y1 - origin_y) / dy if abs(dy) > 1e-9 else (
            -math.inf if origin_y <= y1 else math.inf
        )
        if dx == 0:
            tx0, tx1 = (-math.inf if x0 <= origin_x <= x1 else math.inf,
                        math.inf)
        if dy == 0:
            ty0, ty1 = (-math.inf if y0 <= origin_y <= y1 else math.inf,
                        math.inf)
        t_enter = max(min(tx0, tx1), min(ty0, ty1))
        t_exit = min(max(tx0, tx1), max(ty0, ty1))
        if t_exit < 0 or t_enter > t_exit:
            return None
        if t_enter < 0:
            t_enter = t_exit
        return t_enter if t_enter >= 0 else None

    def depth_picture(self, noise=True):
        """Metres straight ahead for every pixel, or nan where unknown."""
        rows = np.arange(HEIGHT_PIXELS, dtype=np.float32)[:, None] - 360 + 0.5
        across = (np.arange(WIDTH_PIXELS) - 480) / FOCAL_LENGTH
        angle = math.radians(self._heading)
        # Each ray moves 1 metre straight ahead per step, so its length is the depth.
        ray_x = math.sin(angle) + math.cos(angle) * across
        ray_y = math.cos(angle) - math.sin(angle) * across

        # Floor and ceiling first, then walls, then everything shorter.
        flat = np.where(rows > 0, self._height, CEILING - self._height)
        flat = flat * FOCAL_LENGTH / np.abs(rows)
        nearest_wall = np.full(WIDTH_PIXELS, np.inf)
        short = []
        for name, x0, y0, x1, y1, top in self._solid_things():
            depth = self._ray_depths(ray_x, ray_y, x0, y0, x1, y1)
            if name == "wall":
                nearest_wall = np.minimum(nearest_wall, depth)
            elif np.isfinite(depth).any():
                short.append((depth, top))
        picture = np.minimum(flat, nearest_wall).astype(np.float32)
        for depth, top in short:
            columns = np.flatnonzero(np.isfinite(depth))
            left, right = columns[0], columns[-1] + 1
            depth = np.maximum(depth[left:right], 0.02).astype(np.float32)
            highest = (self._height - top) * FOCAL_LENGTH / depth
            lowest = self._height * FOCAL_LENGTH / depth
            covered = (rows >= highest) & (rows <= lowest)
            part = picture[:, left:right]
            np.minimum(part, np.where(covered, depth, np.inf), out=part)

        if noise:
            noise_map = self.noise_rng.normal(0.0, 0.015,
                                              (HEIGHT_PIXELS, WIDTH_PIXELS))
            finite = np.isfinite(picture)
            picture[finite] *= (1.0 + noise_map[finite]).astype(np.float32)
            patch_count = self.noise_rng.integers(8, 18)
            for _ in range(patch_count):
                x = int(self.noise_rng.integers(0, WIDTH_PIXELS))
                y = int(self.noise_rng.integers(0, HEIGHT_PIXELS))
                patch_w = int(self.noise_rng.integers(10, 50))
                patch_h = int(self.noise_rng.integers(5, 25))
                picture[y:y + patch_h, x:x + patch_w] = np.nan
        return picture

    def _project_box(self, x, y, width, height, center_height):
        """The box around a thing, as depth_picture() draws it. None if it's out of the picture."""
        angle = math.radians(self._heading)
        half = width / 2
        aheads, columns = [], []
        for corner_x, corner_y in ((x - half, y - half), (x - half, y + half),
                                   (x + half, y - half), (x + half, y + half)):
            dx_world, dy_world = corner_x - self._x, corner_y - self._y
            right = dx_world * math.cos(angle) - dy_world * math.sin(angle)
            ahead = dx_world * math.sin(angle) + dy_world * math.cos(angle)
            if ahead <= 0.1:
                return None
            aheads.append(ahead)
            columns.append(480 + FOCAL_LENGTH * right / ahead)
        # Its sides that show run from the leftmost corner to the rightmost, by the closest one.
        shows = [min(aheads), aheads[columns.index(min(columns))],
                 aheads[columns.index(max(columns))]]
        top = min(360 + FOCAL_LENGTH * (self._height - center_height - height / 2) / ahead
                  for ahead in shows)
        bottom = max(360 + FOCAL_LENGTH * (self._height - center_height + height / 2) / ahead
                     for ahead in shows)
        left, top = int(round(min(columns))), int(round(top))
        box_width = max(1, int(round(max(columns) - min(columns))))
        box_height = max(1, int(round(bottom)) - top)
        if left + box_width < 0 or left >= WIDTH_PIXELS:
            return None
        if top + box_height < 0 or top >= HEIGHT_PIXELS:
            return None
        right_pixel = min(WIDTH_PIXELS, left + box_width)
        bottom_pixel = min(HEIGHT_PIXELS, top + box_height)
        left = max(0, left)
        top = max(0, top)
        if right_pixel <= left or bottom_pixel <= top:
            return None
        return (left, top, right_pixel - left, bottom_pixel - top)

    def _share_showing(self, obj, box, objects):
        """How much of a thing is in the picture and not behind another one, 0 to 1."""
        angle = math.radians(self._heading)

        def ahead(thing):
            return ((thing["x"] - self._x) * math.sin(angle)
                    + (thing["y"] - self._y) * math.cos(angle))

        left, first_row, width, height = box
        shows = np.ones((height, width), bool)
        for other in objects:
            if other is obj or ahead(other) >= ahead(obj):
                continue
            front_box = self._project_box(other["x"], other["y"], other["width"],
                                          other["height"], other["center_height"])
            if front_box:
                x, y, wide, tall = front_box
                shows[max(0, y - first_row):max(0, y + tall - first_row),
                      max(0, x - left):max(0, x + wide - left)] = False
        whole = (FOCAL_LENGTH / ahead(obj)) ** 2 * obj["width"] * obj["height"]
        return shows.sum() / whole

    def sightings(self, miss_probability=None, false_probability=None,
                  miss=None, false=None, missed=None, false_ones=None):
        miss_probability = (miss_probability if miss_probability is not None else
                            (miss if miss is not None else
                             (missed if missed is not None else self.missed_sightings)))
        false_probability = (false_probability if false_probability is not None else
                             (false if false is not None else
                              (false_ones if false_ones is not None else self.false_sightings)))
        miss_probability = max(0.0, min(1.0, float(miss_probability)))
        false_probability = max(0.0, min(1.0, float(false_probability)))

        result = []
        objects = list(self.targets) + [{
            "name": "person",
            "x": self.person.x,
            "y": self.person.y,
            "width": 0.44,
            "height": self.person.height,
            "center_height": self.person.height / 2,
        }]
        for obj in objects:
            if self.sighting_rng.random() < miss_probability:
                continue
            box = self._project_box(
                obj["x"], obj["y"], obj["width"], obj["height"],
                obj["center_height"]
            )
            if box is None:
                continue
            dx = obj["x"] - self._x
            dy = obj["y"] - self._y
            distance = math.hypot(dx, dy)
            if distance < 0.1:
                continue
            unit_x, unit_y = dx / distance, dy / distance
            first = self._ray_hit(
                self._x, self._y, unit_x, unit_y,
                include_targets=False, include_person=(obj["name"] != "person")
            )
            if first is not None and first < distance - 0.05:
                continue
            if self._share_showing(obj, box, objects) < SEEN_SHARE:
                continue
            score = max(0.55, 1.0 - distance * 0.08)
            result.append((obj["name"], box, float(score)))

        if false_probability > 0 and self.sighting_rng.random() < false_probability:
            x = int(self.sighting_rng.uniform(100, WIDTH_PIXELS - 100))
            y = int(self.sighting_rng.uniform(100, HEIGHT_PIXELS - 100))
            result.append(("unknown", (x, y, 30, 30), 0.55))
        return result

    def draw(self):
        scale = 80
        image_width = max(400, int(self.width * scale))
        image_height = max(400, int(self.depth * scale))
        canvas = np.full((image_height, image_width, 3), 245, np.uint8)

        def point(x, y):
            return (int(round(x * scale)), int(round((self.depth - y) * scale)))

        for x, y, w, h in self.walls:
            p1 = point(x, y + h)
            p2 = point(x + w, y)
            cv2.rectangle(canvas, p1, p2, (45, 45, 45), -1)
        for box in self.boxes:
            p1 = point(box["x"], box["y"] + box["depth"])
            p2 = point(box["x"] + box["width"], box["y"])
            cv2.rectangle(canvas, p1, p2, (150, 100, 60), -1)
            cv2.rectangle(canvas, p1, p2, (70, 70, 70), 1)
        for target in self.targets:
            center = point(target["x"], target["y"])
            radius = max(4, int(target["width"] * scale / 2))
            cv2.circle(canvas, center, radius, (30, 30, 220), -1)
        person = point(self.person.x, self.person.y)
        cv2.circle(canvas, person, 8, (220, 140, 20), -1)

        for index in range(1, len(self.trail)):
            cv2.line(canvas, point(*self.trail[index - 1]),
                     point(*self.trail[index]), (180, 100, 30), 1)

        drone = point(self._x, self._y)
        cv2.circle(canvas, drone, max(4, int(RADIUS * scale)), (0, 170, 0), 2)
        angle = math.radians(self._heading)
        nose = (int(drone[0] + math.sin(angle) * 18),
                int(drone[1] - math.cos(angle) * 18))
        cv2.line(canvas, drone, nose, (0, 170, 0), 2)
        for offset in (-35, 35):
            view_angle = angle + math.radians(offset)
            tip = (int(drone[0] + math.sin(view_angle) * 100),
                   int(drone[1] - math.cos(view_angle) * 100))
            cv2.line(canvas, drone, tip, (100, 180, 100), 1)
        return canvas


def _depth_colours(depth):
    near = (255 * (1 - np.nan_to_num(depth, nan=6.0).clip(0, 6) / 6)).astype(np.uint8)
    coloured = cv2.applyColorMap(near, cv2.COLORMAP_TURBO)
    coloured[~np.isfinite(depth)] = 0
    return coloured


KEYS = {
    ord("w"): Sticks(forward=60), ord("s"): Sticks(forward=-60),
    ord("a"): Sticks(sideways=-60), ord("d"): Sticks(sideways=60),
}
# Arrow keys have different numbers on a Mac and on Linux.
for codes, move in (((63232, 65362), Sticks(climb=60)), ((63233, 65364), Sticks(climb=-60)),
                    ((63234, 65361), Sticks(turn=-60)), ((63235, 65363), Sticks(turn=60))):
    for code in codes:
        KEYS[code] = move
KEY_HOLD = 0.4  # a held key only repeats after a short wait


def main():
    world = World(seed=int(time.time()), width=8, depth=8)
    before = pressed = time.monotonic()
    sticks = Sticks()
    print("W A S D to move, arrows to climb and turn, Esc to quit.")
    while True:
        now = time.monotonic()
        key = cv2.waitKeyEx(1)
        if key == 27:
            break
        if key in KEYS:
            sticks, pressed = KEYS[key], now
        elif now - pressed > KEY_HOLD:
            sticks = Sticks()
        world.step(sticks, min(now - before, 0.2))
        before = now
        top = world.draw()
        top = cv2.resize(top, (top.shape[1] * 720 // top.shape[0], 720))
        if world.collided:
            cv2.putText(top, f"Crashed: {world.collided_with}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 220), 2, cv2.LINE_AA)
        cv2.imshow("World Demo", np.hstack((top, _depth_colours(world.depth_picture()))))
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
