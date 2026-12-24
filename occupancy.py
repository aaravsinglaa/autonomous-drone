"""Top-down occupancy mapping from a single forward-facing depth picture."""

import math
import cv2
import numpy as np


FOCAL_LENGTH = 686.0
MAX_RANGE = 5.0
VERTICAL_MARGIN = 0.3
ROW_STEP, COLUMN_STEP = 2, 4  # enough detail for 10 cm cells, and much faster
NEAR_PERCENT = 10
DRONE_RADIUS = 0.2
FORGET_SECONDS = 30.0
FORGET_RATE = 0.1  # log-odds a second


class OccupancyMap:
    def __init__(self, size=12, cell_size=0.1, centre=(0.0, 0.0)):
        if not np.isfinite(size) or size <= 0:
            raise ValueError("size must be a positive number")
        if not np.isfinite(cell_size) or cell_size <= 0:
            raise ValueError("cell_size must be a positive number")

        self.size = float(size)
        self.cell_size = float(cell_size)
        grid_count = int(round(self.size / self.cell_size))
        if grid_count < 1 or not np.isclose(grid_count * self.cell_size, self.size):
            raise ValueError("size must be a whole number of cells")

        self.origin = (centre[0] - self.size / 2.0, centre[1] - self.size / 2.0)
        self.cells = np.full((grid_count, grid_count), -1, dtype=np.int8)
        self._log_odds = np.zeros((grid_count, grid_count), dtype=np.float32)
        self._last_hit = np.full((grid_count, grid_count), -np.inf, dtype=np.float64)

        self._free_log = -0.35
        self._hit_log = 0.9
        self._free_threshold = -0.75
        self._blocked_threshold = 1.0  # two sightings make a wall, one miss doesn't undo it
        self._most_blocked = 2.5
        # Smaller, so something new in a free space shows up after a few looks.
        self._most_free = -2.0
        self._last_forget = None

    def _world_to_cell(self, x, y):
        column = int(math.floor((x - self.origin[0]) / self.cell_size))
        row = int(math.floor((y - self.origin[1]) / self.cell_size))
        if row < 0 or row >= self.cells.shape[0]:
            return None
        if column < 0 or column >= self.cells.shape[1]:
            return None
        return row, column

    def _cell_center(self, row, column):
        x = self.origin[0] + (column + 0.5) * self.cell_size
        y = self.origin[1] + (row + 0.5) * self.cell_size
        return x, y

    def _refresh_cells(self):
        np.copyto(self.cells, -1)
        np.copyto(
            self.cells,
            0,
            where=self._log_odds <= self._free_threshold,
        )
        np.copyto(
            self.cells,
            100,
            where=self._log_odds >= self._blocked_threshold,
        )

    def add_depth(self, depth_map, pose, now, moving=()):
        """Update by rays.

        moving is a list of boxes (x, y, width, height) around people and animals.
        They are left out, or someone walking past leaves a trail of walls behind.

        Log-odds are a running signed likelihood: negative for free, positive
        for blocked, and zero for unknown. Interview summary: they let many
        observations outweigh a noisy one and are clipped so old beliefs can
        change instead of becoming permanently certain.
        """
        depth = np.asarray(depth_map)
        if depth.ndim != 2:
            raise ValueError("depth_map must be a two-dimensional float array")
        if len(pose) != 4:
            raise ValueError("pose must be (x, y, height, heading)")

        x, y, _height, heading = (float(v) for v in pose)
        now = float(now)
        if not np.isfinite(now) or not all(np.isfinite(v) for v in (x, y, heading)):
            return

        near, across = self._scan(depth, moving)

        angle = math.radians(heading)
        # Moving 1 metre straight ahead along each ray moves this far on the map.
        ray_x = math.sin(angle) + math.cos(angle) * across
        ray_y = math.cos(angle) - math.sin(angle) * across

        hits = np.zeros(self.cells.shape, dtype=bool)
        close = near <= MAX_RANGE
        self._mark(hits, x + ray_x[close] * near[close], y + ray_y[close] * near[close])

        free = np.zeros(self.cells.shape, dtype=bool)
        steps = np.arange(0.0, MAX_RANGE, self.cell_size / 2.0)[:, None]
        before_hit = steps < np.minimum(near, MAX_RANGE) - self.cell_size
        self._mark(free, (x + ray_x * steps)[before_hit], (y + ray_y * steps)[before_hit])
        if len(near):
            # The drone is here, so this spot must be free.
            around = np.linspace(-DRONE_RADIUS, DRONE_RADIUS, 9)
            around_x, around_y = np.meshgrid(around, around)
            inside = np.hypot(around_x, around_y) <= DRONE_RADIUS
            self._mark(free, x + around_x[inside], y + around_y[inside])
        free &= ~hits

        self._log_odds[free] += self._free_log
        self._log_odds[hits] += self._hit_log
        np.clip(self._log_odds, self._most_free, self._most_blocked, out=self._log_odds)
        self._last_hit[hits] = now
        self._refresh_cells()

    @staticmethod
    def _scan(depth, moving=()):
        """The nearest distance in each direction, and how far across each direction points."""
        height, width = depth.shape
        if height < 1 or width < 1:
            return np.zeros(0), np.zeros(0)
        focal = FOCAL_LENGTH * width / 960.0
        if len(moving):
            depth = np.array(depth, dtype=np.float32)
            for left, top, box_width, box_height in moving:
                edge = 0.15 * box_width  # boxes are rarely exact
                depth[max(0, int(top)):max(0, int(top + box_height)),
                      max(0, int(left - edge)):max(0, int(left + box_width + edge))] = np.nan

        # Keep only points close to the drone's own height. How many rows that is
        # depends on the distance: near things fill much more of the picture.
        values = np.array(depth[::ROW_STEP, ::COLUMN_STEP], dtype=np.float32)
        rows = np.arange(height, dtype=np.float32)[::ROW_STEP, None] - height / 2.0
        with np.errstate(invalid="ignore"):
            wanted = (values > 0) & (np.abs(rows) * values <= VERTICAL_MARGIN * focal)
        values[~wanted] = np.inf
        values.sort(axis=0)
        count = wanted.sum(axis=0)
        pick = np.minimum(count * NEAR_PERCENT // 100, len(values) - 1)
        near = values[pick, np.arange(values.shape[1])]
        seen = (count >= 3) & np.isfinite(near)
        across = (np.arange(width)[::COLUMN_STEP] - width / 2.0) / focal
        return near[seen], across[seen]

    def _mark(self, grid, x, y):
        """Set the cells under these map points, ignoring any outside the map."""
        column = np.floor((x - self.origin[0]) / self.cell_size).astype(int)
        row = np.floor((y - self.origin[1]) / self.cell_size).astype(int)
        inside = (row >= 0) & (row < grid.shape[0]) & (column >= 0) & (column < grid.shape[1])
        grid[row[inside], column[inside]] = True

    def forget(self, now):
        """Slowly turn walls that haven't been seen lately back into unknown."""
        now = float(now)
        if not np.isfinite(now):
            return
        seconds = 0.0 if self._last_forget is None else max(0.0, now - self._last_forget)
        self._last_forget = now
        # Only blocked cells fade, and never past zero, so none can become free.
        old = (self._log_odds > 0) & (now - self._last_hit >= FORGET_SECONDS)
        self._log_odds[old] = np.maximum(0.0, self._log_odds[old] - FORGET_RATE * seconds)
        self._refresh_cells()

    def safe_cells(self, radius=0.35):
        """The same map with every blocked cell grown by the drone's size and a margin."""
        safe = self.cells.copy()
        clear = (safe != 100).astype(np.uint8)
        if not clear.all():
            gap = cv2.distanceTransform(clear, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            safe[gap * self.cell_size <= radius + 1e-6] = 100
        return safe

    def frontiers(self):
        free = self.cells == 0
        unknown = self.cells == -1
        if not np.any(free):
            return []

        neighbor_rows = np.zeros_like(free)
        neighbor_rows[:-1] |= unknown[1:]
        neighbor_rows[1:] |= unknown[:-1]
        neighbor_rows[:, :-1] |= unknown[:, 1:]
        neighbor_rows[:, 1:] |= unknown[:, :-1]
        frontier_seed = free & neighbor_rows

        components = []
        visited = np.zeros_like(free, dtype=bool)
        height, width = free.shape
        for row, column in zip(*np.where(frontier_seed)):
            if visited[row, column]:
                continue
            stack = [(row, column)]
            visited[row, column] = True
            points = []
            while stack:
                current_row, current_column = stack.pop()
                points.append((current_row, current_column))
                for next_row, next_column in (
                    (current_row - 1, current_column),
                    (current_row + 1, current_column),
                    (current_row, current_column - 1),
                    (current_row, current_column + 1),
                ):
                    if (0 <= next_row < height and 0 <= next_column < width
                            and frontier_seed[next_row, next_column]
                            and not visited[next_row, next_column]):
                        visited[next_row, next_column] = True
                        stack.append((next_row, next_column))

            center_x = sum(
                self.origin[0] + (column + 0.5) * self.cell_size
                for row, column in points
            ) / len(points)
            center_y = sum(
                self.origin[1] + (row + 0.5) * self.cell_size
                for row, column in points
            ) / len(points)
            # The middle of a curved edge can be inside a wall, so use the free cell nearest it.
            best = min((self._cell_center(row, column) for row, column in points),
                       key=lambda spot: math.dist(spot, (center_x, center_y)))
            components.append((float(best[0]), float(best[1]), len(points)))

        components.sort(key=lambda item: item[2], reverse=True)
        return components

    def clear_ahead(self, pose, width=0.5):
        x, y, _height, heading = (float(v) for v in pose)
        heading_rad = math.radians(heading)
        forward_x = math.sin(heading_rad)
        forward_y = math.cos(heading_rad)
        right_x = math.cos(heading_rad)
        right_y = -math.sin(heading_rad)

        largest_distance = 0.0
        step = self.cell_size / 2.0
        for distance in np.arange(step, MAX_RANGE + step, step):
            center_x = x + forward_x * distance
            center_y = y + forward_y * distance
            all_free = True
            for side in np.linspace(-width / 2.0, width / 2.0, int(width / step) + 1):
                sample_x = center_x + right_x * side
                sample_y = center_y + right_y * side
                cell = self._world_to_cell(sample_x, sample_y)
                if cell is None or self.cells[cell] != 0:
                    all_free = False
                    break
            if not all_free:
                break
            largest_distance = float(distance)
        return largest_distance

    def draw(self, pose=None):
        scale = max(4, 800 // self.cells.shape[0])
        colours = np.full((*self.cells.shape, 3), 60, dtype=np.uint8)
        colours[self.cells == 0] = 225
        colours[self.cells == 100] = (70, 70, 200)
        image = cv2.resize(colours[::-1], None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_NEAREST)

        def spot(x, y):
            return (int((x - self.origin[0]) / self.cell_size * scale),
                    int(image.shape[0] - (y - self.origin[1]) / self.cell_size * scale))

        for x, y, size in self.frontiers():
            if size >= 3:
                cv2.circle(image, spot(x, y), 6, (200, 130, 30), 2, cv2.LINE_AA)
        if pose is not None:
            x, y, _height, heading = (float(v) for v in pose)
            nose = (x + math.sin(math.radians(heading)) * 0.4,
                    y + math.cos(math.radians(heading)) * 0.4)
            cv2.circle(image, spot(x, y), 8, (60, 150, 60), -1, cv2.LINE_AA)
            cv2.arrowedLine(image, spot(x, y), spot(*nose), (60, 150, 60), 3, cv2.LINE_AA)
        return image


def demo():
    """Fly a pretend drone around a room and watch the map fill in."""
    from follow import Sticks
    from world import World

    world = World(4)
    room = OccupancyMap(centre=(4.0, 4.0))
    try:
        while True:
            # Turn when something is close, otherwise move forward.
            ahead = room.clear_ahead(world.pose)
            sticks = Sticks(forward=40) if ahead > 0.9 else Sticks(turn=50)
            world.step(sticks, 0.1)
            room.add_depth(world.depth_picture(), world.pose, world.elapsed)
            room.forget(world.elapsed)
            cv2.imshow("Occupancy Map", room.draw(world.pose))
            if cv2.waitKey(30) & 0xFF == ord("q"):
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    demo()
