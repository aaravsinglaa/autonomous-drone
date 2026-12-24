"""Finds a safe route on the map and follows it.

Give it OccupancyMap.safe_cells(), where walls are already grown by the drone's size.
It treats the drone as a point, so the plain map would let it scrape along walls.
"""

import heapq
import math
import time

import cv2
import numpy as np

from follow import Sticks

CRUISE = 30  # percent of full stick, about 0.3 m/s
LOOK_AHEAD = 0.6  # metres along the route to steer at
ARRIVE = 0.25
KEEP_AWAY = 0.6  # metres from a person's middle to the drone's
BODY_METRES, STOP_METRES = 0.25, 0.6  # half its width with some spare; how far ahead to look
STOP_PIXELS = 500  # about 2 cm square at that distance, so noise doesn't stop it
FOCAL = 686.0  # camera, in pixels
WALL_COMFORT = 0.5  # metres; closer to a wall than this costs extra


def _pose_point(pose):
    return float(pose[0]), float(pose[1])


def _world_to_grid(point, origin, cell_size):
    x, y = point
    return (
        int(math.floor((y - origin[1]) / cell_size)),
        int(math.floor((x - origin[0]) / cell_size)),
    )


def _grid_to_world(row, column, origin, cell_size):
    return (
        origin[0] + (column + 0.5) * cell_size,
        origin[1] + (row + 0.5) * cell_size,
    )


def _free(cells, row, column):
    return (
        0 <= row < cells.shape[0]
        and 0 <= column < cells.shape[1]
        and int(cells[row, column]) == 0
    )


def _valid_pose(pose):
    return (
        isinstance(pose, (tuple, list))
        and len(pose) >= 4
        and all(isinstance(v, (int, float)) and math.isfinite(v) for v in pose)
    )


def _nearest_free(cells, origin, cell_size, point, radius=1.0):
    row, column = _world_to_grid(point, origin, cell_size)
    candidates = []
    limit = max(1, int(math.ceil(radius / cell_size)))
    for dr in range(-limit, limit + 1):
        for dc in range(-limit, limit + 1):
            r, c = row + dr, column + dc
            if not _free(cells, r, c):
                continue
            x, y = _grid_to_world(r, c, origin, cell_size)
            distance = math.hypot(x - point[0], y - point[1])
            if distance <= radius + 1e-9:
                candidates.append((distance, r, c))
    return min(candidates, default=None)


def _line_free(cells, start, end, origin, cell_size):
    distance = math.hypot(end[0] - start[0], end[1] - start[1])
    if distance == 0:
        r, c = _world_to_grid(start, origin, cell_size)
        return _free(cells, r, c)

    step = cell_size / 4
    count = max(1, int(math.ceil(distance / step)))
    previous = None
    for i in range(count + 1):
        fraction = i / count
        point = (
            start[0] + (end[0] - start[0]) * fraction,
            start[1] + (end[1] - start[1]) * fraction,
        )
        r, c = _world_to_grid(point, origin, cell_size)
        if not _free(cells, r, c):
            return False
        if previous is not None:
            pr, pc = previous
            if pr != r and pc != c:
                if not _free(cells, pr, c) or not _free(cells, r, pc):
                    return False
        previous = (r, c)
    return True


def find_path(cells, origin, cell_size, start, goal):
    """Find an eight-direction route while avoiding unknown and blocked cells."""
    if not isinstance(cells, np.ndarray) or not np.issubdtype(cells.dtype, np.integer):
        return None
    if len(cells.shape) != 2 or cell_size <= 0:
        return None
    if not isinstance(origin, (tuple, list)) or len(origin) != 2:
        return None
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in origin):
        return None

    sr, sc = _world_to_grid(start, origin, cell_size)
    gr, gc = _world_to_grid(goal, origin, cell_size)
    original_start_free = _free(cells, sr, sc)
    original_goal_free = _free(cells, gr, gc)
    if not _free(cells, sr, sc):
        nearest = _nearest_free(cells, origin, cell_size, start)
        if nearest is None:
            return None
        _, sr, sc = nearest
    # Only places it can get to: the free spot closest to the goal may be behind a wall.
    _, areas = cv2.connectedComponents((cells == 0).astype(np.uint8), connectivity=4)
    if not _free(cells, gr, gc):
        reachable = np.where(areas == areas[sr, sc], 0, 100)
        nearest = _nearest_free(reachable, origin, cell_size, goal)
        if nearest is None:
            return None
        _, gr, gc = nearest
    if areas[gr, gc] != areas[sr, sc]:
        return None

    # Prefer the middle of a gap: cells near a wall cost up to twice as much.
    free_cells = np.pad((cells == 0).astype(np.uint8), 1)
    gap = cv2.distanceTransform(free_cells, cv2.DIST_L2, 5)[1:-1, 1:-1] * cell_size
    near_wall = np.clip(1.0 - gap / WALL_COMFORT, 0.0, 1.0)

    start_node = (sr, sc)
    goal_node = (gr, gc)
    heap = [(0.0, 0.0, start_node)]
    done = set()
    came_from = {start_node: None}
    costs = {start_node: 0.0}
    directions = (
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
        (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2)),
    )

    while heap:
        _, _, node = heapq.heappop(heap)
        if node == goal_node:
            break
        if node in done:
            continue
        done.add(node)
        row, column = node
        for dr, dc, base in directions:
            nr, nc = row + dr, column + dc
            if not _free(cells, nr, nc):
                continue
            if dr != 0 and dc != 0:
                if not _free(cells, row + dr, column) or not _free(cells, row, column + dc):
                    continue
            new_cost = costs[node] + base * (1.0 + float(near_wall[nr, nc]))
            neighbor = (nr, nc)
            if neighbor not in costs or new_cost < costs[neighbor]:
                costs[neighbor] = new_cost
                came_from[neighbor] = node
                heuristic = math.hypot(gr - nr, gc - nc)
                heapq.heappush(heap, (new_cost + heuristic, heuristic, neighbor))

    if goal_node not in came_from:
        return None

    nodes = []
    node = goal_node
    while node is not None:
        nodes.append(node)
        node = came_from[node]
    nodes.reverse()

    path = []
    for index, (row, column) in enumerate(nodes):
        if index == 0:
            if original_start_free:
                path.append((float(start[0]), float(start[1])))
            else:
                path.append(_grid_to_world(sr, sc, origin, cell_size))
        else:
            path.append(_grid_to_world(row, column, origin, cell_size))
    if original_goal_free and math.dist(path[-1], goal) > 1e-9:
        gx, gy = goal
        path[-1] = (float(gx), float(gy))
    return path


def smooth(path, cells, origin, cell_size):
    """Remove corners whose entire replacement segment is free."""
    if not path or len(path) < 2:
        return list(path) if path else []
    if not isinstance(cells, np.ndarray) or len(cells.shape) != 2:
        return list(path)

    result = [path[0]]
    index = 0
    while index < len(path) - 1:
        next_index = len(path) - 1
        while next_index > index + 1:
            if _line_free(cells, path[index], path[next_index], origin, cell_size):
                break
            next_index -= 1
        result.append(path[next_index])
        index = next_index
    return result


def _normal_angle(degrees):
    return (degrees + 180.0) % 360.0 - 180.0


def _progress(path, x, y):
    """How far along the route the nearest point is, and its total length."""
    best, travelled, total = None, 0.0, 0.0
    for a, b in zip(path, path[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        part = 0.0 if length == 0 else ((x - a[0]) * dx + (y - a[1]) * dy) / length ** 2
        part = min(1.0, max(0.0, part))
        gap = math.hypot(a[0] + part * dx - x, a[1] + part * dy - y)
        if best is None or gap < best - 1e-9:
            best, travelled = gap, total + part * length
        total += length
    return travelled, total


def _point_at(path, distance):
    for a, b in zip(path, path[1:]):
        length = math.dist(a, b)
        if distance <= length:
            part = 0.0 if length == 0 else distance / length
            return (a[0] + (b[0] - a[0]) * part, a[1] + (b[1] - a[1]) * part)
        distance -= length
    return path[-1]


def follow_path(path, pose, now, clear=None):
    """Turn to a point a little further along, then move only while facing it.

    clear(a, b) says whether a straight line is free, so it never cuts a corner.
    """
    if not path or not _valid_pose(pose):
        return Sticks()
    x, y, _, heading = (float(v) for v in pose)
    travelled, total = _progress(path, x, y)
    for distance in (LOOK_AHEAD, LOOK_AHEAD * 0.6, LOOK_AHEAD * 0.3, 0.1):
        target = _point_at(path, travelled + distance)
        if clear is None or clear((x, y), target):
            break
    gap = math.hypot(target[0] - x, target[1] - y)
    if gap < 0.05:
        return Sticks()

    wanted = math.degrees(math.atan2(target[0] - x, target[1] - y))
    off = _normal_angle(wanted - heading)
    turn = max(-50, min(50, round(off)))
    if abs(off) > 30:
        return Sticks(turn=turn)
    # Slower when not quite facing it, and when close to the end.
    left = max(gap, total - travelled)
    speed = min(CRUISE * (1 - abs(off) / 45), 50 * left)
    return Sticks(forward=max(8, round(speed)), turn=turn)


def check_people(path, pose, speed, people):
    """Will anyone be too close to where the drone will be in the next 3 seconds?"""
    if not isinstance(people, (list, tuple)) or not path:
        return "clear", "Clear: no people in the path"
    x, y = (float(pose[0]), float(pose[1])) if _valid_pose(pose) else path[0]
    travelled, _ = _progress(path, x, y)
    earliest = None
    for person in people:
        if not isinstance(person, (list, tuple)) or len(person) != 5:
            continue
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in person):
            continue
        px, py, vx, vy, unsure = (float(v) for v in person)
        room = KEEP_AWAY + min(0.5, max(0.0, unsure))
        now_gap = math.hypot(px - x, py - y)
        for step in range(31):
            seconds = step * 0.1
            spot = _point_at(path, travelled + max(0.0, speed) * seconds) if step else (x, y)
            gap = math.hypot(px + vx * seconds - spot[0], py + vy * seconds - spot[1])
            # Moving away from someone who is already close is fine.
            if gap < room and gap < now_gap + 0.01 and (step or gap < KEEP_AWAY):
                if earliest is None or seconds < earliest:
                    earliest = seconds
                break
    if earliest is None:
        return "clear", "Clear: no people in the path"
    if earliest <= 1.5:
        return "stop", f"Waiting: a person will cross in {earliest:.1f} seconds"
    return "slow", f"Slowing: a person may cross in {earliest:.1f} seconds"


def stop_short(sticks, depth):
    """Don't fly forward into something the newest picture shows, whatever the map says.

    The map leaves people out, and one the camera failed to name isn't anywhere else.
    """
    across = (np.arange(depth.shape[1]) - depth.shape[1] / 2) / FOCAL * depth
    up = (depth.shape[0] / 2 - np.arange(depth.shape[0]))[:, None] / FOCAL * depth
    with np.errstate(invalid="ignore"):
        ahead = ((np.abs(across) < BODY_METRES) & (np.abs(up) < BODY_METRES)
                 & (depth > 0) & (depth < STOP_METRES))
    if sticks.forward > 0 and np.count_nonzero(ahead) > STOP_PIXELS:
        return sticks._replace(forward=0)
    return sticks


class Planner:
    """Stateful route planner that replans only as needed."""

    def __init__(self):
        self.path = []
        self.goal = None
        self.stopped = False
        self.last_replan = -float("inf")

    def stop(self):
        self.stopped = True
        return Sticks()

    def start(self):
        self.stopped = False

    def _path_blocked(self, cells, origin, cell_size, pose):
        """Check the part still to fly, all along each line and not only its corners."""
        if len(self.path) < 2:
            return not self.path
        travelled, total = _progress(self.path, float(pose[0]), float(pose[1]))
        # The first bit may leave a tight spot, so start a little further on.
        for distance in np.arange(travelled + 2 * cell_size, total, cell_size / 2):
            if not _free(cells, *_world_to_grid(_point_at(self.path, distance),
                                                origin, cell_size)):
                return True
        return False

    @staticmethod
    def _around_people(cells, origin, cell_size, people):
        """Someone standing still is something to go around, not to wait for."""
        for person in people if isinstance(people, (list, tuple)) else ():
            if (not isinstance(person, (list, tuple)) or len(person) != 5
                    or not all(isinstance(v, (int, float)) and math.isfinite(v)
                               for v in person)
                    or math.hypot(person[2], person[3]) > 0.15):
                continue
            row, column = _world_to_grid(person[:2], origin, cell_size)
            cells = cells.copy()
            cv2.circle(cells, (column, row), int(KEEP_AWAY / cell_size) + 1, 100, -1)
        return cells

    def update(self, cells, origin, cell_size, pose, goal, people, now):
        if self.stopped:
            return Sticks(), "STOPPED", "Stopped: press start to continue"
        if not _valid_pose(pose):
            return Sticks(), "WAITING", "Waiting: pose is missing or invalid"
        if not isinstance(cells, np.ndarray) or not np.issubdtype(cells.dtype, np.integer):
            return Sticks(), "NO_ROUTE", "No route: map is missing or invalid"
        if (not isinstance(goal, (tuple, list)) or len(goal) < 2
                or not all(isinstance(v, (int, float)) and math.isfinite(v)
                           for v in goal[:2])):
            return Sticks(), "WAITING", "Waiting: there is no goal"

        goal = (float(goal[0]), float(goal[1]))
        here = (float(pose[0]), float(pose[1]))
        cells = self._around_people(cells, origin, cell_size, people)
        changed = self.goal is None or math.dist(goal, self.goal) > 0.01
        blocked = self._path_blocked(cells, origin, cell_size, pose)
        if changed or blocked or not 0 <= now - self.last_replan < 0.5:
            self.goal, self.last_replan = goal, now
            route = find_path(cells, origin, cell_size, here, goal)
            if route is None:
                self.path = []
                return Sticks(), "NO_ROUTE", "No route: the goal is unreachable"
            if math.dist(route[0], here) > 0.01:
                route.insert(0, here)  # in a tight spot: first move to the free cell
            route = smooth(route, cells, origin, cell_size)
            if len(route) == 1:
                route = [here, route[0]]
            keep = False
            if not (changed or blocked):
                travelled, total = _progress(self.path, *here)
                length = sum(math.dist(a, b) for a, b in zip(route, route[1:]))
                strayed = math.dist(_point_at(self.path, travelled), here) > 0.3
                keep = not strayed and length > (total - travelled) * 0.85
            if not keep:
                self.path = route

        if math.dist(here, self.path[-1]) <= ARRIVE:
            exact = math.dist(self.path[-1], goal) < 0.05
            return Sticks(), "ARRIVED", ("Arrived: goal reached" if exact else
                                         "Arrived: as close to the goal as is safe")

        danger, reason = check_people(self.path, pose, CRUISE / 100, people)
        if danger == "stop":
            return Sticks(), "WAITING", reason
        sticks = follow_path(self.path, pose, now,
                             lambda a, b: _line_free(cells, a, b, origin, cell_size))
        if danger == "slow":
            return sticks._replace(forward=min(15, sticks.forward)), "SLOWING", reason
        return sticks, "FOLLOWING", "Following: route is clear"


def _demo_person(person, seconds):
    x, y, vx, vy, uncertainty = person
    return x + vx * seconds, y + vy * seconds, vx, vy, uncertainty


def _main_demo():
    import cv2

    window = "Drone route planner"
    size = 700
    metres = 10.0
    scale = size / metres
    cells = np.zeros((100, 100), dtype=np.int8)

    # Outer border and a few interior walls.
    cells[0, :] = 100
    cells[-1, :] = 100
    cells[:, 0] = 100
    cells[:, -1] = 100
    for column in range(25, 75):
        cells[55, column] = 100
    for row in range(20, 55):
        cells[75, row] = 100

    origin = (0.0, 0.0)
    cell_size = metres / 100
    pose = [1.0, 1.0, 1.0, 0.0]
    goal = [8.5, 8.5]
    person = [5.0, 4.0, 0.0, 0.5, 0.15]
    planner = Planner()
    before = time.monotonic()

    def click(event, mx, my, flags, userdata):
        nonlocal_goal = None
        if event == cv2.EVENT_LBUTTONDOWN:
            goal[0] = mx / scale
            goal[1] = (size - my) / scale

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, click)

    while True:
        now = time.monotonic()
        elapsed = min(0.05, now - before)
        before = now

        person_x, person_y, vx, vy, uncertainty = _demo_person(person, elapsed)
        person = [person_x, person_y, vx, vy, uncertainty]
        if person[1] > 8.0:
            person[3] = -0.5
        elif person[1] < 2.0:
            person[3] = 0.5

        sticks, status, reason = planner.update(
            cells, origin, cell_size, tuple(pose), tuple(goal),
            [(person[0], person[1], person[2], person[3], person[4])],
            now,
        )
        heading = math.radians(pose[3])
        pose[0] += math.sin(heading) * (sticks.forward / 100) * elapsed
        pose[1] += math.cos(heading) * (sticks.forward / 100) * elapsed
        pose[3] += (sticks.turn / 100) * 90 * elapsed
        pose[3] = (pose[3] + 180) % 360 - 180

        frame = np.full((size, size, 3), 245, dtype=np.uint8)
        for row in range(cells.shape[0]):
            for column in range(cells.shape[1]):
                if cells[row, column] != 0:
                    x = int(column * scale)
                    y = int((cells.shape[0] - 1 - row) * scale)
                    cv2.rectangle(frame, (x, y), (x + int(scale), y + int(scale)), (80, 80, 80), -1)

        if planner.path:
            pixels = [(int(p[0] * scale), int(size - p[1] * scale)) for p in planner.path]
            cv2.polylines(frame, [np.array(pixels, dtype=np.int32)], False, (220, 140, 0), 2)

        px, py = int(person[0] * scale), int(size - person[1] * scale)
        cv2.circle(frame, (px, py), 8, (0, 0, 220), -1)
        dx = px + int(person[2] * 30)
        dy = py - int(person[3] * 30)
        cv2.arrowedLine(frame, (px, py), (dx, dy), (0, 0, 220), 2)

        gx, gy = int(goal[0] * scale), int(size - goal[1] * scale)
        cv2.circle(frame, (gx, gy), 7, (0, 180, 0), 2)
        rx, ry = int(pose[0] * scale), int(size - pose[1] * scale)
        cv2.circle(frame, (rx, ry), 7, (220, 60, 40), -1)
        heading_rad = math.radians(pose[3])
        cv2.line(
            frame, (rx, ry),
            (int(rx + math.sin(heading_rad) * 18), int(ry - math.cos(heading_rad) * 18)),
            (220, 60, 40), 3,
        )
        cv2.rectangle(frame, (8, 8), (690, 52), (35, 35, 35), -1)
        cv2.putText(frame, f"{status}: {reason}", (18, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1)

        cv2.imshow(window, frame)
        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q")):
            break
    cv2.destroyWindow(window)


if __name__ == "__main__":
    _main_demo()
