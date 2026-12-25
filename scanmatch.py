"""Corrects drift by lining up walls the drone has seen before.

A Tello has no GPS, so its position slowly drifts. Walls don't move. So this remembers where
the walls were in a few earlier views, and shifts the drone until the walls it sees now
land on them.

It compares with exact points from old views, not with the map grid. Matching the grid was
tried first and made things worse: each picture landed a little inside the wall, the wall
then grew there, and the map slowly crept away.
"""

import math

import numpy as np

from occupancy import OccupancyMap

NEW_VIEW_METRES, NEW_VIEW_DEGREES = 0.6, 30.0  # remember a view when it's this different
COMPARE = 6  # the oldest views that overlap; old ones have drifted least
SIDE = 0.03  # metres a wall point is usually off by
TRUST = 0.25  # neighbouring points repeat the same information, so count them as less
DRIFT = (0.05, 0.05, 1.2)  # how much metres and degrees can be off between pictures
FOLLOW = 0.1  # how much of each correction to use; drift is slow and bad matches are sudden
MOST = (0.5, 12.0)  # a bigger correction in one go is more likely a mistake


def _wrap(degrees):
    return (degrees + 180.0) % 360.0 - 180.0


class WallMatcher:
    def __init__(self):
        self.fix = np.zeros(3)  # x, y and degrees to add to the measured position
        self.views = []  # (x, y, heading, wall points, which way each wall faces)

    def apply(self, pose):
        return (pose[0] + self.fix[0], pose[1] + self.fix[1], pose[2],
                (pose[3] + self.fix[2]) % 360.0)

    @staticmethod
    def _walls(depth_map, moving):
        """Wall points as (right, ahead), and the direction each piece of wall faces."""
        near, across = OccupancyMap._scan(np.asarray(depth_map), moving)
        points = np.column_stack((near * across, near))[near <= 5.0]
        if len(points) < 12:
            return np.zeros((0, 2)), np.zeros((0, 2))
        along = points[6:] - points[:-6]  # the wall's direction, from the points either side
        length = np.hypot(*along.T)
        middle = points[3:-3]
        # Leave out edges, where the points either side belong to different things.
        bend = np.hypot(*(middle - (points[6:] + points[:-6]) / 2).T)
        good = (length > 0.02) & (length < 0.12 + 0.15 * middle[:, 1]) & (bend < 0.05)
        facing = np.column_stack((-along[:, 1], along[:, 0])) / np.maximum(length, 1e-9)[:, None]
        return middle[good], facing[good]

    @staticmethod
    def _turned(points, heading):
        """(right, ahead) from the drone to directions on the map."""
        angle = math.radians(heading)
        sin, cos = math.sin(angle), math.cos(angle)
        return points @ np.array(((cos, -sin), (sin, cos)))

    def correct(self, depth_map, pose, moving=()):
        """Update the correction from one depth picture. Returns the corrected pose."""
        if not all(math.isfinite(value) for value in pose):
            return pose
        x, y, _, heading = self.apply(pose)
        points, facing = self._walls(depth_map, moving)
        if len(points) < 30:
            return self.apply(pose)
        old = [view for view in self.views
               if math.dist(view[:2], (x, y)) < 2.5 and abs(_wrap(view[2] - heading)) < 55][:COMPARE]
        change = None
        # Usually it is nearly right already. If that fails it may have turned further than
        # it thinks, so try a few other headings and keep the best fit.
        for starts in ((0.0,), (-4.0, 4.0, -8.0, 8.0)):
            tries = [self._line_up(points, facing, (x, y, heading), old, start)
                     for start in starts] if old else []
            tries = [found for found in tries if found is not None]
            if tries:
                change = min(tries, key=lambda found: found[1])[0]
                break
        if change is not None:
            # All of it at once would let small mistakes add up: hovering beside a plain wall,
            # it crept along that wall by over 2 metres.
            self.fix = self.fix + FOLLOW * change
            self.fix[2] = _wrap(self.fix[2])
            x, y, _, heading = self.apply(pose)
        # Remember this view, but not one it should have recognised and didn't.
        if (not old or change is not None) and not any(
                math.dist(view[:2], (x, y)) < NEW_VIEW_METRES
                and abs(_wrap(view[2] - heading)) < NEW_VIEW_DEGREES for view in self.views):
            self.views.append((x, y, heading, self._turned(points, heading) + (x, y),
                               self._turned(facing, heading)))
        return self.apply(pose)

    def _line_up(self, points, facing, guess, old, start=0.0):
        """The shift and turn that puts these points on the old walls, and how badly it fits."""
        walls, walls_face = (np.concatenate([view[k] for view in old]) for k in (3, 4))
        change = np.array((0.0, 0.0, start))
        prior = np.diag(1 / np.square(DRIFT))
        for reach in (0.5, 0.5, 0.4, 0.3, 0.2, 0.15, 0.12, 0.12):
            heading = guess[2] + change[2]
            spread = self._turned(points, heading)
            now = spread + np.array(guess[:2]) + change[:2]
            # Squared distances in float32, because this is most of the work.
            across, along = (now[:, None, k].astype(np.float32) - walls[None, :, k].astype(np.float32)
                             for k in (0, 1))
            gaps = across * across + along * along
            closest = gaps.argmin(axis=1)
            face = walls_face[closest]
            same_way = (self._turned(facing, heading) * face).sum(axis=1) > 0.9
            use = (gaps[np.arange(len(now)), closest] < reach ** 2) & same_way
            if use.sum() < max(20, 0.3 * len(points)):
                return None
            face, spread = face[use], spread[use]
            # Only the distance to the wall counts, not the place along it. So in a plain
            # corridor it corrects sideways, and leaves the direction it can't know alone.
            off = ((now[use] - walls[closest[use]]) * face).sum(axis=1)
            by_degree = math.radians(1) * (spread[:, 1] * face[:, 0] - spread[:, 0] * face[:, 1])
            slope = np.column_stack((face, by_degree))
            weight = TRUST / SIDE ** 2 * np.minimum(1, 0.05 / np.maximum(np.abs(off), 1e-6))
            pull = slope.T @ (slope * weight[:, None]) + prior
            change = change - np.linalg.solve(pull, slope.T @ (off * weight) + prior @ change)
        if (np.median(np.abs(off)) > 0.06 or np.hypot(*change[:2]) > MOST[0]
                or abs(change[2]) > MOST[1]):
            return None
        return change, float(np.median(np.abs(off)) + 0.1 * (1 - use.mean()))
