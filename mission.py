"""Logic for finding a named object and hovering near it."""

import math

from follow import FACE_HEIGHT_LINE, Sticks, steer


SCAN = "SCAN"
CONFIRM = "CONFIRM"
APPROACH = "APPROACH"
ARRIVED = "ARRIVED"
NOT_FOUND = "NOT_FOUND"
STOPPED = "STOPPED"

SCAN_TURN_SECONDS = 1.0
SCAN_HOLD_SECONDS = 2.0
SCAN_SEGMENTS = 8
CONFIRM_COUNT = 3
CONFIRM_POSITION_TOLERANCE = 0.15
CONFIRM_SIZE_TOLERANCE = 0.25
ARRIVED_WIDTH = 0.28
ARRIVED_CENTER_TOLERANCE_X = 0.06
ARRIVED_CENTER_TOLERANCE_Y = 0.12
APPROACH_WIDTH = 0.4  # steer() stops a little short, so aim closer than ARRIVED_WIDTH
CONFIRM_SECONDS = 3.0  # go back to searching if nothing new backs up a sighting
SAFE_METRES = 1.0
BLOCKED_SECONDS = 1.0  # how long the way must stay blocked before calling it arrived
LOST_SECONDS = 3.0
MISSION_SECONDS = 180.0
SIGHTING_AGE_SECONDS = 1.0
STILL_AGE_SECONDS = 2.0  # while hovering to look, a slower answer is still good
SCAN_LIMIT_SECONDS = 6.0  # longest wait for the finder to answer at each stop
MIN_SCORE = 0.2  # the same as the finder


class FindMission:
    def __init__(self, description):
        self.description = str(description)
        self.state = SCAN
        self.reason = "Scanning for " + self.description + "."
        self.started_at = None
        self._stopped = False

        self._scan_phase = "turn"
        self._scan_phase_since = None
        self._scan_segments = 0

        self._confirm_sightings = []
        self._last_seen = None
        self._last_picture = None  # time of the last sighting counted
        self._blocked_since = None

    def _valid_sighting(self, sighting, sighting_time, width, height, now):
        if sighting is None or sighting_time is None:
            return None
        if not isinstance(sighting, (tuple, list)) or len(sighting) != 5:
            return None

        values = sighting[:5]
        if not all(isinstance(value, (int, float)) and
                   not isinstance(value, bool) and math.isfinite(value)
                   for value in values):
            return None
        if not all(isinstance(value, (int, float)) and
                   not isinstance(value, bool) and math.isfinite(value)
                   for value in (sighting_time, now, width, height)):
            return None

        x, y, box_width, box_height, score = values
        age = now - sighting_time
        limit = SIGHTING_AGE_SECONDS if self.state == APPROACH else STILL_AGE_SECONDS
        if age < 0 or age > limit:
            return None
        if score < MIN_SCORE or box_width <= 0 or box_height <= 0:
            return None
        if width <= 0 or height <= 0:
            return None
        return (x, y, box_width, box_height, score)

    def _same_place(self, first, second, width, height):
        first_x = (first[0] + first[2] / 2) / width
        first_y = (first[1] + first[3] / 2) / height
        second_x = (second[0] + second[2] / 2) / width
        second_y = (second[1] + second[3] / 2) / height
        if abs(first_x - second_x) > CONFIRM_POSITION_TOLERANCE:
            return False
        if abs(first_y - second_y) > CONFIRM_POSITION_TOLERANCE:
            return False

        first_width = first[2] / width
        second_width = second[2] / width
        if abs(first_width - second_width) > CONFIRM_SIZE_TOLERANCE:
            return False
        return True

    def _change_state(self, state, now, reason):
        self.state = state
        self.reason = reason

    def stop(self):
        self.state = STOPPED
        self._stopped = True
        self.reason = "Stopped by the person."
        return Sticks()

    def update(self, sighting, sighting_time, obstacle_metres,
               width, height, now):
        if self.started_at is None:
            self.started_at = now
            self._scan_phase_since = now

        if self._stopped or self.state == STOPPED:
            self.reason = "Stopped by the person."
            return Sticks(), self.state, self.reason

        if self.state in (SCAN, CONFIRM, APPROACH):
            if now - self.started_at >= MISSION_SECONDS:
                self._change_state(
                    NOT_FOUND, now,
                    "Gave up after three minutes.",
                )
                return Sticks(), self.state, self.reason

        valid = self._valid_sighting(
            sighting, sighting_time, width, height, now
        )

        if self.state == SCAN:
            if valid is not None:
                self._confirm_sightings = [valid]
                self._last_picture = sighting_time
                self._last_seen = now
                self._change_state(
                    CONFIRM, now,
                    "First sighting found; confirming.",
                )
                return Sticks(), self.state, self.reason

            if self._scan_phase == "turn":
                if now - self._scan_phase_since >= SCAN_TURN_SECONDS:
                    self._scan_phase = "hold"
                    self._scan_phase_since = now
                    return Sticks(), SCAN, "Turning complete; holding still."
                return Sticks(turn=50), SCAN, "Turning about 45 degrees."

            # Don't turn away until a picture taken while still has been checked.
            held = now - self._scan_phase_since
            looked = (sighting_time is not None
                      and sighting_time >= self._scan_phase_since)
            if held >= (SCAN_HOLD_SECONDS if looked else SCAN_LIMIT_SECONDS):
                self._scan_segments += 1
                if self._scan_segments >= SCAN_SEGMENTS:
                    self._change_state(
                        NOT_FOUND, now,
                        "Completed a full circle without finding "
                        + self.description + ".",
                    )
                    return Sticks(), self.state, self.reason
                self._scan_phase = "turn"
                self._scan_phase_since = now
                return Sticks(turn=50), SCAN, "Turning about 45 degrees."
            return Sticks(), SCAN, "Holding still to look."

        if self.state == CONFIRM:
            # The finder keeps returning its latest answer, so the same picture
            # arrives many times. Only a new picture counts as another sighting.
            if valid is None or sighting_time <= self._last_picture:
                if now - self._last_seen >= CONFIRM_SECONDS:
                    self._confirm_sightings = []
                    self._scan_phase = "hold"
                    self._scan_phase_since = now
                    self._change_state(
                        SCAN, now, "That sighting didn't hold up; searching on.")
                    return Sticks(), SCAN, self.reason
                return Sticks(), CONFIRM, "Waiting for confirming sightings."
            self._last_picture = sighting_time
            self._last_seen = now

            if self._confirm_sightings:
                if not self._same_place(
                        self._confirm_sightings[0], valid, width, height):
                    self._confirm_sightings = [valid]
                    return Sticks(), CONFIRM, "A false sighting was ignored."

            if not self._confirm_sightings:
                self._confirm_sightings = [valid]
            else:
                self._confirm_sightings.append(valid)

            if len(self._confirm_sightings) >= CONFIRM_COUNT:
                self._blocked_since = None
                self._change_state(
                    APPROACH, now,
                    "Three sightings agreed; approaching.",
                )
                # Move from the next update, once the way ahead has been checked.
                return Sticks(), APPROACH, self.reason

            count = len(self._confirm_sightings)
            return (
                Sticks(),
                CONFIRM,
                "Confirmed " + str(count) + " of 3 sightings.",
            )

        if self.state == APPROACH:
            known = (
                isinstance(obstacle_metres, (int, float))
                and not isinstance(obstacle_metres, bool)
                and math.isfinite(obstacle_metres)
                and obstacle_metres > 0
            )
            blocked = known and obstacle_metres < SAFE_METRES
            if not blocked:
                self._blocked_since = None

            if valid is not None:
                self._last_seen = now
                centre_x = (valid[0] + valid[2] / 2) / width - 0.5
                centre_y = (valid[1] + valid[3] / 2) / height - FACE_HEIGHT_LINE
                centred = (abs(centre_x) <= ARRIVED_CENTER_TOLERANCE_X and
                           abs(centre_y) <= ARRIVED_CENTER_TOLERANCE_Y)
                if centred and valid[2] / width >= ARRIVED_WIDTH:
                    self._change_state(
                        ARRIVED, now,
                        "Arrived; hovering. Ask the person to confirm.",
                    )
                    return Sticks(), ARRIVED, self.reason

                sticks = steer(valid[:4], width, height, APPROACH_WIDTH)
                if blocked:
                    # Small things never look big, so "as close as is safe" counts too.
                    if self._blocked_since is None:
                        self._blocked_since = now
                    if centred and now - self._blocked_since >= BLOCKED_SECONDS:
                        self._change_state(
                            ARRIVED, now,
                            "As close as is safe; hovering. Ask the person to confirm.",
                        )
                        return Sticks(), ARRIVED, self.reason
                    return (sticks._replace(forward=min(0, sticks.forward)),
                            APPROACH, "Something is under 1 metre ahead; not moving closer.")
                if not known:
                    return (sticks._replace(forward=min(0, sticks.forward)),
                            APPROACH, "Not moving closer; the distance ahead is unknown.")
                return (
                    sticks, APPROACH,
                    "Centring " + self.description + " and moving closer.",
                )

            if self._last_seen is not None and now - self._last_seen >= LOST_SECONDS:
                self._confirm_sightings = []
                self._scan_phase = "turn"
                self._scan_phase_since = now
                self._scan_segments = 0
                self._change_state(
                    SCAN, now,
                    "Sightings lost for 3 seconds; scanning again.",
                )
                return Sticks(turn=50), SCAN, self.reason
            return (
                Sticks(),
                APPROACH,
                "Waiting for " + self.description + "; sighting lost.",
            )

        if self.state == ARRIVED:
            return Sticks(), ARRIVED, self.reason

        if self.state == NOT_FOUND:
            return Sticks(), NOT_FOUND, self.reason

        return Sticks(), self.state, self.reason
