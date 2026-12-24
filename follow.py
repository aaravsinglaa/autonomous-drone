"""Turns a face's position in the picture into drone stick movements."""
from typing import NamedTuple

FACE_WIDTH = 0.15  # how wide the face should look, as a share of the picture
FACE_HEIGHT_LINE = 0.4  # keep the face a little above the middle
MAX_TURN, MAX_CLIMB, MAX_FORWARD = 50, 30, 25  # percent of full stick


class Sticks(NamedTuple):
    """Same order the drone uses. All zero means hover."""

    sideways: int = 0
    forward: int = 0
    climb: int = 0
    turn: int = 0


def push(error, dead_zone, full_at, limit):
    """Stick position for an error: none when close enough, stronger when further off."""
    if abs(error) <= dead_zone:
        return 0
    strength = min(1, (abs(error) - dead_zone) / (full_at - dead_zone))
    return round(strength * limit) * (1 if error > 0 else -1)


def steer(face, picture_width, picture_height, face_width=FACE_WIDTH):
    """Work out how to move so the face stays centred at a set distance."""
    if face is None:
        return Sticks()
    x, y, width, height = face
    right_of_centre = (x + width / 2) / picture_width - 0.5
    above_line = FACE_HEIGHT_LINE - (y + height / 2) / picture_height
    too_far = (face_width - width / picture_width) / face_width
    return Sticks(
        forward=push(too_far, 0.2, 0.7, MAX_FORWARD),
        climb=push(above_line, 0.08, 0.35, MAX_CLIMB),
        turn=push(right_of_centre, 0.06, 0.4, MAX_TURN),
    )


def describe(sticks):
    """Say the movement in words, for the screen."""
    words = [
        ("turn right", "turn left", sticks.turn),
        ("climb", "sink", sticks.climb),
        ("forward", "back", sticks.forward),
    ]
    moves = [f"{plus if value > 0 else minus} {abs(value)}" for plus, minus, value in words if value]
    return ", ".join(moves) or "hover"
