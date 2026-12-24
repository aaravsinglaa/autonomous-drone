"""Decides what the drone should do, from voice commands, hand signals and your face.

It knows nothing about cameras, microphones or the drone, so it is easy to test.
"""
from follow import Sticks, steer

LANDED, HOVER, FOLLOW, COME_BACK, SPIN, LANDING, HAND_LANDING = (
    "landed", "hover", "follow", "come back", "spin", "landing", "land on hand",
)
CLOSE_FACE = 0.28  # "come back" ends when the face is this wide in the picture
LOST_SECONDS = 3.0  # give up and hover if the face is gone for this long
SPIN_SECONDS = 4.0
HOLD_SECONDS = {"land": 5.0}  # signs that must be held, so closing a hand won't land it
SIGN_GAP = 0.5  # a sign may flicker off for this long and still count as held
LAND_SECONDS = 5.0  # from the pretend drone's highest point


class Brain:
    def __init__(self):
        self.mode = LANDED
        self.since = 0.0
        self.after_spin = HOVER
        self.face_seen = 0.0
        self.sign = None  # the sign being held
        self.sign_since = self.sign_seen = 0.0
        self.sign_used = False
        self.photo_wanted = False

    def _go(self, mode, now):
        self.mode, self.since, self.face_seen = mode, now, now

    def take_off(self, now):
        """Only the keyboard calls this, so a voice or a hand can never start the motors."""
        if self.mode == LANDED:
            self._go(HOVER, now)

    def command(self, name, now):
        """Handle one command: stop, land, land on hand, follow, come back, spin or photo."""
        if name == "photo":
            self.photo_wanted = True
        elif self.mode in (LANDED, LANDING):
            return  # nothing cancels a landing
        elif name == "stop":
            self._go(HOVER, now)
        elif name == "land":
            self._go(LANDING, now)
        elif self.mode == HAND_LANDING:
            return  # only stop or land may interrupt this
        elif name == "land on hand":
            self._go(HAND_LANDING, now)
        elif name == "spin" and self.mode != SPIN:
            self.after_spin = FOLLOW if self.mode == FOLLOW else HOVER
            self._go(SPIN, now)
        elif name in (FOLLOW, COME_BACK):
            self._go(name, now)

    def gesture(self, name, now):
        """Act once per sign, however long it is held. Returns the sign if it acted."""
        if name is None:
            if now - self.sign_seen > SIGN_GAP:
                self.sign = None
            return None
        if name != self.sign or now - self.sign_seen > SIGN_GAP:
            self.sign, self.sign_since, self.sign_used = name, now, False
        self.sign_seen = now
        if self.sign_used or now - self.sign_since < HOLD_SECONDS.get(name, 0):
            return None
        self.sign_used = True
        self.command(name, now)
        return name

    def hold_left(self, now):
        """Seconds until a held sign acts, or 0 if none is waiting."""
        waiting = self.sign in HOLD_SECONDS and not self.sign_used
        if not waiting or self.mode in (LANDED, LANDING, HAND_LANDING):
            return 0
        return max(0, HOLD_SECONDS[self.sign] - (now - self.sign_since))

    def update(self, face, width, height, now):
        """Return the stick movements for this moment."""
        age = now - self.since
        if self.mode in (LANDING, HAND_LANDING):
            if age > LAND_SECONDS:
                self._go(LANDED, now)
        elif self.mode == SPIN:
            if age <= SPIN_SECONDS:
                return Sticks(turn=100)
            self._go(self.after_spin, now)
        elif self.mode in (FOLLOW, COME_BACK):
            if face is not None:
                self.face_seen = now
            elif now - self.face_seen > LOST_SECONDS:
                self._go(HOVER, now)
            if face is not None and self.mode == COME_BACK:
                if face[2] / width >= CLOSE_FACE * 0.8:
                    self._go(HOVER, now)
                    return Sticks()
                return steer(face, width, height, CLOSE_FACE)
            return steer(face, width, height)
        return Sticks()

    def take_photo(self):
        """True once for each photo asked for."""
        wanted, self.photo_wanted = self.photo_wanted, False
        return wanted
