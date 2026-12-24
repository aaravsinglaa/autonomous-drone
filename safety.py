"""Independent safety limits for drone stick commands."""

import math

from follow import Sticks


class Safety:
    def __init__(self):
        self.reset()

    def reset(self):
        """Clear a latched landing and return to the no-movement stick state."""
        self._landed = False
        self._previous = Sticks()

    @staticmethod
    def _valid_number(value):
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )

    def _limited_sticks(self, sticks, height=None):
        requested = (
            sticks.sideways,
            sticks.forward,
            sticks.climb,
            sticks.turn,
        )
        limited = []

        for name, value in zip(
            ("sideways", "forward", "climb", "turn"),
            requested,
        ):
            if not self._valid_number(value):
                value = 0
            target = max(-40, min(40, value))

            if name == "climb" and height is not None:
                if height > 250:
                    target = -10
                elif height > 200:
                    target = min(0, target)

            previous = getattr(self._previous, name)
            if previous * target < 0:
                previous = 0  # stop at once before going the other way
            if target == 0:
                result = 0
            else:
                result = max(previous - 15, min(previous + 15, target))
            limited.append(round(result))

        result = Sticks(*limited)
        self._previous = result
        return result

    def check(self, sticks, battery, height_cm, last_signal, now):
        """Return (safe sticks, action, reason)."""
        if self._landed:
            self._previous = Sticks()
            return Sticks(), "land", "Landing latched; call reset() to clear."

        battery_valid = self._valid_number(battery) and 0 <= battery <= 100
        height_valid = self._valid_number(height_cm) and height_cm >= 0

        if not isinstance(sticks, Sticks):
            sticks = Sticks()

        battery_reason = ""
        if battery_valid and battery < 25:
            battery_reason = "Battery is below 25%; "

        if battery_valid and battery < 15:
            self._landed = True
            self._previous = Sticks()
            return (
                Sticks(),
                "land",
                battery_reason + "battery is below 15%; landing.",
            )

        signal_valid = (
            self._valid_number(last_signal)
            and self._valid_number(now)
            and now >= last_signal
        )
        signal_age = now - last_signal if signal_valid else None

        if signal_valid and signal_age >= 5:
            self._landed = True
            self._previous = Sticks()
            return (
                Sticks(),
                "land",
                battery_reason + "No signal for 5 seconds; landing.",
            )

        if signal_valid and signal_age >= 1:
            self._previous = Sticks()
            return (
                Sticks(),
                "hover",
                battery_reason + "No signal for 1 second; hovering.",
            )

        if not battery_valid or not height_valid:
            missing = []
            if not battery_valid:
                missing.append("battery")
            if not height_valid:
                missing.append("height")
            self._previous = Sticks()
            return (
                Sticks(),
                "hover",
                "Missing or impossible " + " and ".join(missing) + "; hovering.",
            )

        if signal_age is None:
            self._previous = Sticks()
            return (
                Sticks(),
                "hover",
                battery_reason + "Signal time is missing or impossible; hovering.",
            )

        safe_sticks = self._limited_sticks(sticks, height_cm)
        if height_cm > 250:
            return safe_sticks, None, battery_reason + "Above 250 cm; sinking slowly."
        if height_cm > 200:
            return safe_sticks, None, battery_reason + "Above 200 cm; climbing disabled."
        if battery_reason:
            return safe_sticks, None, battery_reason.rstrip("; ")
        return safe_sticks, None, "Safe."
