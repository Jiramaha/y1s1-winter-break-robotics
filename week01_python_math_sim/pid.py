from dataclasses import dataclass
import math
import numpy as np

@dataclass
class PIDGains:
    Kp: float
    Ki: float
    Kd: float

class PIDController:
    def __init__(
        self,
        gains: PIDGains,
        max_integral: float | None = 5.0,
    ) -> None:
        self.gains = gains
        self._integral = 0.0
        self.max_integral = max_integral
        self._prev_measured: float | None = None

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_measured = None

    def update(self, target: float, measured: float, dt: float) -> float:
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be a finite positive number")

        error = float(target - measured)
        error = (error + np.pi) % (2.0 * np.pi) - np.pi

        p_err = self.gains.Kp * error

        self._integral += error * dt
        if self.max_integral is not None:
            self._integral = float(np.clip(self._integral, -self.max_integral, self.max_integral))
        i_err = self.gains.Ki * self._integral

        if self._prev_measured is None:
            d_err = 0.0
        else:
            d_err = -self.gains.Kd * (measured - self._prev_measured) / dt
        self._prev_measured = measured

        output = p_err + i_err + d_err
        return float(output)