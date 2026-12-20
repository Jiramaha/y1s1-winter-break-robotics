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
    ) -> None:
        self.gains = gains
        self._integral = 0.0
        self._prev_error: float | None = None

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_error = None

    def update(self, target: float, measured: float, dt: float) -> float:
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be a finite positive number")

        error = float(target - measured)

        p_err = self.gains.Kp * error

        self._integral += error * dt
        i_err = self.gains.Ki * self._integral

        if self._prev_measurement is None: d_err = 0.0
        else: d_err = self.gains.Kd * (error - self._prev_error) / dt
        self._prev_error = error

        output = p_err + i_err + d_err
        return float(output)