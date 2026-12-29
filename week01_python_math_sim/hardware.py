from dataclasses import dataclass
import numpy as np

class Motor:
    def __init__(self, name: str, max_speed: float) -> None:
        self.name = name
        self.max_speed = max_speed
        self.speed = 0.0

    def set_speed(self, speed: float) -> float:
        self.speed = float(max(-self.max_speed, min(speed, self.max_speed)))
        return self.speed

class Sensor:
    def __init__(self, name: str, noise_std: float = 0.0) -> None:
        self.name = name
        self.noise_std = float(noise_std)

    def read(self, true_value: float, rng: np.random.Generator | None = None) -> float:
        noise = rng.normal(0.0, self.noise_std) if (rng is not None and self.noise_std > 0.0) else 0.0
        return float(true_value + noise)

@dataclass
class JointLimits:
    min_angle: float
    max_angle: float

class RobotJoint:
    def __init__(
        self,
        name: str,
        motor: Motor,
        sensor: Sensor,
        limits: JointLimits,
        initial_angle: float = 0.0,
    ) -> None:
        self.name = name
        self.motor = motor
        self.sensor = sensor
        self.limits = limits
        self.angle = float(max(limits.min_angle, min(initial_angle, limits.max_angle)))
        self.speed = 0.0

    def step(self, command_speed: float, dt: float, rng: np.random.Generator | None = None) -> float:
        if dt <= 0:
            raise ValueError("dt must be positive")
        
        self.speed = self.motor.set_speed(command_speed)
        self.angle += self.speed * dt

        if not self.limits.min_angle <= self.angle <= self.limits.max_angle:
            self.speed = 0.0
            self.motor.speed = 0.0
            self.angle = float(max(self.limits.min_angle, min(self.angle, self.limits.max_angle)))
        
        return self.sensor.read(self.angle, rng)