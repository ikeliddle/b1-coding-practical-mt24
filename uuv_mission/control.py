import numpy as np
from dataclasses import dataclass


@dataclass
class PDController:
    """Simple discrete-time PD controller.

    u[t] = Kp * e[t] + Kd * (e[t] - e[t-1])
    """
    Kp: float = 0.15
    Kd: float = 0.6

    def __post_init__(self):
        self.prev_error = 0.0

    def reset(self):
        self.prev_error = 0.0

    def control(self, reference: float, observation: float) -> float:
        """Compute control action given scalar reference and observation."""
        error = reference - observation
        derivative = error - self.prev_error
        u = self.Kp * error + self.Kd * derivative
        self.prev_error = error
        return float(u)
