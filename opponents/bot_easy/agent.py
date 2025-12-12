"""
Easy Bot - простой бот, едет вперёд и случайно поворачивает.
Уровень сложности: ЛЁГКИЙ
"""

import numpy as np
from core.base_agent import BaseAgent


class EasyBot(BaseAgent):
    """Простой бот - базовое поведение."""

    def __init__(self):
        super().__init__(name="EasyBot")
        self.turn_timer = 0
        self.turn_direction = 0

    def reset(self):
        self.turn_timer = 0
        self.turn_direction = 0

    def act(self, observation: dict) -> np.ndarray:
        state = observation['state']

        # Случайные повороты
        if self.turn_timer <= 0:
            self.turn_timer = np.random.randint(30, 100)
            self.turn_direction = np.random.uniform(-0.5, 0.5)
        self.turn_timer -= 1

        # Просто едем вперёд
        throttle = 0.6
        brake = 0.0
        steering = self.turn_direction
        shoot = 0.0  # EasyBot не умеет стрелять

        return np.array([throttle, brake, steering, shoot], dtype=np.float32)


def load_agent() -> BaseAgent:
    return EasyBot()
