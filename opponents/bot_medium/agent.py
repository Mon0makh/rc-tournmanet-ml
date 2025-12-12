"""
Medium Bot - бот среднего уровня, ищет кристаллы по depth карте.
Уровень сложности: СРЕДНИЙ
"""

import numpy as np
from core.base_agent import BaseAgent


class MediumBot(BaseAgent):
    """Бот среднего уровня - использует depth для поиска объектов."""

    def __init__(self):
        super().__init__(name="MediumBot")
        self.stuck_counter = 0
        self.reverse_timer = 0

    def reset(self):
        self.stuck_counter = 0
        self.reverse_timer = 0

    def act(self, observation: dict) -> np.ndarray:
        state = observation['state']
        depth = observation['depth']

        speed = state[15]
        energy = state[0]

        # Проверка застревания
        if speed < 0.1:
            self.stuck_counter += 1
        else:
            self.stuck_counter = 0

        # Если застряли - задний ход
        if self.stuck_counter > 20:
            self.reverse_timer = 30
            self.stuck_counter = 0

        if self.reverse_timer > 0:
            self.reverse_timer -= 1
            return np.array([0.0, 0.8, np.random.uniform(-1, 1), 0.0], dtype=np.float32)

        # Анализ depth карты - ищем близкие объекты (кристаллы)
        h, w = depth.shape
        left_region = depth[:, :w//3].mean()
        center_region = depth[:, w//3:2*w//3].mean()
        right_region = depth[:, 2*w//3:].mean()

        # Ближайший объект = меньшая глубина
        min_depth = min(left_region, center_region, right_region)

        if min_depth < 5.0:  # Есть близкий объект
            if left_region == min_depth:
                steering = -0.6
            elif right_region == min_depth:
                steering = 0.6
            else:
                steering = 0.0
        else:
            # Случайное исследование
            steering = np.sin(self.stuck_counter * 0.05) * 0.3

        throttle = 0.7
        brake = 0.0
        shoot = 0.0  # MediumBot не умеет стрелять

        return np.array([throttle, brake, steering, shoot], dtype=np.float32)


def load_agent() -> BaseAgent:
    return MediumBot()
