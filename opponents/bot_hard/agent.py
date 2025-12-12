"""
Hard Bot - продвинутый бот с анализом всех сенсоров.
Уровень сложности: СЛОЖНЫЙ
"""

import numpy as np
from core.base_agent import BaseAgent


class HardBot(BaseAgent):
    """Продвинутый бот - использует все сенсоры и стратегии."""

    def __init__(self):
        super().__init__(name="HardBot")
        self.stuck_counter = 0
        self.reverse_timer = 0
        self.explore_timer = 0
        self.explore_direction = 0
        self.prev_score = 0

    def reset(self):
        self.stuck_counter = 0
        self.reverse_timer = 0
        self.explore_timer = 0
        self.explore_direction = 0
        self.prev_score = 0

    def act(self, observation: dict) -> np.ndarray:
        state = observation['state']
        depth = observation['depth']
        grayscale = observation['grayscale']  # Чёрно-белое изображение (50, 85)

        # Парсинг состояния
        energy = state[0]
        score = state[1]
        speed = state[15]
        accel_fwd = state[16]
        center_forward = state[10]
        center_right = state[11]
        dist_to_center = state[9]

        # Новые параметры для стрельбы
        ammo = state[19] if len(state) > 19 else 0  # Патроны [0, 1]
        can_shoot = state[20] if len(state) > 20 else 0  # Можно стрелять

        # Детекция прогресса
        score_progress = score - self.prev_score
        self.prev_score = score

        # Детекция застревания
        if speed < 0.15 and accel_fwd < 0.1:
            self.stuck_counter += 1
        else:
            self.stuck_counter = max(0, self.stuck_counter - 1)

        # Задний ход при застревании
        if self.stuck_counter > 15:
            self.reverse_timer = 25
            self.stuck_counter = 0
            self.explore_direction = np.random.choice([-1, 1])

        if self.reverse_timer > 0:
            self.reverse_timer -= 1
            return np.array([0.0, 0.9, self.explore_direction * 0.8], dtype=np.float32)

        # Анализ изображения - поиск белых кристаллов
        gray = grayscale  # Уже grayscale (50, 85)
        h, w = gray.shape

        # Разбиваем на секторы
        left = gray[:, :w//3]
        center = gray[:, w//3:2*w//3]
        right = gray[:, 2*w//3:]

        # Ищем яркие пиксели (кристаллы белые)
        threshold = 200
        left_bright = (left > threshold).sum()
        center_bright = (center > threshold).sum()
        right_bright = (right > threshold).sum()

        # Также анализируем depth
        depth_left = depth[:, :w//3]
        depth_center = depth[:, w//3:2*w//3]
        depth_right = depth[:, 2*w//3:]

        # Комбинируем: яркость / расстояние = привлекательность
        eps = 0.1
        attract_left = left_bright / (depth_left.mean() + eps)
        attract_center = center_bright / (depth_center.mean() + eps)
        attract_right = right_bright / (depth_right.mean() + eps)

        max_attract = max(attract_left, attract_center, attract_right)

        if max_attract > 10:  # Есть интересная цель
            if attract_left == max_attract:
                steering = -0.7
            elif attract_right == max_attract:
                steering = 0.7
            else:
                steering = 0.0
            throttle = 0.85
        else:
            # Режим исследования - движение к центру если далеко
            if dist_to_center > 0.5:
                # Поворачиваем к центру
                if abs(center_right) > 0.1:
                    steering = np.clip(center_right * 2, -1, 1)
                else:
                    steering = np.clip(center_forward * 0.5, -0.5, 0.5)
            else:
                # Случайное исследование
                self.explore_timer -= 1
                if self.explore_timer <= 0:
                    self.explore_timer = np.random.randint(50, 150)
                    self.explore_direction = np.random.uniform(-0.6, 0.6)
                steering = self.explore_direction

            throttle = 0.75

        # Экономия энергии при низком уровне
        if energy < 0.3:
            throttle *= 0.7

        brake = 0.0

        # Логика стрельбы: стреляем если есть патроны и видим что-то в центре
        shoot = 0.0
        if ammo > 0 and can_shoot > 0.5:
            # Стреляем если видим объект близко в центре экрана
            center_depth = depth[:, w//3:2*w//3]
            if center_depth.min() < 5.0:  # Объект ближе 5 метров
                shoot = 1.0

        return np.array([throttle, brake, steering, shoot], dtype=np.float32)


def load_agent() -> BaseAgent:
    return HardBot()
