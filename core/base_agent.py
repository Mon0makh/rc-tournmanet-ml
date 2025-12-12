"""
Базовый класс агента для Car Arena.
Студенты должны наследоваться от BaseAgent и реализовать метод act().

Для обучения агента студент должен переопределить методы:
    - train(env, timesteps) - основной цикл обучения
    - save(path) - сохранение весов модели
    - load(path) - загрузка весов модели
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional


class BaseAgent(ABC):
    """
    Базовый класс агента для управления машинкой.

    НАБЛЮДЕНИЯ (observation):
        observation = {
            'rgb': np.ndarray (50, 85, 3),    # RGB изображение с камеры
            'depth': np.ndarray (50, 85),      # Карта глубины (расстояние до объектов)
            'state': np.ndarray (19,)          # Вектор состояния
        }

        Вектор state содержит:
            [0]  energy          - энергия [0, 1]
            [1]  score           - счёт [0, 1] (относительно WIN_SCORE=200)
            [2]  vx              - скорость по X [-1, 1]
            [3]  vy              - скорость по Y [-1, 1]
            [4]  vz              - скорость по Z [-1, 1]
            [5]  roll            - крен [-1, 1]
            [6]  pitch           - тангаж [-1, 1]
            [7]  yaw             - рыскание [-1, 1]
            [8]  compass         - угол от севера [-1, 1]
            [9]  dist_to_center  - расстояние до центра арены [0, 1]
            [10] center_forward  - центр впереди? [-1, 1] (1=впереди, -1=сзади)
            [11] center_right    - центр справа? [-1, 1] (1=справа, -1=слева)
            [12] gravity_forward - наклон вперёд [-1, 1]
            [13] gravity_right   - наклон вбок [-1, 1]
            [14] gravity_up      - вертикаль [-1, 1]
            [15] speed           - текущая скорость [0, 1]
            [16] accel_forward   - ускорение вперёд [-1, 1]
            [17] accel_right     - ускорение вправо [-1, 1]
            [18] accel_up        - ускорение вверх [-1, 1]

    ДЕЙСТВИЯ (action):
        action = np.ndarray (3,) - [throttle, brake, steering]
            throttle: [0, 1]  - газ (0=нет газа, 1=полный газ)
            brake:    [0, 1]  - тормоз/задний ход
            steering: [-1, 1] - руль (-1=влево, 1=вправо)

    ПРАВИЛА ИГРЫ:
        - Цель: набрать 200 очков первым или остаться последним живым
        - Ромб: +20 очков, +20 энергии (70%)
        - Пирамида: +50 очков, +50 энергии (20%)
        - Перевёрнутая пирамида (ловушка): -30 энергии (10%)
        - Столкновение с другой машиной: урон обоим + отскок
        - Энергия = 0 → машинка погибает
        - Карта тороидальная (без границ)
    """

    def __init__(self, name: str = "BaseAgent"):
        """
        Инициализация агента.

        Args:
            name: Имя агента (отображается в турнире)
        """
        self.name = name

    @abstractmethod
    def act(self, observation: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Выбор действия на основе наблюдения.

        Args:
            observation: {'rgb': array, 'depth': array, 'state': array}

        Returns:
            action: np.ndarray [throttle, brake, steering]
        """
        pass

    def reset(self) -> None:
        """
        Сброс состояния агента в начале эпизода.
        Переопределите, если агент имеет внутреннее состояние.
        """
        pass

    def load_weights(self, path: str) -> None:
        """
        Загрузка весов модели (deprecated, используйте load()).

        Args:
            path: Путь к файлу весов
        """
        self.load(path)

    # =========================================================================
    # МЕТОДЫ ОБУЧЕНИЯ - переопределите в своём агенте!
    # =========================================================================

    def train(self, env, timesteps: int, **kwargs) -> Dict[str, Any]:
        """
        Основной метод обучения агента.

        Студент должен переопределить этот метод и реализовать свой
        алгоритм обучения (PPO, A2C, DQN, или собственный).

        Args:
            env: Gym-совместимая среда (CarArenaGymEnv)
            timesteps: Количество шагов обучения
            **kwargs: Дополнительные параметры

        Returns:
            Dict с метриками обучения (rewards, losses, etc.)

        Example:
            ```python
            def train(self, env, timesteps, **kwargs):
                # Ваш алгоритм обучения
                for step in range(timesteps):
                    obs, _ = env.reset()
                    done = False
                    while not done:
                        action = self.act({'state': obs})
                        obs, reward, terminated, truncated, info = env.step(action)
                        done = terminated or truncated
                        # Обновление весов модели...
                return {'mean_reward': mean_reward}
            ```
        """
        raise NotImplementedError(
            f"Агент {self.name} не реализовал метод train()!\n"
            "Переопределите этот метод для обучения вашей модели."
        )

    def save(self, path: str) -> None:
        """
        Сохранение весов обученной модели.

        Args:
            path: Путь для сохранения (без расширения)

        Example:
            ```python
            def save(self, path):
                torch.save(self.model.state_dict(), f"{path}.pth")
            ```
        """
        raise NotImplementedError(
            f"Агент {self.name} не реализовал метод save()!\n"
            "Переопределите этот метод для сохранения весов модели."
        )

    def load(self, path: str) -> bool:
        """
        Загрузка весов модели.

        Args:
            path: Путь к файлу весов

        Returns:
            True если загрузка успешна, False иначе

        Example:
            ```python
            def load(self, path):
                if os.path.exists(f"{path}.pth"):
                    self.model.load_state_dict(torch.load(f"{path}.pth"))
                    return True
                return False
            ```
        """
        # По умолчанию ничего не загружаем (для агентов без обучения)
        return False

    def get_training_config(self) -> Dict[str, Any]:
        """
        Возвращает конфигурацию обучения агента.

        Переопределите для отображения гиперпараметров.

        Returns:
            Dict с гиперпараметрами
        """
        return {"algorithm": "not specified"}


class RandomAgent(BaseAgent):
    """Пример: случайный агент."""

    def __init__(self, name: str = "RandomAgent"):
        super().__init__(name)

    def act(self, observation: Dict[str, np.ndarray]) -> np.ndarray:
        return np.array([
            np.random.uniform(0, 1),      # throttle
            np.random.uniform(0, 0.3),    # brake
            np.random.uniform(-1, 1)      # steering
        ], dtype=np.float32)


class ForwardAgent(BaseAgent):
    """Пример: агент, который просто едет вперёд."""

    def __init__(self, name: str = "ForwardAgent"):
        super().__init__(name)

    def act(self, observation: Dict[str, np.ndarray]) -> np.ndarray:
        return np.array([0.7, 0.0, 0.0], dtype=np.float32)
