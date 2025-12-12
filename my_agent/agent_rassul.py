"""
Агент студента Расула
Использует PPO модель, обученную через Stable-Baselines3

Этот пример показывает как реализовать методы train(), save(), load()
для обучения агента с помощью библиотеки Stable-Baselines3.
"""

import numpy as np
import os
from core.base_agent import BaseAgent
from typing import Dict, Any

# Попытка импорта SB3
try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    import gymnasium as gym
    SB3_AVAILABLE = True
except ImportError:
    SB3_AVAILABLE = False


class SpeedRewardWrapper(gym.Wrapper):
    """Обёртка для добавления награды за движение и стрельбу."""

    def __init__(self, env):
        super().__init__(env)
        self.prev_score = 0
        self.prev_energy = 1.0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.prev_score = 0
        self.prev_energy = 1.0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Бонус за скорость (чтобы машина двигалась)
        speed = info.get('speed', obs[15] if len(obs) > 15 else 0)
        speed_bonus = 0.05 * min(speed, 1.0)  # до +0.05 за скорость

        # Бонус за сбор очков
        current_score = info.get('score', 0)
        score_bonus = 0.1 * (current_score - self.prev_score)
        self.prev_score = current_score

        # Штраф за низкий throttle (чтобы не стоять)
        throttle_penalty = -0.02 if action[0] < 0.3 else 0

        # Бонус за попадание по противнику (если его энергия упала резко)
        # Это можно отслеживать по награде от среды
        hit_bonus = 0.5 if reward > 1.0 else 0  # Среда даёт большую награду за попадание

        shaped_reward = reward + speed_bonus + score_bonus + throttle_penalty + hit_bonus

        return obs, shaped_reward, terminated, truncated, info


class TrainingCallback(BaseCallback):
    """Callback для логирования прогресса обучения."""

    def __init__(self, log_freq: int = 5000, verbose: int = 1):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.episode_rewards = []
        self.current_reward = 0

    def _on_step(self) -> bool:
        self.current_reward += self.locals.get('rewards', [0])[0]

        dones = self.locals.get('dones', [False])
        if dones[0]:
            self.episode_rewards.append(self.current_reward)
            self.current_reward = 0

        if self.n_calls % self.log_freq == 0 and len(self.episode_rewards) > 0:
            mean_reward = np.mean(self.episode_rewards[-10:])
            print(f"Step {self.n_calls}: mean_reward={mean_reward:.2f}, episodes={len(self.episode_rewards)}")

        return True


class RassulAgent(BaseAgent):
    """
    Агент Расула - использует обученную PPO модель.
    Если модель не найдена, использует простую эвристику.

    Демонстрирует реализацию методов:
    - train() - обучение с помощью PPO
    - save() - сохранение весов
    - load() - загрузка весов
    """

    def __init__(self):
        super().__init__(name="Rassul")
        self.model = None
        self.model_path = os.path.join(os.path.dirname(__file__), "model_rassul")

        # Гиперпараметры обучения (оптимизированы для движения)
        self.learning_rate = 1e-3  # быстрее учится
        self.n_steps = 2048
        self.batch_size = 64
        self.n_epochs = 10
        self.gamma = 0.99
        self.ent_coef = 0.05  # больше exploration

        # Пытаемся загрузить обученную модель
        self.load(self.model_path)

    def get_training_config(self) -> Dict[str, Any]:
        """Возвращает конфигурацию обучения."""
        return {
            "algorithm": "PPO (Stable-Baselines3)",
            "learning_rate": self.learning_rate,
            "n_steps": self.n_steps,
            "batch_size": self.batch_size,
            "n_epochs": self.n_epochs,
            "gamma": self.gamma,
            "ent_coef": self.ent_coef,
            "reward_shaping": "SpeedRewardWrapper"
        }

    def train(self, env, timesteps: int, **kwargs) -> Dict[str, Any]:
        """
        Обучение PPO агента.

        Args:
            env: Gym-совместимая среда
            timesteps: Количество шагов обучения

        Returns:
            Dict с метриками обучения
        """
        if not SB3_AVAILABLE:
            raise RuntimeError(
                "stable-baselines3 не установлен!\n"
                "Установите: pip install stable-baselines3[extra]"
            )

        print(f"\n[{self.name}] Начинаю обучение PPO на {timesteps} шагов...")

        # Оборачиваем среду для reward shaping
        shaped_env = SpeedRewardWrapper(env)

        # Создаём модель PPO
        self.model = PPO(
            "MlpPolicy",
            shaped_env,
            learning_rate=self.learning_rate,
            n_steps=self.n_steps,
            batch_size=self.batch_size,
            n_epochs=self.n_epochs,
            gamma=self.gamma,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=self.ent_coef,  # больше exploration
            verbose=1,
            device='cpu'
        )

        # Обучение с callback для логирования
        callback = TrainingCallback(log_freq=5000)
        self.model.learn(total_timesteps=timesteps, callback=callback, progress_bar=True)

        # Возвращаем метрики
        mean_reward = np.mean(callback.episode_rewards[-10:]) if callback.episode_rewards else 0
        return {
            "episodes": len(callback.episode_rewards),
            "mean_reward_last_10": round(mean_reward, 2),
            "total_timesteps": timesteps
        }

    def save(self, path: str) -> None:
        """Сохранение весов PPO модели."""
        if self.model is not None:
            self.model.save(path)
            print(f"[{self.name}] Модель сохранена: {path}.zip")
        else:
            raise RuntimeError("Модель не обучена, нечего сохранять!")

    def load(self, path: str) -> bool:
        """Загрузка весов PPO модели."""
        full_path = f"{path}.zip"

        if not SB3_AVAILABLE:
            print(f"[{self.name}] stable-baselines3 не установлен, используем эвристику")
            return False

        if os.path.exists(full_path):
            try:
                self.model = PPO.load(path)
                print(f"[{self.name}] Загружена модель из {full_path}")
                return True
            except Exception as e:
                print(f"[{self.name}] Ошибка загрузки модели: {e}")
                return False
        else:
            print(f"[{self.name}] Модель не найдена ({full_path}), используем эвристику")
            return False

    def reset(self):
        """Вызывается в начале каждого матча."""
        pass

    def act(self, observation: dict) -> np.ndarray:
        """
        Выбор действия.
        Если есть модель - используем её, иначе эвристика.
        """
        state = observation['state']  # (21,) - включает ammo и can_shoot

        # Если есть обученная модель - используем её
        if self.model is not None:
            # Конвертируем observation в формат gym_wrapper (106 элементов)
            depth = observation['depth']  # (50, 85)
            depth_features = np.clip(depth.mean(axis=0) / 20.0, 0, 1).astype(np.float32)  # (85,)
            gym_obs = np.concatenate([state, depth_features])  # (106,)

            action, _ = self.model.predict(gym_obs, deterministic=True)
            action = np.array(action, dtype=np.float32)

            # Гарантируем минимальный throttle чтобы машина двигалась
            action[0] = max(action[0], 0.5)  # минимум 50% газа

            # Убеждаемся что action имеет 4 элемента
            if len(action) < 4:
                action = np.append(action, 0.0)  # добавляем shoot=0

            return action

        # Иначе простая эвристика
        return self._heuristic(observation)

    def _heuristic(self, observation: dict) -> np.ndarray:
        """Простая эвристика если нет модели."""
        state = observation['state']
        depth = observation['depth']

        energy = state[0]
        center_right = state[11]

        # Новые параметры для стрельбы
        ammo = state[19] if len(state) > 19 else 0
        can_shoot = state[20] if len(state) > 20 else 0

        # Анализ depth для поиска кристаллов
        h, w = depth.shape
        left = depth[:, :w//3].mean()
        center = depth[:, w//3:2*w//3].mean()
        right = depth[:, 2*w//3:].mean()

        # Едем туда где ближе объекты
        min_depth = min(left, center, right)
        if min_depth < 0.5:
            if left == min_depth:
                steering = -0.5
            elif right == min_depth:
                steering = 0.5
            else:
                steering = 0.0
        else:
            steering = np.clip(center_right * 2, -1, 1)

        throttle = 0.7
        brake = 0.0

        # Экономим энергию если мало
        if energy < 0.2:
            throttle = 0.5

        # Логика стрельбы: стреляем если видим что-то близко в центре
        shoot = 0.0
        if ammo > 0 and can_shoot > 0.5:
            center_depth = depth[:, w//3:2*w//3]
            if center_depth.min() < 5.0:  # Объект ближе 5 метров
                shoot = 1.0

        return np.array([throttle, brake, steering, shoot], dtype=np.float32)


def load_agent() -> BaseAgent:
    """Функция загрузки агента (НЕ ИЗМЕНЯТЬ СИГНАТУРУ!)."""
    return RassulAgent()
