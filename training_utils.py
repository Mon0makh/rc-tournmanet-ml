"""
УТИЛИТЫ ДЛЯ ОБУЧЕНИЯ
====================

Инструменты для логирования, визуализации и анализа обучения.

Использование:
    from training_utils import TrainingLogger, plot_training, evaluate_agent

    # Логирование
    logger = TrainingLogger("my_agent")
    logger.log_episode(reward=42.5, score=80, steps=500)
    logger.save()

    # Визуализация
    plot_training("logs/my_agent_20231215_143022.csv")

    # Оценка
    stats = evaluate_agent(agent, num_episodes=20)
"""

import os
import csv
import numpy as np
from datetime import datetime
from typing import Dict, List, Any, Optional
import matplotlib
matplotlib.use('Agg')  # Для работы без GUI
import matplotlib.pyplot as plt


class TrainingLogger:
    """
    Логгер для записи метрик обучения.

    Сохраняет в CSV для последующего анализа и визуализации.
    """

    def __init__(self, agent_name: str, log_dir: str = "logs"):
        self.agent_name = agent_name
        self.log_dir = log_dir
        self.start_time = datetime.now()

        # Создаём директорию для логов
        os.makedirs(log_dir, exist_ok=True)

        # Имя файла с timestamp
        timestamp = self.start_time.strftime("%Y%m%d_%H%M%S")
        self.log_file = os.path.join(log_dir, f"{agent_name}_{timestamp}.csv")

        # Данные
        self.episodes: List[Dict[str, Any]] = []
        self.current_episode = 0

        # Статистика для вывода
        self.total_steps = 0
        self.best_reward = float('-inf')

    def log_episode(
        self,
        reward: float,
        score: float = 0,
        steps: int = 0,
        energy: float = 0,
        win: bool = False,
        extra: Dict[str, Any] = None
    ) -> None:
        """
        Записать результаты эпизода.

        Args:
            reward: Суммарная награда за эпизод
            score: Финальный счёт
            steps: Количество шагов
            energy: Оставшаяся энергия
            win: Победа?
            extra: Дополнительные метрики
        """
        self.current_episode += 1
        self.total_steps += steps

        if reward > self.best_reward:
            self.best_reward = reward

        episode_data = {
            'episode': self.current_episode,
            'reward': reward,
            'score': score,
            'steps': steps,
            'energy': energy,
            'win': int(win),
            'total_steps': self.total_steps,
            'timestamp': datetime.now().isoformat()
        }

        if extra:
            episode_data.update(extra)

        self.episodes.append(episode_data)

        # Периодический вывод
        if self.current_episode % 10 == 0:
            recent_rewards = [e['reward'] for e in self.episodes[-10:]]
            mean_reward = np.mean(recent_rewards)
            print(f"Episode {self.current_episode} | "
                  f"Mean reward (last 10): {mean_reward:.2f} | "
                  f"Best: {self.best_reward:.2f} | "
                  f"Total steps: {self.total_steps}")

    def log_step(self, step: int, reward: float, info: Dict = None) -> None:
        """Логирование на уровне шага (для детального анализа)."""
        # Можно расширить для пошагового логирования
        pass

    def save(self) -> str:
        """
        Сохранить логи в CSV файл.

        Returns:
            Путь к сохранённому файлу
        """
        if not self.episodes:
            print("Нет данных для сохранения")
            return ""

        # Определяем все ключи
        all_keys = set()
        for ep in self.episodes:
            all_keys.update(ep.keys())

        # Записываем CSV
        with open(self.log_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=sorted(all_keys))
            writer.writeheader()
            writer.writerows(self.episodes)

        print(f"Логи сохранены: {self.log_file}")
        return self.log_file

    def get_summary(self) -> Dict[str, Any]:
        """Получить сводку по обучению."""
        if not self.episodes:
            return {}

        rewards = [e['reward'] for e in self.episodes]
        scores = [e['score'] for e in self.episodes]
        wins = sum(e['win'] for e in self.episodes)

        return {
            'total_episodes': len(self.episodes),
            'total_steps': self.total_steps,
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'max_reward': max(rewards),
            'min_reward': min(rewards),
            'mean_score': np.mean(scores),
            'win_rate': wins / len(self.episodes) if self.episodes else 0,
            'training_time': str(datetime.now() - self.start_time)
        }


def plot_training(
    log_file: str,
    window: int = 10,
    save_path: Optional[str] = None,
    show: bool = False
) -> str:
    """
    Построить графики обучения из CSV лога.

    Args:
        log_file: Путь к CSV файлу с логами
        window: Размер окна для скользящего среднего
        save_path: Куда сохранить график (если None — рядом с логом)
        show: Показать интерактивно (требует GUI)

    Returns:
        Путь к сохранённому изображению
    """
    # Загружаем данные
    episodes = []
    rewards = []
    scores = []

    with open(log_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            episodes.append(int(row['episode']))
            rewards.append(float(row['reward']))
            scores.append(float(row.get('score', 0)))

    if not episodes:
        print("Нет данных в логе")
        return ""

    # Скользящее среднее
    def moving_average(data, w):
        if len(data) < w:
            return data
        return np.convolve(data, np.ones(w)/w, mode='valid')

    rewards_ma = moving_average(rewards, window)
    scores_ma = moving_average(scores, window)

    # Создаём график
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Training Progress: {os.path.basename(log_file)}', fontsize=14)

    # 1. Награда по эпизодам
    ax1 = axes[0, 0]
    ax1.plot(episodes, rewards, alpha=0.3, color='blue', label='Raw')
    ax1.plot(episodes[window-1:], rewards_ma, color='blue', linewidth=2,
             label=f'MA({window})')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.set_title('Episode Reward')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Счёт по эпизодам
    ax2 = axes[0, 1]
    ax2.plot(episodes, scores, alpha=0.3, color='green', label='Raw')
    ax2.plot(episodes[window-1:], scores_ma, color='green', linewidth=2,
             label=f'MA({window})')
    ax2.axhline(y=200, color='red', linestyle='--', label='Win threshold')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Score')
    ax2.set_title('Episode Score')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. Гистограмма наград
    ax3 = axes[1, 0]
    ax3.hist(rewards, bins=30, color='blue', alpha=0.7, edgecolor='black')
    ax3.axvline(x=np.mean(rewards), color='red', linestyle='--',
                label=f'Mean: {np.mean(rewards):.1f}')
    ax3.set_xlabel('Reward')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Reward Distribution')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. Прогресс (кумулятивный)
    ax4 = axes[1, 1]
    cumulative_mean = [np.mean(rewards[:i+1]) for i in range(len(rewards))]
    ax4.plot(episodes, cumulative_mean, color='purple', linewidth=2)
    ax4.set_xlabel('Episode')
    ax4.set_ylabel('Cumulative Mean Reward')
    ax4.set_title('Learning Progress')
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()

    # Сохраняем
    if save_path is None:
        save_path = log_file.replace('.csv', '_plot.png')

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"График сохранён: {save_path}")

    if show:
        plt.show()

    plt.close()
    return save_path


def evaluate_agent(
    agent,
    num_episodes: int = 20,
    max_steps: int = 1500,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Оценка обученного агента.

    Args:
        agent: BaseAgent — агент для оценки
        num_episodes: Количество эпизодов
        max_steps: Максимум шагов
        verbose: Выводить прогресс

    Returns:
        Dict со статистикой
    """
    from core.gym_wrapper import CarArenaGymEnv

    env = CarArenaGymEnv(
        render_mode=None,
        num_opponents=1,
        max_steps=max_steps
    )

    rewards = []
    scores = []
    wins = 0
    steps_list = []

    for ep in range(num_episodes):
        obs, _ = env.reset()
        agent.reset()

        total_reward = 0
        done = False
        step = 0

        while not done and step < max_steps:
            # Формируем observation dict
            observation = {
                'state': obs[:21] if len(obs) >= 21 else obs,
                'depth': np.zeros((50, 85)),
                'grayscale': np.zeros((50, 85))
            }

            action = agent.act(observation)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
            step += 1

        rewards.append(total_reward)
        scores.append(info.get('score', 0))
        steps_list.append(step)

        if info.get('score', 0) >= 200:
            wins += 1

        if verbose and (ep + 1) % 5 == 0:
            print(f"Eval {ep+1}/{num_episodes}: "
                  f"reward={total_reward:.1f}, score={info.get('score', 0):.0f}")

    env.close()

    stats = {
        'mean_reward': np.mean(rewards),
        'std_reward': np.std(rewards),
        'max_reward': max(rewards),
        'min_reward': min(rewards),
        'mean_score': np.mean(scores),
        'win_rate': wins / num_episodes,
        'mean_steps': np.mean(steps_list)
    }

    if verbose:
        print("\n" + "=" * 50)
        print("EVALUATION RESULTS")
        print("=" * 50)
        for key, value in stats.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.2f}")
            else:
                print(f"  {key}: {value}")

    return stats


class RewardTracker:
    """
    Callback-совместимый трекер для интеграции с SB3.

    Пример использования:
        from stable_baselines3 import PPO
        from training_utils import RewardTracker

        tracker = RewardTracker("my_agent")
        model = PPO("MlpPolicy", env, verbose=1)
        model.learn(total_timesteps=100000, callback=tracker)
        tracker.plot()
    """

    def __init__(self, agent_name: str = "agent", log_dir: str = "logs"):
        self.logger = TrainingLogger(agent_name, log_dir)
        self.episode_reward = 0
        self.episode_steps = 0

    def __call__(self, locals_dict: Dict, globals_dict: Dict) -> bool:
        """Callback для SB3."""
        # Накапливаем награду
        rewards = locals_dict.get('rewards', [0])
        self.episode_reward += rewards[0] if rewards else 0
        self.episode_steps += 1

        # Проверяем конец эпизода
        dones = locals_dict.get('dones', [False])
        if dones[0] if dones else False:
            infos = locals_dict.get('infos', [{}])
            info = infos[0] if infos else {}

            self.logger.log_episode(
                reward=self.episode_reward,
                score=info.get('score', 0),
                steps=self.episode_steps,
                energy=info.get('energy', 0),
                win=info.get('score', 0) >= 200
            )

            self.episode_reward = 0
            self.episode_steps = 0

        return True  # Продолжать обучение

    def save(self) -> str:
        """Сохранить логи."""
        return self.logger.save()

    def plot(self, show: bool = False) -> str:
        """Построить график."""
        log_file = self.save()
        if log_file:
            return plot_training(log_file, show=show)
        return ""

    def get_summary(self) -> Dict[str, Any]:
        """Получить сводку."""
        return self.logger.get_summary()


# =============================================================================
# CLI ИНТЕРФЕЙС
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Training utilities")
    parser.add_argument("command", choices=["plot", "eval"],
                        help="Command: plot (visualize logs) or eval (evaluate agent)")
    parser.add_argument("--log", type=str, help="Path to log file (for plot)")
    parser.add_argument("--episodes", type=int, default=20,
                        help="Number of episodes (for eval)")
    parser.add_argument("--window", type=int, default=10,
                        help="Moving average window (for plot)")

    args = parser.parse_args()

    if args.command == "plot":
        if not args.log:
            # Ищем последний лог
            log_dir = "logs"
            if os.path.exists(log_dir):
                logs = sorted([f for f in os.listdir(log_dir) if f.endswith('.csv')])
                if logs:
                    args.log = os.path.join(log_dir, logs[-1])
                    print(f"Используем последний лог: {args.log}")

        if args.log and os.path.exists(args.log):
            plot_training(args.log, window=args.window)
        else:
            print("Укажите --log или создайте логи обучения")

    elif args.command == "eval":
        # Загружаем агента
        import sys
        sys.path.insert(0, os.path.dirname(__file__))

        from my_agent._agent import load_agent
        agent = load_agent()
        print(f"Оценка агента: {agent.name}")

        evaluate_agent(agent, num_episodes=args.episodes)
