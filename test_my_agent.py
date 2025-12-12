#!/usr/bin/env python3
"""
ТЕСТИРОВАНИЕ МОЕГО АГЕНТА

Запускает 5 матчей вашего агента против ботов с ВИЗУАЛИЗАЦИЕЙ.
Позволяет оценить эффективность агента визуально.

Использование:
    python test_my_agent.py                     # 5 матчей против всех ботов
    python test_my_agent.py --matches 10        # 10 матчей
    python test_my_agent.py --opponents hard    # Только сложные боты
    python test_my_agent.py --no-3d             # Без 3D окна PyBullet
"""

import os
import sys
import argparse
import numpy as np
import importlib.util
import time
from typing import List, Optional

sys.path.insert(0, os.path.dirname(__file__))

from core.arena_env import CarArenaEnv
from core.base_agent import BaseAgent
import pybullet as p


def load_agent_from_path(agent_path: str) -> Optional[BaseAgent]:
    """Загрузка агента из файла."""
    if not os.path.exists(agent_path):
        return None
    try:
        spec = importlib.util.spec_from_file_location("agent_module", agent_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if hasattr(module, 'load_agent'):
            return module.load_agent()
    except Exception as e:
        print(f"Ошибка загрузки {agent_path}: {e}")
    return None


def load_agent_from_folder(folder_path: str) -> Optional[BaseAgent]:
    """Загрузка агента из папки (ищет единственный .py файл с load_agent())."""
    if not os.path.exists(folder_path):
        return None

    # Ищем все .py файлы в папке
    py_files = [f for f in os.listdir(folder_path)
                if f.endswith('.py') and not f.startswith('__')]

    if len(py_files) == 0:
        print(f"ОШИБКА: В папке {folder_path} нет .py файлов!")
        return None

    if len(py_files) > 1:
        print(f"ОШИБКА: В папке {folder_path} найдено {len(py_files)} скриптов: {py_files}")
        print("В папке должен быть только ОДИН .py файл с вашим агентом!")
        print("Удалите лишние файлы и оставьте только свой агент.")
        return None

    # Загружаем единственный файл
    py_file = py_files[0]
    agent_path = os.path.join(folder_path, py_file)
    agent = load_agent_from_path(agent_path)
    if agent:
        print(f"Загружен: {agent.name} из {py_file}")
        return agent

    print(f"ОШИБКА: В файле {py_file} не найдена функция load_agent()!")
    return None


def load_opponents(difficulty: str = "all") -> List[BaseAgent]:
    """Загрузка ботов-соперников."""
    opponents_dir = os.path.join(os.path.dirname(__file__), "opponents")
    opponents = []

    difficulty_map = {
        "easy": ["bot_easy"],
        "medium": ["bot_medium"],
        "hard": ["bot_hard"],
        "all": ["bot_easy", "bot_medium", "bot_hard"],
    }

    bot_dirs = difficulty_map.get(difficulty, difficulty_map["all"])

    for bot_name in bot_dirs:
        agent_path = os.path.join(opponents_dir, bot_name, "agent.py")
        agent = load_agent_from_path(agent_path)
        if agent:
            opponents.append(agent)

    return opponents


def run_test(num_matches: int = 5, difficulty: str = "all",
             max_steps: int = 1500, show_3d: bool = True):
    """
    Запуск тестовых матчей с визуализацией.
    """
    print("=" * 60)
    print("       ТЕСТИРОВАНИЕ МОЕГО АГЕНТА")
    print("=" * 60)

    # Загружаем агента студента из папки my_agent/
    my_agent_folder = os.path.join(os.path.dirname(__file__), "my_agent")
    my_agent = load_agent_from_folder(my_agent_folder)

    if my_agent is None:
        print("\nОШИБКА: Не удалось загрузить агента из my_agent/!")
        print("Проверьте, что в папке есть .py файл с функцией load_agent()")
        return

    print(f"\nВаш агент: {my_agent.name}")

    # Загружаем соперников
    opponents = load_opponents(difficulty)
    if not opponents:
        print("ОШИБКА: Нет соперников!")
        return

    print(f"Соперники: {[o.name for o in opponents]}")
    print(f"Матчей: {num_matches}")
    print(f"3D визуализация: {'Да' if show_3d else 'Нет'}")
    print()

    # Статистика
    results = []
    wins = 0
    total_score = 0

    try:
        # Импортируем pygame для dashboard
        import pygame
        from dashboard import Dashboard

        dashboard = Dashboard(num_cars=4)

        for match in range(1, num_matches + 1):
            print(f"\n{'='*40}")
            print(f"МАТЧ {match}/{num_matches}")
            print(f"{'='*40}")

            # Собираем участников: мой агент + случайные соперники
            match_opponents = np.random.choice(
                opponents, min(3, len(opponents)), replace=False
            ).tolist()

            agents = [my_agent] + match_opponents
            np.random.shuffle(agents)
            my_idx = agents.index(my_agent)

            print(f"Участники: {[a.name for a in agents]}")
            print(f"Ваша позиция: {my_idx + 1}")

            # Создаём среду
            env = CarArenaEnv(
                num_cars=len(agents),
                render=show_3d,
                seed=match * 123,
                max_steps=max_steps
            )

            observations = env.reset()

            for agent in agents:
                agent.reset()

            step = 0
            running = True

            while running and step < max_steps:
                # Получаем действия
                actions = {}
                for i, agent in enumerate(agents):
                    if i in observations and env.cars[i].alive:
                        actions[i] = agent.act(observations[i])
                    else:
                        actions[i] = np.zeros(3, dtype=np.float32)

                # Шаг симуляции
                observations, rewards, dones, info = env.step(actions)
                step += 1

                # Обновляем 3D камеру - следим за МОИМ агентом
                if show_3d and env.render_mode and env.cars[my_idx].alive:
                    pos = env.cars[my_idx].position
                    p.resetDebugVisualizerCamera(
                        cameraDistance=15,
                        cameraYaw=45 + step * 0.1,
                        cameraPitch=-35,
                        cameraTargetPosition=[pos[0], pos[1], pos[2] + 1]
                    )

                # Обновляем dashboard (без stats для простоты)
                stats = {i: type('Stats', (), {'wins': 0, 'rating': 1000, 'total_score': 0, 'matches_played': 0})()
                         for i in range(len(agents))}
                running = dashboard.update(env, agents, observations, step, match, num_matches, stats)

                if all(dones.values()):
                    break

            # Результаты матча
            my_score = env.cars[my_idx].score
            total_score += my_score
            winner_idx = info.get('winner', None)

            if winner_idx == my_idx:
                wins += 1
                result = "ПОБЕДА!"
            elif winner_idx is not None:
                result = f"Проигрыш ({agents[winner_idx].name})"
            else:
                result = "Ничья"

            results.append({
                'match': match,
                'score': my_score,
                'winner': winner_idx == my_idx,
                'result': result
            })

            print(f"\nРезультат: {result}")
            print(f"Ваш счёт: {my_score:.0f}")
            print(f"Энергия: {env.cars[my_idx].energy:.0f}")

            env.close()

            # Пауза между матчами
            if match < num_matches:
                time.sleep(1)

            if not running:
                break

        dashboard.close()

    except ImportError:
        print("Dashboard не доступен, запуск без визуализации...")
        # Простой режим без pygame
        for match in range(1, num_matches + 1):
            print(f"\nМатч {match}/{num_matches}...")

            match_opponents = np.random.choice(
                opponents, min(3, len(opponents)), replace=False
            ).tolist()

            agents = [my_agent] + match_opponents
            my_idx = 0

            env = CarArenaEnv(num_cars=len(agents), render=False, seed=match * 123)
            observations = env.reset()

            for agent in agents:
                agent.reset()

            for step in range(max_steps):
                actions = {}
                for i, agent in enumerate(agents):
                    if env.cars[i].alive:
                        actions[i] = agent.act(observations[i])
                    else:
                        actions[i] = np.zeros(3)

                observations, _, dones, info = env.step(actions)
                if all(dones.values()):
                    break

            my_score = env.cars[my_idx].score
            total_score += my_score
            if info.get('winner') == my_idx:
                wins += 1

            env.close()

    # Итоговая статистика
    print("\n" + "=" * 60)
    print("       ИТОГИ ТЕСТИРОВАНИЯ")
    print("=" * 60)
    print(f"Матчей сыграно: {num_matches}")
    print(f"Побед: {wins} ({wins/num_matches*100:.0f}%)")
    print(f"Средний счёт: {total_score/num_matches:.1f}")
    print()

    if results:
        print("Детали матчей:")
        for r in results:
            print(f"  Матч {r['match']}: {r['result']}, счёт {r['score']:.0f}")


def main():
    parser = argparse.ArgumentParser(description="Тестирование агента Car Arena")
    parser.add_argument("--matches", type=int, default=5,
                        help="Количество матчей (default: 5)")
    parser.add_argument("--steps", type=int, default=1500,
                        help="Максимум шагов в матче (default: 1500)")
    parser.add_argument("--opponents", type=str, default="all",
                        choices=["easy", "medium", "hard", "all"],
                        help="Сложность соперников (default: all)")
    parser.add_argument("--no-3d", action="store_true",
                        help="Отключить 3D окно PyBullet")

    args = parser.parse_args()

    run_test(
        num_matches=args.matches,
        difficulty=args.opponents,
        max_steps=args.steps,
        show_3d=not args.no_3d
    )


if __name__ == "__main__":
    main()
