"""
КОЛЛЕКТИВНЫЙ ТУРНИР CAR ARENA
=============================

Запуск турнира со всеми агентами из папки tournament_agents/.
Преподаватель собирает агентов студентов в эту папку для проведения турнира.

Использование:
    # Турнир со всеми агентами из tournament_agents/
    python tournament.py

    # Турнир с конкретными агентами
    python tournament.py --agents tournament_agents/student1 tournament_agents/student2

    # Турнир без визуализации (быстрый)
    python tournament.py --headless

    # Указать количество матчей
    python tournament.py --matches 10

Структура папки tournament_agents/:
    tournament_agents/
        student_ivanov/
            agent.py       # Файл с функцией load_agent()
            model.pth      # Веса модели (если есть)
        student_petrov/
            agent.py
        ...
"""

import os
import sys
import argparse
import importlib.util
import numpy as np
from typing import List, Dict, Optional
from dataclasses import dataclass

# Добавляем путь к core
sys.path.insert(0, os.path.dirname(__file__))

from core.arena_env import CarArenaEnv
from core.base_agent import BaseAgent, RandomAgent
import pybullet as p


@dataclass
class TournamentStats:
    """Статистика турнира для агента."""
    wins: int = 0
    total_score: float = 0.0
    matches_played: int = 0
    rating: float = 1000.0


def load_agent_from_folder(folder_path: str) -> Optional[BaseAgent]:
    """
    Загружает агента из папки студента.
    Ищет единственный .py файл с функцией load_agent().

    Args:
        folder_path: Путь к папке агента (например, 'tournament_agents/ivanov_agent')

    Returns:
        Экземпляр агента или None при ошибке
    """
    # Ищем все .py файлы в папке
    py_files = [f for f in os.listdir(folder_path)
                if f.endswith('.py') and not f.startswith('__')]

    if len(py_files) == 0:
        print(f"Error: No .py files found in {folder_path}")
        return None

    if len(py_files) > 1:
        print(f"Error: Multiple .py files found in {folder_path}: {py_files}")
        print("  Each agent folder must contain only ONE .py file!")
        return None

    # Загружаем единственный файл
    py_file = py_files[0]
    agent_file = os.path.join(folder_path, py_file)
    try:
        # Динамическая загрузка модуля
        spec = importlib.util.spec_from_file_location("agent_module", agent_file)
        module = importlib.util.module_from_spec(spec)
        sys.modules["agent_module"] = module
        spec.loader.exec_module(module)

        # Вызываем функцию load_agent()
        if hasattr(module, 'load_agent'):
            agent = module.load_agent()
            print(f"Loaded: {agent.name} from {agent_file}")
            return agent
        else:
            print(f"Error: load_agent() not found in {agent_file}")
            return None

    except Exception as e:
        print(f"Error loading {agent_file}: {e}")
        return None


def discover_agents(students_dir: str = "students") -> List[BaseAgent]:
    """
    Автоматически находит всех агентов в папке students/.

    Returns:
        Список загруженных агентов
    """
    agents = []

    if not os.path.exists(students_dir):
        print(f"Warning: {students_dir} folder not found")
        return agents

    for name in os.listdir(students_dir):
        folder_path = os.path.join(students_dir, name)
        if os.path.isdir(folder_path) and name != '__pycache__':
            agent = load_agent_from_folder(folder_path)
            if agent:
                agents.append(agent)

    return agents


def update_ratings(stats: Dict[int, TournamentStats],
                   winner_idx: Optional[int],
                   scores: Dict[int, float],
                   num_agents: int) -> None:
    """Обновление ELO рейтингов после матча."""
    K = 32

    for i in range(num_agents):
        stats[i].matches_played += 1
        stats[i].total_score += scores[i]

        if winner_idx is not None:
            if i == winner_idx:
                stats[i].wins += 1
                stats[i].rating += K * 0.75
            else:
                stats[i].rating -= K * 0.25


def run_match(env: CarArenaEnv, agents: List[BaseAgent],
              max_steps: int = 1500, verbose: bool = True) -> Dict:
    """
    Запускает один матч.

    Returns:
        Результаты матча
    """
    observations = env.reset()

    for agent in agents:
        agent.reset()

    for step in range(max_steps):
        actions = {}
        for i, agent in enumerate(agents):
            if i in observations and env.cars[i].alive:
                actions[i] = agent.act(observations[i])
            else:
                actions[i] = np.zeros(3, dtype=np.float32)

        observations, rewards, dones, info = env.step(actions)

        if all(dones.values()):
            break

    winner_idx = info.get('winner', None)
    scores = {i: env.cars[i].score for i in range(len(agents))}

    if verbose:
        print(f"  Winner: {agents[winner_idx].name if winner_idx is not None else 'None'}")
        for i, agent in enumerate(agents):
            status = "ALIVE" if env.cars[i].alive else "DEAD"
            print(f"    {agent.name}: {env.cars[i].score:.0f} pts, {env.cars[i].energy:.0f} energy [{status}]")

    return {
        'winner': winner_idx,
        'scores': scores,
        'step': step
    }


def run_tournament(agents: List[BaseAgent],
                   num_matches: int = 5,
                   max_steps: int = 1500,
                   headless: bool = False,
                   seed: int = 42) -> Dict[int, TournamentStats]:
    """
    Запускает полный турнир.

    Args:
        agents: Список агентов
        num_matches: Количество матчей
        max_steps: Максимум шагов в матче
        headless: Без визуализации
        seed: Сид для воспроизводимости

    Returns:
        Статистика турнира
    """
    print("=" * 60)
    print("           CAR ARENA TOURNAMENT")
    print("=" * 60)
    print(f"\nAgents ({len(agents)}):")
    for i, agent in enumerate(agents):
        print(f"  {i+1}. {agent.name}")
    print(f"\nMatches: {num_matches}")
    print(f"Max steps per match: {max_steps}")
    print("=" * 60)

    # Дополняем до 4 агентов, если нужно
    while len(agents) < 2:
        agents.append(RandomAgent(name=f"Bot_{len(agents)+1}"))
        print(f"Added bot: {agents[-1].name}")

    stats = {i: TournamentStats() for i in range(len(agents))}

    # Золотой ромб над лидером (будет создан в PyBullet)
    leader_marker_id = None

    def create_leader_marker():
        """Создаёт золотой ромб для отметки лидера."""
        # Ромб из двух пирамид
        vertices = [
            [0, 0, 0.3],    # верх
            [0.2, 0, 0],    # вправо
            [0, 0.2, 0],    # вперёд
            [-0.2, 0, 0],   # влево
            [0, -0.2, 0],   # назад
            [0, 0, -0.3],   # низ
        ]
        indices = [
            0, 1, 2,  0, 2, 3,  0, 3, 4,  0, 4, 1,  # верхняя пирамида
            5, 2, 1,  5, 3, 2,  5, 4, 3,  5, 1, 4,  # нижняя пирамида
        ]
        marker_visual = p.createVisualShape(
            p.GEOM_MESH,
            vertices=vertices,
            indices=indices,
            rgbaColor=[1.0, 0.85, 0.0, 1.0]  # Золотой цвет
        )
        marker_id = p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=marker_visual,
            basePosition=[0, 0, 100]  # Начальная позиция за пределами видимости
        )
        return marker_id

    def update_leader_marker(marker_id, leader_pos, step):
        """Перемещает и вращает золотой ромб над лидером."""
        if marker_id is not None:
            # Вращение вокруг вертикальной оси
            rotation_speed = 0.05
            yaw = step * rotation_speed
            p.resetBasePositionAndOrientation(
                marker_id,
                [leader_pos[0], leader_pos[1], leader_pos[2] + 2.0],  # 2м над машинкой
                p.getQuaternionFromEuler([0, 0, yaw])
            )

    # С визуализацией
    if not headless:
        try:
            from dashboard import Dashboard
            dashboard = Dashboard(num_cars=len(agents))
            use_dashboard = True
        except ImportError:
            print("Warning: Dashboard not available, running headless")
            use_dashboard = False
            headless = True
    else:
        use_dashboard = False

    # Запуск матчей
    for match_num in range(1, num_matches + 1):
        print(f"\n--- Match {match_num}/{num_matches} ---")

        env = CarArenaEnv(
            num_cars=len(agents),
            render=not headless,  # 3D окно если не headless
            seed=seed + match_num * 100,
            max_steps=max_steps
        )

        # Создаём маркер лидера в первом матче с 3D
        if not headless and leader_marker_id is None:
            leader_marker_id = create_leader_marker()

        if use_dashboard:
            observations = env.reset()
            for agent in agents:
                agent.reset()

            step = 0
            running = True

            while running and step < max_steps:
                actions = {}
                for i, agent in enumerate(agents):
                    if i in observations and env.cars[i].alive:
                        actions[i] = agent.act(observations[i])
                    else:
                        actions[i] = np.zeros(3, dtype=np.float32)

                observations, rewards, dones, info = env.step(actions)
                step += 1

                # Находим лидера (максимальный счёт среди живых)
                leader_idx = 0
                max_score = -1
                for i, car in enumerate(env.cars):
                    if car.alive and car.score > max_score:
                        max_score = car.score
                        leader_idx = i

                # Обновляем 3D камеру и маркер лидера
                if env.render_mode and env.cars[leader_idx].alive:
                    pos = env.cars[leader_idx].position
                    # Камера следит за лидером
                    p.resetDebugVisualizerCamera(
                        cameraDistance=15,
                        cameraYaw=45 + step * 0.1,
                        cameraPitch=-35,
                        cameraTargetPosition=[pos[0], pos[1], pos[2] + 1]
                    )
                    # Золотой ромб над лидером (вращается)
                    update_leader_marker(leader_marker_id, pos, step)

                running = dashboard.update(env, agents, observations, step,
                                          match_num, num_matches, stats)

                if all(dones.values()):
                    break

            if not running:
                break

            winner_idx = info.get('winner', None)
            scores = {i: env.cars[i].score for i in range(len(agents))}

        else:
            result = run_match(env, agents, max_steps)
            winner_idx = result['winner']
            scores = result['scores']

        update_ratings(stats, winner_idx, scores, len(agents))
        env.close()

    # Финальные результаты
    print("\n" + "=" * 60)
    print("           FINAL STANDINGS")
    print("=" * 60)

    rankings = sorted(range(len(agents)),
                     key=lambda i: stats[i].rating, reverse=True)

    medals = ["1st", "2nd", "3rd", "4th"]
    for rank, i in enumerate(rankings):
        medal = medals[min(rank, 3)]
        agent = agents[i]
        stat = stats[i]
        print(f"  {medal}: {agent.name}")
        print(f"      Wins: {stat.wins}/{stat.matches_played}, "
              f"Rating: {stat.rating:.0f}, "
              f"Total Score: {stat.total_score:.0f}")

    if use_dashboard:
        dashboard.show_final_results(agents, stats)
        dashboard.close()

    return stats


def main():
    parser = argparse.ArgumentParser(description="Car Arena Tournament")
    parser.add_argument('--agents', nargs='+', default=None,
                        help='Paths to agent folders (e.g., students/ivanov_agent)')
    parser.add_argument('--matches', type=int, default=5,
                        help='Number of matches (default: 5)')
    parser.add_argument('--steps', type=int, default=1500,
                        help='Max steps per match (default: 1500)')
    parser.add_argument('--headless', action='store_true',
                        help='Run without visualization')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')

    args = parser.parse_args()

    # Загружаем агентов
    if args.agents:
        agents = []
        for path in args.agents:
            agent = load_agent_from_folder(path)
            if agent:
                agents.append(agent)
    else:
        # Автоматически находим всех агентов в tournament_agents/
        agents = discover_agents("tournament_agents")

    if not agents:
        print("No agents found! Add agents to the 'tournament_agents/' folder.")
        print("Example: python tournament.py --agents tournament_agents/ivanov_agent")
        return

    # Запускаем турнир
    run_tournament(
        agents=agents,
        num_matches=args.matches,
        max_steps=args.steps,
        headless=args.headless,
        seed=args.seed
    )


if __name__ == "__main__":
    main()
