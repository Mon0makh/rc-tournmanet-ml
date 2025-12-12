"""
СКРИПТ ОБУЧЕНИЯ АГЕНТА
======================

Загружает агента студента из my_agent/ и вызывает его метод train().
Студент должен реализовать свой алгоритм обучения в классе агента.

Использование:
    python train.py                      # Обучение с параметрами по умолчанию
    python train.py --timesteps 100000   # Указать количество шагов
    python train.py --eval               # Оценить после обучения
"""

import os
import sys
import argparse
import numpy as np
import importlib.util
from typing import Optional

sys.path.insert(0, os.path.dirname(__file__))

from core.gym_wrapper import CarArenaGymEnv
from core.base_agent import BaseAgent


def load_agent_from_folder(folder_path: str) -> Optional[BaseAgent]:
    """
    Загружает агента из папки студента.
    Ищет единственный .py файл с функцией load_agent().
    """
    if not os.path.exists(folder_path):
        print(f"ОШИБКА: Папка {folder_path} не найдена!")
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
        return None

    # Загружаем единственный файл
    py_file = py_files[0]
    agent_file = os.path.join(folder_path, py_file)

    try:
        spec = importlib.util.spec_from_file_location("agent_module", agent_file)
        module = importlib.util.module_from_spec(spec)
        sys.modules["agent_module"] = module
        spec.loader.exec_module(module)

        if hasattr(module, 'load_agent'):
            agent = module.load_agent()
            print(f"Загружен агент: {agent.name} из {py_file}")
            return agent
        else:
            print(f"ОШИБКА: В файле {py_file} не найдена функция load_agent()!")
            return None

    except Exception as e:
        print(f"ОШИБКА загрузки {agent_file}: {e}")
        return None


def evaluate(agent: BaseAgent, num_episodes: int = 10):
    """Оценка обученной модели."""
    print(f"\nОценка агента {agent.name}...")

    env = CarArenaGymEnv(render_mode=None, num_opponents=1)

    rewards = []
    scores = []

    for ep in range(num_episodes):
        obs, _ = env.reset()
        total_reward = 0
        done = False

        while not done:
            # Формируем observation dict для агента
            observation = {'state': obs, 'depth': np.zeros((50, 85)), 'rgb': np.zeros((50, 85, 3))}
            action = agent.act(observation)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated

        rewards.append(total_reward)
        scores.append(info.get('score', 0))

    env.close()

    print(f"Средняя награда: {np.mean(rewards):.2f} +/- {np.std(rewards):.2f}")
    print(f"Средний счёт: {np.mean(scores):.2f}")


def main():
    parser = argparse.ArgumentParser(description="Обучение агента Car Arena")
    parser.add_argument('--timesteps', type=int, default=100000,
                        help='Количество шагов обучения (default: 100000)')
    parser.add_argument('--eval', action='store_true',
                        help='Оценить агента после обучения')
    parser.add_argument('--opponents', type=int, default=1,
                        help='Количество соперников (default: 1)')
    parser.add_argument('--max-steps', type=int, default=1500,
                        help='Максимум шагов в эпизоде (default: 1500)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')

    args = parser.parse_args()

    # Загружаем агента студента из my_agent/
    my_agent_folder = os.path.join(os.path.dirname(__file__), "my_agent")
    agent = load_agent_from_folder(my_agent_folder)

    if agent is None:
        print("\nОШИБКА: Не удалось загрузить агента!")
        print("Убедитесь, что в папке my_agent/ есть .py файл с функцией load_agent()")
        return

    # Показываем конфигурацию обучения
    print("\n" + "=" * 50)
    print("ОБУЧЕНИЕ АГЕНТА")
    print("=" * 50)
    print(f"Агент: {agent.name}")
    print(f"Шаги обучения: {args.timesteps}")
    print(f"Соперников: {args.opponents}")
    print(f"Макс. шагов/эпизод: {args.max_steps}")

    config = agent.get_training_config()
    print(f"Конфигурация: {config}")
    print("=" * 50)

    # Создаём среду для обучения
    env = CarArenaGymEnv(
        render_mode=None,
        use_image_obs=False,
        num_opponents=args.opponents,
        max_steps=args.max_steps,
        seed=args.seed
    )

    # Вызываем метод обучения агента
    try:
        print("\nЗапуск обучения...")
        result = agent.train(env, args.timesteps)

        print("\n" + "=" * 50)
        print("ОБУЧЕНИЕ ЗАВЕРШЕНО")
        print("=" * 50)
        if result:
            for key, value in result.items():
                print(f"  {key}: {value}")

        # Сохраняем веса в папку агента
        weights_path = os.path.join(my_agent_folder, "model")
        try:
            agent.save(weights_path)
            print(f"\nВеса сохранены в: {weights_path}")
        except NotImplementedError:
            print("\nАгент не реализовал метод save(), веса не сохранены.")

    except NotImplementedError as e:
        print(f"\n{e}")
        print("\nСоздайте метод train() в вашем классе агента.")
        print("Пример реализации смотрите в документации BaseAgent.")
        return

    finally:
        env.close()

    # Оценка после обучения
    if args.eval:
        evaluate(agent, num_episodes=10)


if __name__ == "__main__":
    main()
