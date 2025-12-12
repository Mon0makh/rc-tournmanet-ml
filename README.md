# Car Arena - RL Tournament

3D арена для соревнования агентов машинок на базе PyBullet.
Студенты создают своих RL-агентов и участвуют в турнире.

## Структура проекта

```
car_arena/
├── core/                    # Ядро игры (НЕ ИЗМЕНЯТЬ!)
│   ├── arena_env.py         # Игровая среда PyBullet
│   ├── base_agent.py        # Базовый класс агента
│   └── gym_wrapper.py       # Gym-совместимая обёртка
│
├── my_agent/                # 📁 ВАША ПАПКА - здесь ваш агент
│   └── agent.py             # Ваш агент (шаблон с эвристикой)
│
├── examples/                # Примеры реализации
│   ├── agent_rassul.py      # Пример: PPO агент на SB3
│   └── model_rassul.zip     # Обученная модель (50K шагов)
│
├── opponents/               # Боты-соперники для тренировки
│   ├── bot_easy/            # Простой бот (едет + случайный поворот)
│   ├── bot_medium/          # Средний (ищет объекты по depth)
│   └── bot_hard/            # Сложный (grayscale + depth + стратегия)
│
├── tournament_agents/       # Папка для коллективного турнира
│
├── train.py                 # Обучение агента
├── test_my_agent.py         # Тест с визуализацией (5 матчей)
├── tournament.py            # Коллективный турнир
├── training_utils.py        # Логирование и графики обучения
├── dashboard.py             # Pygame визуализация
├── requirements.txt         # Зависимости (pip install -r requirements.txt)
└── logs/                    # Логи обучения (создаётся автоматически)
```

## Быстрый старт

### 1. Установка зависимостей

```bash
pip install -r requirements.txt
```

Или вручную:
```bash
pip install numpy pybullet pygame gymnasium
pip install stable-baselines3 torch  # для обучения RL (опционально)
```

### 2. Реализуйте своего агента

Откройте `my_agent/agent.py` и реализуйте метод `act()`:

```python
def act(self, observation):
    state = observation['state']          # Вектор сенсоров (21 значение)
    depth = observation['depth']          # Карта глубины (50, 85) float32
    grayscale = observation['grayscale']  # Чёрно-белое изображение (50, 85) uint8

    # Ваша логика или нейросеть
    throttle = 0.7   # Газ [0, 1]
    brake = 0.0      # Тормоз [0, 1]
    steering = 0.0   # Руль [-1, 1]

    return np.array([throttle, brake, steering], dtype=np.float32)
```

### 3. Протестируйте агента

```bash
# 5 матчей с визуализацией против ботов
python test_my_agent.py

# Против только сложных ботов
python test_my_agent.py --opponents hard

# 10 матчей
python test_my_agent.py --matches 10

# Без 3D визуализации (быстрее)
python test_my_agent.py --no-3d
```

### 4. Обучение

Реализуйте метод `train()` в вашем агенте и запустите:

```bash
python train.py --timesteps 100000   # Обучение на 100K шагов
python train.py --timesteps 500000 --eval   # С оценкой после обучения
```

**Важно:** Мы НЕ предоставляем готовые алгоритмы обучения. Вы должны самостоятельно реализовать архитектуру обучения в методе `train()` вашего агента.

---

## Правила игры

### Цель
Набрать **200 очков** первым или остаться **последним живым**.

### Кристаллы (белые, разной формы)

| Форма | Очки | Энергия | Вероятность |
|-------|------|---------|-------------|
| ◇ Ромб | +20 | +20 | 70% |
| △ Пирамида | +50 | +50 | 20% |
| ▽ Перевёрнутая | 0 | **-30** | 10% |

⚠️ **Перевёрнутая пирамида — ловушка!** Отнимает энергию.

### Энергия
- Начальная: **150**
- Максимум: **200**
- Расход: ~0.005/шаг при движении
- Энергия = 0 → машинка **погибает**

### Карта
- **Тороидальная** — выезжаешь за край, появляешься с другой стороны
- **Размер:** 30×30 единиц
- **Грязь** (коричневые зоны) — замедление
- **Лёд** (голубые зоны) — скольжение
- **Рельеф** — холмы и склоны влияют на движение

### Столкновения
- Урон **обоим** участникам
- Резиновый отскок

### Стрельба (опционально)
- **3 патрона** на старте
- Кулдаун между выстрелами
- Снаряды отскакивают от стен (макс. 2 раза)

---

## API агента

### Наблюдение (observation)

```python
observation = {
    'grayscale': np.ndarray (50, 85),     # Камера (чёрно-белая)
    'depth': np.ndarray (50, 85),         # Карта глубины
    'state': np.ndarray (21,)             # Вектор сенсоров
}
```

### Вектор state (21 значение)

| Индекс | Сенсор | Описание |
|--------|--------|----------|
| 0 | energy | Энергия [0, 1] |
| 1 | score | Счёт [0, 1] |
| 2-4 | velocity | Скорость (vx, vy, vz) |
| 5-7 | orientation | Углы (roll, pitch, yaw) |
| 8 | compass | Направление [-1, 1] |
| 9 | dist_to_center | Расстояние до центра [0, 1] |
| 10 | center_forward | Центр впереди? [-1, 1] |
| 11 | center_right | Центр справа? [-1, 1] |
| 12-14 | gravity | Гравитация в локальных координатах |
| 15 | speed | Скорость [0, 1] |
| 16 | accel_forward | Ускорение вперёд [-1, 1] |
| 17 | accel_right | Ускорение вправо [-1, 1] |
| 18 | accel_up | Ускорение вверх [-1, 1] |
| **19** | **ammo** | **Патроны [0, 1]** |
| **20** | **can_shoot** | **Можно стрелять? {0, 1}** |

### Действие (action)

```python
action = np.array([throttle, brake, steering], dtype=np.float32)
```

| Параметр | Диапазон | Описание |
|----------|----------|----------|
| throttle | [0, 1] | Газ вперёд |
| brake | [0, 1] | Тормоз / задний ход* |
| steering | [-1, 1] | Руль (- влево, + вправо) |

\* Если машина стоит, brake работает как **задний ход**.

---

## Скрипты

### `test_my_agent.py` — Тестирование

```bash
python test_my_agent.py                 # 5 матчей с визуализацией
python test_my_agent.py --matches 10    # 10 матчей
python test_my_agent.py --opponents easy    # Только лёгкие боты
python test_my_agent.py --no-3d         # Без 3D окна PyBullet
```

### `train.py` — Обучение

```bash
python train.py --timesteps 100000       # Обучение на 100K шагов
python train.py --timesteps 500000 --eval   # С оценкой после
python train.py --opponents 2            # 2 соперника в среде
```

### `training_utils.py` — Логирование и визуализация

```bash
python training_utils.py plot --log logs/agent_xxx.csv   # График из лога
python training_utils.py eval --episodes 20              # Оценка агента
```

```python
# В коде обучения:
from training_utils import TrainingLogger, RewardTracker, plot_training

# Простой логгер
logger = TrainingLogger("my_agent")
for episode in range(100):
    # ... ваш цикл обучения ...
    logger.log_episode(reward=total_reward, score=score, steps=steps)
logger.save()
plot_training(logger.log_file)

# Callback для SB3
tracker = RewardTracker("my_agent")
model.learn(total_timesteps=100000, callback=tracker)
tracker.plot()  # Автоматически сохраняет и строит график
```

### `tournament.py` — Коллективный турнир

```bash
python tournament.py                    # Все агенты из tournament_agents/
python tournament.py --matches 10       # 10 матчей
python tournament.py --headless         # Без визуализации (быстро)
```

---

## Требования к агенту

1. **Один .py файл** в папке `my_agent/` с функцией:
   ```python
   def load_agent() -> BaseAgent:
       return MyAgent()
   ```

2. **Класс** должен наследоваться от `BaseAgent`:
   ```python
   from core.base_agent import BaseAgent

   class MyAgent(BaseAgent):
       def __init__(self):
           super().__init__(name="Фамилия")  # Ваша фамилия!

       def act(self, observation) -> np.ndarray:
           # Ваша логика
           return np.array([throttle, brake, steering])
   ```

3. **Для обучения** реализуйте методы `train()`, `save()`, `load()`:
   ```python
   def train(self, env, timesteps: int, **kwargs) -> dict:
       """Ваш алгоритм обучения (PPO, A2C, DQN, ...)"""
       # Реализуйте свой цикл обучения
       return {"mean_reward": ...}

   def save(self, path: str) -> None:
       """Сохранение весов модели"""
       pass

   def load(self, path: str) -> bool:
       """Загрузка весов модели"""
       return False
   ```

4. **Веса модели** (если есть) должны лежать в `my_agent/` рядом со скриптом

---

## Gym-совместимая обёртка

Для обучения с помощью Stable-Baselines3 или других RL-библиотек:

```python
from core.gym_wrapper import CarArenaGymEnv

# Создание среды
env = CarArenaGymEnv(
    render_mode=None,      # None для headless, "human" для визуализации
    use_image_obs=False,   # False: state vector (106,), True: image + state
    num_opponents=1,       # Количество ботов-соперников
    max_steps=1500,        # Макс. шагов в эпизоде
    seed=42
)

# Пространства
print(env.observation_space)  # Box(-inf, inf, (106,), float32)
print(env.action_space)       # Box([0, 0, -1, 0], [1, 1, 1, 1], float32)

# Стандартный Gym цикл
obs, info = env.reset()
for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()

env.close()
```

---

## Система наград (Reward Shaping)

Понимание системы наград критично для успешного обучения. Среда использует **dense reward**:

### Основные награды

| Событие | Награда | Комментарий |
|---------|---------|-------------|
| Сбор зелёного кристалла | **+10** | `energy_value * 0.5` = 20 * 0.5 |
| Сбор синего кристалла | **+25** | `energy_value * 0.5` = 50 * 0.5 |
| Сбор красного (ловушка) | **-10** | Штраф за ошибку |
| Победа (200 очков) | **+100** | Финальный бонус |
| Последний выживший | **+50** | Если остальные погибли |
| Смерть (энергия = 0) | **-50** | Критический штраф |

### Боевая система

| Событие | Награда | Комментарий |
|---------|---------|-------------|
| Выстрел | **+0.5** | Поощрение использования механики |
| Попадание по врагу | **+10 + урон×0.1** | До +13 за точное попадание |
| Получение урона | **-5** | Штраф за попадание в вас |
| Столкновение машин | **-1** (обоим) | Плюс урон энергии |

### Dense rewards (каждый шаг)

| Фактор | Награда | Формула |
|--------|---------|---------|
| Расход энергии | **-0.0005** | `energy_drain * 0.1` |
| Близость к кристаллу | **0 — +0.1** | `(10 - dist) / 100` если dist < 10м |
| Застревание | **-0.02** | Если speed < 0.5 |
| Движение | **0 — +0.05** | `min(speed * 0.01, 0.05)` |

### Стратегические выводы

1. **Движение важнее осторожности** — штраф за застревание накапливается
2. **Один синий кристалл = 2.5 зелёных** — стоит рисковать
3. **Смерть = -50** — это ~5 синих кристаллов, не критично если много собрал
4. **Proximity reward** — агент получает сигнал даже не собирая кристалл
5. **Стрельба окупается** — попадание (+10) >> стоимость выстрела (+0.5)

### Пример reward shaping wrapper

```python
class CustomRewardWrapper(gym.Wrapper):
    """Пример кастомизации наград для вашей стратегии."""

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Усиливаем награду за агрессивную игру
        if info.get('score', 0) > self.prev_score:
            reward += 5.0  # Бонус за любой сбор

        # Штраф за пассивность
        if action[0] < 0.3:  # Низкий throttle
            reward -= 0.1

        return obs, reward, terminated, truncated, info
```

---

## Советы

### Быстрый старт
1. **Запустите `test_my_agent.py`** — посмотрите как работает базовая эвристика
2. **Изучите ботов** — `opponents/bot_*/agent.py` показывают разные стратегии
3. **Модифицируйте `my_agent/agent.py`** — там готовый шаблон с комментариями

### Для эвристик
4. **`state[0]`** (energy) — если мало, ищите кристаллы агрессивнее
5. **`state[10-11]`** (center_forward/right) — направление к центру арены
6. **`depth.mean(axis=0)`** — профиль глубины по горизонтали (85 значений)
7. **Задний ход** (`brake` при `speed < 0.1`) — выбраться из застревания

### Для обучения
8. **Dense reward уже есть** — proximity bonus работает, не нужен sparse reward
9. **100K шагов минимум** — для PPO/A2C нужно время на сходимость
10. **Используйте `RewardTracker`** — визуализация покажет учится ли агент
11. **Reward shaping** — см. `examples/agent_rassul.py` → `SpeedRewardWrapper`

### Отличия от робота-манипулятора
12. **Нет inverse kinematics** — прямое управление (газ, тормоз, руль)
13. **Конкурентная среда** — другие агенты влияют на награду
14. **Частичная наблюдаемость** — камера видит только вперёд
15. **Физика автомобиля** — инерция, занос, столкновения

---

## Сдача работы

1. Реализуйте агента в `my_agent/agent.py`
2. Протестируйте: `python test_my_agent.py`
3. Переименуйте папку `my_agent/` в `фамилия_agent/`
4. Отправьте папку преподавателю

Преподаватель соберёт все работы в `tournament_agents/` и запустит общий турнир!

---

## Зависимости

| Пакет | Версия | Назначение |
|-------|--------|------------|
| numpy | ≥1.20 | Математика |
| pybullet | ≥3.0 | Физический движок |
| pygame | ≥2.0 | Dashboard визуализация |
| gymnasium | ≥0.26 | RL интерфейс |
| stable-baselines3 | ≥2.0 | RL алгоритмы (опционально) |

```bash
pip install numpy pybullet pygame gymnasium
pip install stable-baselines3[extra]  # опционально
```

---

## Лицензия

Учебный проект по Reinforcement Learning
