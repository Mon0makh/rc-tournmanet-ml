"""
Car Arena - 3D среда на PyBullet для обучения с подкреплением.

Игра "Capture The Energy": машинки соревнуются за сбор кристаллов энергии
на арене с пересечённым рельефом.
"""

import pybullet as p
import pybullet_data
import numpy as np
import math
import random
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass, field


@dataclass
class CarState:
    """Состояние одной машинки."""
    body_id: int = -1
    energy: float = 100.0
    score: float = 0.0
    alive: bool = True
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    prev_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))  # Для расчёта ускорения
    orientation: np.ndarray = field(default_factory=lambda: np.zeros(4))
    wheel_ids: List[int] = field(default_factory=list)
    ammo: int = 3  # Количество снарядов (патронов)
    shoot_cooldown: int = 0  # Кулдаун между выстрелами (в шагах)


@dataclass
class Projectile:
    """Снаряд (шар)."""
    body_id: int
    owner_idx: int  # Индекс машинки-владельца
    bounces: int = 0  # Количество отскоков (макс 2)
    lifetime: int = 300  # Время жизни в шагах


@dataclass
class Crystal:
    """Энергетический кристалл."""
    body_id: int
    crystal_type: str  # 'green', 'blue', 'red'
    position: np.ndarray
    energy_value: float
    collected: bool = False
    respawn_timer: int = 0  # Шагов до респавна


class CarArenaEnv:
    """
    3D арена с машинками на PyBullet.

    Особенности:
    - Пересечённый рельеф (heightfield)
    - Физика колёс и столкновений
    - Зрение: RGB + Depth камера 64x30
    - Система энергии и кристаллов
    """

    # Параметры камеры
    CAM_WIDTH = 85
    CAM_HEIGHT = 50
    CAM_FOV = 90
    CAM_NEAR = 0.1
    CAM_FAR = 20.0

    # Параметры арены
    ARENA_SIZE = 30.0
    TERRAIN_SCALE = 0.08  # Высота рельефа (уменьшена для лучшей проходимости)

    # Параметры игры
    MAX_ENERGY = 200.0
    START_ENERGY = 150.0
    ENERGY_DRAIN_MOVE = 0.005  # За шаг при движении (уменьшено)
    ENERGY_DRAIN_UPHILL = 0.01  # Дополнительно на подъёме
    COLLISION_DAMAGE = 1.0  # Урон от столкновения (уменьшен)
    WIN_SCORE = 200.0  # Очки для победы (уменьшены для быстрых матчей)

    def __init__(
        self,
        num_cars: int = 2,
        num_crystals: int = 15,
        max_steps: int = 2000,
        render: bool = True,
        seed: int = 42,
    ):
        self.num_cars = num_cars
        self.num_crystals = num_crystals
        self.max_steps = max_steps
        self.render_mode = render
        self._rng = random.Random(seed)
        np.random.seed(seed)

        # PyBullet
        self.physics_client = -1
        self.terrain_id = -1

        # Состояние
        self.cars: List[CarState] = []
        self.crystals: List[Crystal] = []
        self.projectiles: List[Projectile] = []  # Активные снаряды
        self.obstacles: List[int] = []
        self.obstacle_info: List[Dict] = []  # Info for minimap: {type, x, y, size, angle}
        self.steps_done = 0

        # Параметры снарядов
        self.PROJECTILE_SPEED = 15.0  # Скорость снаряда
        self.PROJECTILE_RADIUS = 0.15  # Радиус шара
        self.PROJECTILE_DAMAGE_FACTOR = 3.0  # Делит энергию врага на это число
        self.SHOOT_COOLDOWN = 30  # Кулдаун между выстрелами (шагов)
        self.MAX_BOUNCES = 2  # Максимум отскоков

        # Heightfield data
        self.heightfield_data = None
        self.heightfield_rows = 128
        self.heightfield_cols = 128

        # Зоны поверхности (для разной физики)
        self.mud_zones: List[Tuple[float, float, float]] = []  # (x, y, radius)
        self.ice_zones: List[Tuple[float, float, float]] = []

        self._setup_physics()

    def _setup_physics(self) -> None:
        """Инициализация PyBullet."""
        if self.physics_client >= 0:
            p.disconnect(self.physics_client)

        if self.render_mode:
            self.physics_client = p.connect(p.GUI)
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)
            p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0)
            # Чёрное небо
            p.configureDebugVisualizer(rgbBackground=[0.0, 0.0, 0.0])
            p.resetDebugVisualizerCamera(
                cameraDistance=25,
                cameraYaw=45,
                cameraPitch=-45,
                cameraTargetPosition=[0, 0, 0]
            )
        else:
            self.physics_client = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -10)
        p.setTimeStep(1/240)

    def _generate_heightfield(self) -> np.ndarray:
        """Генерация карты высот с интересным рельефом."""
        rows, cols = self.heightfield_rows, self.heightfield_cols

        # Базовый шум Перлина (упрощённый)
        heightfield = np.zeros((rows, cols))

        # Несколько октав шума
        for octave in range(4):
            freq = 2 ** octave
            amp = 1.0 / (octave + 1)

            for i in range(rows):
                for j in range(cols):
                    # Синусоидальный шум
                    x = i / rows * freq * 2 * math.pi
                    y = j / cols * freq * 2 * math.pi

                    noise = math.sin(x + self._rng.random()) * math.cos(y + self._rng.random())
                    noise += math.sin(x * 1.5) * math.sin(y * 0.7)
                    heightfield[i, j] += noise * amp

        # Добавляем холмы
        num_hills = self._rng.randint(3, 6)
        for _ in range(num_hills):
            cx = self._rng.randint(20, rows - 20)
            cy = self._rng.randint(20, cols - 20)
            radius = self._rng.randint(10, 25)
            height = self._rng.uniform(0.5, 1.5)

            for i in range(max(0, cx - radius), min(rows, cx + radius)):
                for j in range(max(0, cy - radius), min(cols, cy + radius)):
                    dist = math.sqrt((i - cx)**2 + (j - cy)**2)
                    if dist < radius:
                        factor = 1 - (dist / radius) ** 2
                        heightfield[i, j] += height * factor

        # Добавляем впадины/кратеры
        num_craters = self._rng.randint(2, 4)
        for _ in range(num_craters):
            cx = self._rng.randint(15, rows - 15)
            cy = self._rng.randint(15, cols - 15)
            radius = self._rng.randint(8, 15)
            depth = self._rng.uniform(0.3, 0.8)

            for i in range(max(0, cx - radius), min(rows, cx + radius)):
                for j in range(max(0, cy - radius), min(cols, cy + radius)):
                    dist = math.sqrt((i - cx)**2 + (j - cy)**2)
                    if dist < radius:
                        factor = 1 - (dist / radius) ** 2
                        heightfield[i, j] -= depth * factor

        # Нормализация
        heightfield = (heightfield - heightfield.min()) / (heightfield.max() - heightfield.min() + 1e-6)
        heightfield *= self.TERRAIN_SCALE * 10  # Масштаб высоты

        return heightfield

    def _create_terrain(self) -> None:
        """Создание terrain - плоскость с небольшими холмами."""
        # Создаём чёрный skybox (куб изнутри) для камеры
        sky_size = 90.0
        # 8 вершин куба
        s = sky_size
        vertices = [
            [-s, -s, -s], [s, -s, -s], [s, s, -s], [-s, s, -s],  # Низ
            [-s, -s, s], [s, -s, s], [s, s, s], [-s, s, s],      # Верх
        ]
        # Индексы развёрнуты для внутренней стороны куба
        indices = [
            # Низ (дно)
            0, 1, 2,  0, 2, 3,
            # Верх (потолок)
            4, 6, 5,  4, 7, 6,
            # Передняя стена (Y-)
            0, 5, 1,  0, 4, 5,
            # Задняя стена (Y+)
            2, 7, 3,  2, 6, 7,
            # Левая стена (X-)
            0, 7, 4,  0, 3, 7,
            # Правая стена (X+)
            1, 5, 6,  1, 6, 2,
        ]

        sky_visual = p.createVisualShape(
            p.GEOM_MESH,
            vertices=vertices,
            indices=indices,
            rgbaColor=[0.0, 0.0, 0.0, 1.0]  # Чёрное небо
        )
        p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=sky_visual,
            basePosition=[0, 0, 40]  # Центр куба выше земли
        )

        # Создаём плоскую поверхность как основу
        plane_shape = p.createCollisionShape(p.GEOM_PLANE)
        self.terrain_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=plane_shape,
            basePosition=[0, 0, 0]
        )
        p.changeVisualShape(self.terrain_id, -1, rgbaColor=[0.35, 0.45, 0.3, 1])

        # Добавляем холмы как отдельные объекты (избегаем зону спавна)
        self.heightfield_data = np.zeros((self.heightfield_rows, self.heightfield_cols))
        self.hills_info: List[Dict] = []  # Info for minimap
        spawn_radius = self.ARENA_SIZE / 4

        num_hills = self._rng.randint(5, 10)
        for _ in range(num_hills):
            # Случайная позиция холма (избегаем зону спавна)
            for attempt in range(10):
                hx = self._rng.uniform(-self.ARENA_SIZE/2.5, self.ARENA_SIZE/2.5)
                hy = self._rng.uniform(-self.ARENA_SIZE/2.5, self.ARENA_SIZE/2.5)
                dist_from_spawn = math.sqrt(hx**2 + hy**2)
                # Не ставим холмы близко к spawn_radius
                if abs(dist_from_spawn - spawn_radius) > 3.0:
                    break

            radius = self._rng.uniform(1.0, 2.5)
            height = self._rng.uniform(0.15, 0.35)

            # Сохраняем информацию о холме для миникарты
            self.hills_info.append({
                'x': hx, 'y': hy,
                'radius': radius,
                'height': height
            })

            # Создаём холм как приплюснутую сферу
            hill_shape = p.createCollisionShape(
                p.GEOM_SPHERE,
                radius=radius
            )
            hill_visual = p.createVisualShape(
                p.GEOM_SPHERE,
                radius=radius,
                rgbaColor=[0.45, 0.55, 0.35, 1]
            )
            # Холм частично под землёй
            p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=hill_shape,
                baseVisualShapeIndex=hill_visual,
                basePosition=[hx, hy, -radius + height]
            )

    def _create_obstacles(self) -> None:
        """Создание препятствий на арене."""
        self.obstacles = []
        self.obstacle_info = []

        # Рампы для прыжков
        num_ramps = self._rng.randint(2, 4)
        for _ in range(num_ramps):
            x = self._rng.uniform(-self.ARENA_SIZE/3, self.ARENA_SIZE/3)
            y = self._rng.uniform(-self.ARENA_SIZE/3, self.ARENA_SIZE/3)
            angle = self._rng.uniform(0, 2 * math.pi)

            ramp_shape = p.createCollisionShape(
                p.GEOM_BOX,
                halfExtents=[1.5, 0.5, 0.3]
            )
            ramp_visual = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=[1.5, 0.5, 0.3],
                rgbaColor=[0.6, 0.4, 0.2, 1]
            )

            z = self._get_terrain_height(x, y) + 0.15
            ramp_id = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=ramp_shape,
                baseVisualShapeIndex=ramp_visual,
                basePosition=[x, y, z],
                baseOrientation=p.getQuaternionFromEuler([0.3, 0, angle])
            )
            self.obstacles.append(ramp_id)
            self.obstacle_info.append({
                'type': 'ramp',
                'x': x, 'y': y,
                'width': 1.5, 'height': 0.5,
                'angle': angle
            })

        # Каменные блоки
        num_rocks = self._rng.randint(5, 10)
        for _ in range(num_rocks):
            x = self._rng.uniform(-self.ARENA_SIZE/2.5, self.ARENA_SIZE/2.5)
            y = self._rng.uniform(-self.ARENA_SIZE/2.5, self.ARENA_SIZE/2.5)
            size = self._rng.uniform(0.3, 0.8)

            rock_shape = p.createCollisionShape(
                p.GEOM_BOX,
                halfExtents=[size, size, size]
            )
            rock_visual = p.createVisualShape(
                p.GEOM_BOX,
                halfExtents=[size, size, size],
                rgbaColor=[0.5, 0.5, 0.5, 1]
            )

            z = self._get_terrain_height(x, y) + size
            rock_id = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=rock_shape,
                baseVisualShapeIndex=rock_visual,
                basePosition=[x, y, z]
            )
            self.obstacles.append(rock_id)
            self.obstacle_info.append({
                'type': 'rock',
                'x': x, 'y': y,
                'size': size
            })

        # Тороидальная карта - без стен (телепортация на другую сторону)
        # Стены не создаём - вместо этого телепортируем машинки в step()

        # Создаём зоны грязи и льда
        self._create_surface_zones()

    def _create_surface_zones(self) -> None:
        """Создание зон с разной поверхностью (визуальные маркеры)."""
        self.mud_zones = []
        self.ice_zones = []

        spawn_radius = self.ARENA_SIZE / 4  # Радиус спавна машинок

        # Зоны грязи (коричневые круги) - подальше от спавна
        for _ in range(3):
            # Генерируем позиции вдали от точек спавна
            x = self._rng.uniform(-self.ARENA_SIZE/4, self.ARENA_SIZE/4)
            y = self._rng.uniform(-self.ARENA_SIZE/4, self.ARENA_SIZE/4)
            radius = self._rng.uniform(1.5, 2.5)  # Меньше радиус
            self.mud_zones.append((x, y, radius))

            # Визуальный маркер
            z = self._get_terrain_height(x, y) + 0.01
            mud_visual = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=radius,
                length=0.02,
                rgbaColor=[0.4, 0.25, 0.1, 0.7]
            )
            p.createMultiBody(
                baseMass=0,
                baseVisualShapeIndex=mud_visual,
                basePosition=[x, y, z]
            )

        # Зоны льда (голубые круги) - подальше от спавна
        for _ in range(2):
            x = self._rng.uniform(-self.ARENA_SIZE/4, self.ARENA_SIZE/4)
            y = self._rng.uniform(-self.ARENA_SIZE/4, self.ARENA_SIZE/4)
            radius = self._rng.uniform(1.5, 2.0)  # Меньше радиус
            self.ice_zones.append((x, y, radius))

            z = self._get_terrain_height(x, y) + 0.01
            ice_visual = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=radius,
                length=0.02,
                rgbaColor=[0.7, 0.9, 1.0, 0.6]
            )
            p.createMultiBody(
                baseMass=0,
                baseVisualShapeIndex=ice_visual,
                basePosition=[x, y, z]
            )

    def _get_terrain_height(self, x: float, y: float) -> float:
        """Получение высоты terrain в точке (x, y)."""
        # С плоской поверхностью высота всегда 0
        return 0.0

    def _create_car(self, car_index: int) -> CarState:
        """Создание машинки с raycast vehicle физикой."""
        # Случайная позиция спавна
        spawn_radius = self._rng.uniform(self.ARENA_SIZE / 6, self.ARENA_SIZE / 3)
        spawn_angle = self._rng.uniform(0, 2 * math.pi)
        x = spawn_radius * math.cos(spawn_angle)
        y = spawn_radius * math.sin(spawn_angle)
        z = self._get_terrain_height(x, y) + 0.3  # Немного над землёй

        # Случайный угол поворота машинки
        car_rotation = self._rng.uniform(0, 2 * math.pi)

        # Цвет машинки
        colors = [
            [0.8, 0.2, 0.2, 1],  # Красная
            [0.2, 0.2, 0.8, 1],  # Синяя
            [0.2, 0.8, 0.2, 1],  # Зелёная
            [0.8, 0.8, 0.2, 1],  # Жёлтая
        ]
        color = colors[car_index % len(colors)]

        # Корпус машинки (более низкий центр масс)
        chassis_shape = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[0.5, 0.3, 0.1]
        )
        chassis_visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[0.5, 0.3, 0.1],
            rgbaColor=color
        )

        # Создаём корпус машинки со случайным углом поворота
        car_id = p.createMultiBody(
            baseMass=20.0,  # Тяжелее для стабильности
            baseCollisionShapeIndex=chassis_shape,
            baseVisualShapeIndex=chassis_visual,
            basePosition=[x, y, z],
            baseOrientation=p.getQuaternionFromEuler([0, 0, car_rotation]),
            baseInertialFramePosition=[0, 0, -0.05]  # Низкий центр масс
        )

        # Настройка физики корпуса
        p.changeDynamics(
            car_id, -1,
            lateralFriction=0.8,
            spinningFriction=0.1,
            rollingFriction=0.01,
            linearDamping=0.05,  # Уменьшено для лучшего движения
            angularDamping=0.3   # Уменьшено для лучшего поворота
        )

        # Параметры колёс
        wheel_radius = 0.15
        wheel_width = 0.1
        suspension_rest_length = 0.15

        # Позиции колёс относительно корпуса
        wheel_positions = [
            [0.35, 0.32, 0.0],   # Переднее правое
            [0.35, -0.32, 0.0],  # Переднее левое
            [-0.35, 0.32, 0.0],  # Заднее правое
            [-0.35, -0.32, 0.0], # Заднее левое
        ]

        # Визуальные колёса (для отображения)
        wheel_ids = []
        for i, wheel_pos in enumerate(wheel_positions):
            wheel_visual = p.createVisualShape(
                p.GEOM_CYLINDER,
                radius=wheel_radius,
                length=wheel_width,
                rgbaColor=[0.15, 0.15, 0.15, 1]
            )

            # Колесо повёрнуто на 90 градусов (лежит на боку)
            wheel_orn = p.getQuaternionFromEuler([math.pi/2, 0, 0])

            wheel_id = p.createMultiBody(
                baseMass=0,  # Нет массы - только визуал
                baseVisualShapeIndex=wheel_visual,
                basePosition=[
                    x + wheel_pos[0],
                    y + wheel_pos[1],
                    z + wheel_pos[2] - suspension_rest_length
                ],
                baseOrientation=wheel_orn
            )
            wheel_ids.append(wheel_id)

        car_state = CarState(
            body_id=car_id,
            energy=self.START_ENERGY,
            score=0.0,
            alive=True,
            position=np.array([x, y, z]),
            wheel_ids=wheel_ids
        )

        # Сохраняем параметры колёс для симуляции
        car_state.wheel_positions = wheel_positions
        car_state.wheel_radius = wheel_radius
        car_state.suspension_rest = suspension_rest_length

        return car_state

    def _create_crystal_shape(self, crystal_type: str, color: List[float]) -> Tuple[int, int]:
        """Создание формы кристалла в зависимости от типа.

        Green: Ромб (двойная пирамида) - обычный кристалл
        Blue: Пирамида вершиной вверх - ценный кристалл
        Red: Перевернутая пирамида - опасный кристалл
        """
        if crystal_type == 'green':
            # Ромб (октаэдр) - две пирамиды основаниями друг к другу
            # Используем два конуса
            top_visual = p.createVisualShape(
                p.GEOM_MESH,
                vertices=[
                    [0, 0, 0.3],      # верхняя вершина
                    [0.2, 0, 0],      # основание
                    [0, 0.2, 0],
                    [-0.2, 0, 0],
                    [0, -0.2, 0],
                    [0, 0, -0.3],     # нижняя вершина
                ],
                indices=[
                    0, 1, 2,  0, 2, 3,  0, 3, 4,  0, 4, 1,  # верхняя пирамида
                    5, 2, 1,  5, 3, 2,  5, 4, 3,  5, 1, 4,  # нижняя пирамида
                ],
                rgbaColor=color
            )
            crystal_shape = p.createCollisionShape(p.GEOM_SPHERE, radius=0.2)

        elif crystal_type == 'blue':
            # Пирамида вершиной вверх
            top_visual = p.createVisualShape(
                p.GEOM_MESH,
                vertices=[
                    [0, 0, 0.4],       # вершина
                    [0.25, 0.25, 0],   # основание
                    [-0.25, 0.25, 0],
                    [-0.25, -0.25, 0],
                    [0.25, -0.25, 0],
                ],
                indices=[
                    0, 1, 2,  0, 2, 3,  0, 3, 4,  0, 4, 1,  # боковые грани
                    1, 3, 2,  1, 4, 3,  # основание
                ],
                rgbaColor=color
            )
            crystal_shape = p.createCollisionShape(p.GEOM_SPHERE, radius=0.25)

        else:  # red
            # Перевёрнутая пирамида (вершиной вниз) - опасность!
            top_visual = p.createVisualShape(
                p.GEOM_MESH,
                vertices=[
                    [0, 0, -0.35],      # вершина внизу
                    [0.25, 0.25, 0.15],  # основание вверху
                    [-0.25, 0.25, 0.15],
                    [-0.25, -0.25, 0.15],
                    [0.25, -0.25, 0.15],
                ],
                indices=[
                    0, 2, 1,  0, 3, 2,  0, 4, 3,  0, 1, 4,  # боковые грани
                    1, 2, 3,  1, 3, 4,  # основание (верх)
                ],
                rgbaColor=color
            )
            crystal_shape = p.createCollisionShape(p.GEOM_SPHERE, radius=0.25)

        return crystal_shape, top_visual

    def _create_crystals(self) -> None:
        """Создание кристаллов энергии."""
        self.crystals = []

        crystal_configs = [
            ('green', 0.7, 20.0, [1.0, 1.0, 1.0, 0.9]),   # 70% белые - ромб
            ('blue', 0.2, 50.0, [1.0, 1.0, 1.0, 0.9]),    # 20% белые - пирамида
            ('red', 0.1, -30.0, [1.0, 1.0, 1.0, 0.9]),    # 10% белые - перевёрнутая пирамида
        ]

        for i in range(self.num_crystals):
            # Выбираем тип кристалла
            rand = self._rng.random()
            cumulative = 0
            for crystal_type, prob, energy, color in crystal_configs:
                cumulative += prob
                if rand <= cumulative:
                    break

            # Позиция
            x = self._rng.uniform(-self.ARENA_SIZE/2.5, self.ARENA_SIZE/2.5)
            y = self._rng.uniform(-self.ARENA_SIZE/2.5, self.ARENA_SIZE/2.5)
            z = self._get_terrain_height(x, y) + 0.3

            # Синие кристаллы появляются в опасных местах (на холмах)
            if crystal_type == 'blue':
                # Ищем высокую точку
                best_z = z
                for _ in range(10):
                    tx = self._rng.uniform(-self.ARENA_SIZE/2.5, self.ARENA_SIZE/2.5)
                    ty = self._rng.uniform(-self.ARENA_SIZE/2.5, self.ARENA_SIZE/2.5)
                    tz = self._get_terrain_height(tx, ty)
                    if tz > best_z:
                        x, y, z = tx, ty, tz + 0.3
                        best_z = tz

            # Создаём кристалл с уникальной формой
            crystal_shape, crystal_visual = self._create_crystal_shape(crystal_type, color)

            crystal_id = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=crystal_shape,
                baseVisualShapeIndex=crystal_visual,
                basePosition=[x, y, z],
                baseOrientation=p.getQuaternionFromEuler([0, 0, self._rng.uniform(0, math.pi)])
            )

            self.crystals.append(Crystal(
                body_id=crystal_id,
                crystal_type=crystal_type,
                position=np.array([x, y, z]),
                energy_value=energy
            ))

    def _respawn_crystal(self, crystal: Crystal) -> None:
        """Респавн собранного кристалла."""
        x = self._rng.uniform(-self.ARENA_SIZE/2.5, self.ARENA_SIZE/2.5)
        y = self._rng.uniform(-self.ARENA_SIZE/2.5, self.ARENA_SIZE/2.5)
        z = self._get_terrain_height(x, y) + 0.3

        crystal.position = np.array([x, y, z])
        crystal.collected = False

        p.resetBasePositionAndOrientation(
            crystal.body_id,
            [x, y, z],
            p.getQuaternionFromEuler([0, 0, self._rng.uniform(0, math.pi)])
        )

    def reset(self) -> Dict[int, Dict[str, np.ndarray]]:
        """
        Сброс среды.

        Возвращает словарь наблюдений для каждой машинки:
        {car_index: {'grayscale': array, 'depth': array, 'state': array}}
        """
        # Очищаем снаряды
        for proj in self.projectiles:
            try:
                p.removeBody(proj.body_id)
            except:
                pass
        self.projectiles = []

        # Очистка
        p.resetSimulation(self.physics_client)
        self._setup_physics()

        # Создаём мир
        self._create_terrain()
        self._create_obstacles()
        self._create_crystals()

        # Создаём машинки
        self.cars = []
        for i in range(self.num_cars):
            car = self._create_car(i)
            self.cars.append(car)

        self.steps_done = 0

        # Несколько шагов физики для стабилизации
        for _ in range(20):
            p.stepSimulation()

        return self._get_observations()

    def _get_car_camera(self, car: CarState) -> Tuple[np.ndarray, np.ndarray]:
        """
        Получение изображения с камеры машинки.

        Возвращает: (grayscale_image, depth_image) размера (50, 85)
        grayscale_image - чёрно-белое изображение (50, 85) uint8
        depth_image - карта глубины (50, 85) float32
        """
        pos, orn = p.getBasePositionAndOrientation(car.body_id)

        # Направление взгляда (вперёд от машинки)
        rot_matrix = p.getMatrixFromQuaternion(orn)
        forward = [rot_matrix[0], rot_matrix[3], rot_matrix[6]]
        up = [rot_matrix[2], rot_matrix[5], rot_matrix[8]]

        # Позиция камеры (чуть выше и впереди)
        cam_pos = [
            pos[0] + forward[0] * 0.3,
            pos[1] + forward[1] * 0.3,
            pos[2] + 0.3
        ]

        target_pos = [
            pos[0] + forward[0] * 5,
            pos[1] + forward[1] * 5,
            pos[2] + 0.2
        ]

        # Матрицы проекции и вида
        view_matrix = p.computeViewMatrix(cam_pos, target_pos, up)
        proj_matrix = p.computeProjectionMatrixFOV(
            fov=self.CAM_FOV,
            aspect=self.CAM_WIDTH / self.CAM_HEIGHT,
            nearVal=self.CAM_NEAR,
            farVal=self.CAM_FAR
        )

        # Рендеринг
        _, _, rgb, depth, _ = p.getCameraImage(
            width=self.CAM_WIDTH,
            height=self.CAM_HEIGHT,
            viewMatrix=view_matrix,
            projectionMatrix=proj_matrix,
            renderer=p.ER_TINY_RENDERER
        )

        # Преобразование в numpy
        rgb = np.array(rgb, dtype=np.uint8).reshape(self.CAM_HEIGHT, self.CAM_WIDTH, 4)
        rgb = rgb[:, :, :3]  # Убираем альфа-канал

        # Конвертируем в grayscale (чёрно-белое)
        # Используем стандартные веса для преобразования: 0.299*R + 0.587*G + 0.114*B
        grayscale = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.uint8)

        depth = np.array(depth, dtype=np.float32).reshape(self.CAM_HEIGHT, self.CAM_WIDTH)
        # Преобразование в линейную глубину
        depth = self.CAM_FAR * self.CAM_NEAR / (self.CAM_FAR - (self.CAM_FAR - self.CAM_NEAR) * depth)

        return grayscale, depth

    def _get_observations(self) -> Dict[int, Dict[str, np.ndarray]]:
        """Получение наблюдений для всех машинок."""
        observations = {}

        for i, car in enumerate(self.cars):
            if not car.alive:
                # Нулевые наблюдения для мёртвых машинок
                observations[i] = {
                    'grayscale': np.zeros((self.CAM_HEIGHT, self.CAM_WIDTH), dtype=np.uint8),
                    'depth': np.zeros((self.CAM_HEIGHT, self.CAM_WIDTH), dtype=np.float32),
                    'state': np.zeros(21, dtype=np.float32)  # 21 значение (включая ammo и can_shoot)
                }
                continue

            # Обновляем состояние
            pos, orn = p.getBasePositionAndOrientation(car.body_id)
            vel, _ = p.getBaseVelocity(car.body_id)

            # Сохраняем предыдущую скорость для расчёта ускорения
            car.prev_velocity = car.velocity.copy()
            car.position = np.array(pos)
            car.velocity = np.array(vel)
            car.orientation = np.array(orn)

            # Камера (grayscale + depth)
            grayscale, depth = self._get_car_camera(car)

            # Направление машинки (forward vector)
            rot_matrix = p.getMatrixFromQuaternion(orn)
            forward = np.array([rot_matrix[0], rot_matrix[3], rot_matrix[6]])
            right = np.array([rot_matrix[1], rot_matrix[4], rot_matrix[7]])
            up = np.array([rot_matrix[2], rot_matrix[5], rot_matrix[8]])

            # Компас: угол относительно севера (оси Y+)
            # yaw = atan2(forward_x, forward_y) - угол от севера по часовой
            compass_angle = math.atan2(forward[0], forward[1])  # [-pi, pi]

            # Направление к центру арены (0, 0) в локальных координатах
            to_center = np.array([-pos[0], -pos[1], 0])
            dist_to_center = np.linalg.norm(to_center[:2])
            if dist_to_center > 0.1:
                to_center_norm = to_center / dist_to_center
                # Проекция на forward и right даёт направление к центру
                center_forward = np.dot(to_center_norm, forward)  # >0 = центр впереди
                center_right = np.dot(to_center_norm, right)      # >0 = центр справа
            else:
                center_forward = 0.0
                center_right = 0.0

            # Направление гравитации в локальных координатах машинки
            # (показывает куда "вниз" относительно машинки)
            gravity_world = np.array([0, 0, -1])
            gravity_local_forward = np.dot(gravity_world, forward)  # наклон вперёд
            gravity_local_right = np.dot(gravity_world, right)      # наклон вбок
            gravity_local_up = np.dot(gravity_world, up)            # должно быть ~-1 если машина ровно

            euler = p.getEulerFromQuaternion(orn)

            # === ЛОКАЛЬНОЕ УСКОРЕНИЕ ===
            # Вычисляем ускорение в мировых координатах (dv/dt)
            # dt = 1/240 секунд (частота симуляции PyBullet)
            dt = 1.0 / 240.0
            accel_world = (car.velocity - car.prev_velocity) / dt

            # Проецируем ускорение на локальные оси машины
            accel_forward = np.dot(accel_world, forward)  # ускорение вперёд (+) / торможение (-)
            accel_right = np.dot(accel_world, right)      # ускорение вправо (+) / влево (-)
            accel_up = np.dot(accel_world, up)            # ускорение вверх (+) / вниз (-)

            # Расширенный вектор состояния (21 значение):
            # [energy, score, vx, vy, vz, roll, pitch, yaw,
            #  compass, dist_to_center, center_forward, center_right,
            #  gravity_forward, gravity_right, gravity_up, speed,
            #  accel_forward, accel_right, accel_up, ammo, can_shoot]
            speed = math.sqrt(vel[0]**2 + vel[1]**2)
            state = np.array([
                car.energy / self.MAX_ENERGY,           # 0: энергия [0, 1]
                car.score / self.WIN_SCORE,             # 1: счёт [0, 1]
                vel[0] / 10.0,                          # 2: скорость X (мировые)
                vel[1] / 10.0,                          # 3: скорость Y (мировые)
                vel[2] / 10.0,                          # 4: скорость Z (мировые)
                euler[0] / math.pi,                     # 5: roll (крен)
                euler[1] / math.pi,                     # 6: pitch (тангаж)
                euler[2] / math.pi,                     # 7: yaw (рыскание)
                compass_angle / math.pi,                # 8: компас [-1, 1]
                min(dist_to_center / 15.0, 1.0),        # 9: расстояние до центра [0, 1]
                center_forward,                         # 10: центр впереди? [-1, 1]
                center_right,                           # 11: центр справа? [-1, 1]
                gravity_local_forward,                  # 12: наклон вперёд [-1, 1]
                gravity_local_right,                    # 13: наклон вбок [-1, 1]
                gravity_local_up,                       # 14: вертикаль [-1, 1]
                min(speed / 10.0, 1.0),                 # 15: скорость [0, 1]
                np.clip(accel_forward / 50.0, -1, 1),   # 16: ускорение вперёд [-1, 1]
                np.clip(accel_right / 50.0, -1, 1),     # 17: ускорение вправо [-1, 1]
                np.clip(accel_up / 50.0, -1, 1),        # 18: ускорение вверх [-1, 1]
                car.ammo / 3.0,                         # 19: патроны [0, 1]
                1.0 if car.shoot_cooldown == 0 else 0.0 # 20: можно стрелять? {0, 1}
            ], dtype=np.float32)

            observations[i] = {
                'grayscale': grayscale,
                'depth': depth,
                'state': state
            }

        return observations

    def _check_surface_effects(self, car: CarState) -> Tuple[float, float]:
        """
        Проверка эффектов поверхности.
        Возвращает: (speed_multiplier, friction_multiplier)
        """
        x, y = car.position[0], car.position[1]

        # Грязь - замедление
        for mx, my, radius in self.mud_zones:
            if (x - mx)**2 + (y - my)**2 < radius**2:
                return (0.5, 1.5)  # Медленнее, больше трения

        # Лёд - скольжение
        for ix, iy, radius in self.ice_zones:
            if (x - ix)**2 + (y - iy)**2 < radius**2:
                return (1.2, 0.3)  # Быстрее, меньше трения

        return (1.0, 1.0)

    def _update_wheel_visuals(self) -> None:
        """Обновляет позиции визуальных колёс."""
        for car in self.cars:
            if not car.alive:
                continue

            pos, orn = p.getBasePositionAndOrientation(car.body_id)
            rot_matrix = p.getMatrixFromQuaternion(orn)
            forward = [rot_matrix[0], rot_matrix[3], rot_matrix[6]]
            right = [rot_matrix[1], rot_matrix[4], rot_matrix[7]]
            up = [rot_matrix[2], rot_matrix[5], rot_matrix[8]]

            wheel_positions = getattr(car, 'wheel_positions', [])
            wheel_radius = getattr(car, 'wheel_radius', 0.15)
            suspension_rest = getattr(car, 'suspension_rest', 0.2)

            for i, (wheel_id, wheel_pos) in enumerate(zip(car.wheel_ids, wheel_positions)):
                # Вычисляем мировую позицию колеса
                wheel_world = [
                    pos[0] + forward[0] * wheel_pos[0] + right[0] * wheel_pos[1],
                    pos[1] + forward[1] * wheel_pos[0] + right[1] * wheel_pos[1],
                    pos[2] + forward[2] * wheel_pos[0] + right[2] * wheel_pos[1] - suspension_rest,
                ]

                # Raycast вниз для определения высоты колеса
                ray_start = [wheel_world[0], wheel_world[1], wheel_world[2] + 0.3]
                ray_end = [wheel_world[0], wheel_world[1], wheel_world[2] - 0.3]

                ray_result = p.rayTest(ray_start, ray_end)
                if ray_result[0][0] != -1 and ray_result[0][0] != car.body_id:
                    # Колесо касается поверхности
                    hit_pos = ray_result[0][3]
                    wheel_world[2] = hit_pos[2] + wheel_radius
                else:
                    # Колесо в воздухе - используем позицию подвески
                    wheel_world[2] = pos[2] - suspension_rest

                # Ориентация колеса (повёрнуто на 90 градусов + ориентация машинки)
                euler = list(p.getEulerFromQuaternion(orn))
                wheel_orn = p.getQuaternionFromEuler([math.pi/2, 0, euler[2]])

                p.resetBasePositionAndOrientation(wheel_id, wheel_world, wheel_orn)

    def step(
        self, actions: Dict[int, np.ndarray]
    ) -> Tuple[Dict[int, Dict[str, np.ndarray]], Dict[int, float], Dict[int, bool], Dict[str, Any]]:
        """
        Шаг симуляции.

        Параметры:
            actions: {car_index: [throttle, brake, steering, shoot]}
                - throttle: [0, 1] - газ вперёд (0 = нет газа, 1 = полный газ)
                - brake: [0, 1] - тормоз/задний ход (0 = нет, 1 = полный тормоз/назад)
                - steering: [-1, 1] - руль (-1 = влево, 1 = вправо)
                - shoot: [0, 1] - выстрел (>0.5 = стрелять)

        Возвращает:
            observations, rewards, dones, info
        """
        self.steps_done += 1
        rewards = {i: 0.0 for i in range(self.num_cars)}
        dones = {i: False for i in range(self.num_cars)}
        info = {'step': self.steps_done}

        # Применяем действия
        for car_idx, action in actions.items():
            car = self.cars[car_idx]
            if not car.alive:
                continue

            # Поддержка форматов: [throttle, steering], [throttle, brake, steering], [throttle, brake, steering, shoot]
            if len(action) >= 4:
                throttle = float(np.clip(action[0], 0, 1))  # Газ [0, 1]
                brake = float(np.clip(action[1], 0, 1))     # Тормоз/назад [0, 1]
                steering = float(np.clip(action[2], -1, 1)) # Руль [-1, 1]
                shoot = float(action[3]) > 0.5              # Выстрел (bool)
            elif len(action) >= 3:
                throttle = float(np.clip(action[0], 0, 1))
                brake = float(np.clip(action[1], 0, 1))
                steering = float(np.clip(action[2], -1, 1))
                shoot = False
            else:
                # Старый формат: throttle в [-1, 1], где отрицательное = назад
                old_throttle = float(np.clip(action[0], -1, 1))
                if old_throttle >= 0:
                    throttle = old_throttle
                    brake = 0.0
                else:
                    throttle = 0.0
                    brake = -old_throttle
                steering = float(np.clip(action[1], -1, 1))
                shoot = False

            # Эффекты поверхности
            speed_mult, friction_mult = self._check_surface_effects(car)

            # Получаем текущее состояние
            pos, orn = p.getBasePositionAndOrientation(car.body_id)
            vel, ang_vel = p.getBaseVelocity(car.body_id)
            rot_matrix = p.getMatrixFromQuaternion(orn)
            forward = [rot_matrix[0], rot_matrix[3], rot_matrix[6]]
            right = [rot_matrix[1], rot_matrix[4], rot_matrix[7]]
            up = [rot_matrix[2], rot_matrix[5], rot_matrix[8]]

            euler = p.getEulerFromQuaternion(orn)
            roll, pitch = euler[0], euler[1]

            # Стабилизация - если машинка перевернулась
            if abs(roll) > 0.8 or abs(pitch) > 0.8:
                correction_torque = [-roll * 100.0, -pitch * 100.0, 0]
                p.applyExternalTorque(car.body_id, -1, correction_torque, p.WORLD_FRAME)

            # Проверяем на земле ли машинка (простая проверка по высоте)
            is_grounded = pos[2] < 0.3

            # Текущая скорость
            speed = math.sqrt(vel[0]**2 + vel[1]**2)

            # Определяем направление движения (вперёд или назад)
            forward_vel = vel[0] * forward[0] + vel[1] * forward[1]

            # Детекция застревания: если газ нажат, но скорость очень низкая
            if throttle > 0.3 and speed < 0.5:
                car.stuck_counter = getattr(car, 'stuck_counter', 0) + 1
                if car.stuck_counter > 10:  # Застряли на 10+ шагов
                    # Проверяем есть ли столкновения с другими машинами
                    has_car_collision = False
                    for other_car in self.cars:
                        if other_car.body_id != car.body_id and other_car.alive:
                            contacts = p.getContactPoints(car.body_id, other_car.body_id)
                            if contacts:
                                has_car_collision = True
                                break

                    if has_car_collision or car.stuck_counter > 20:
                        # Сильное застревание - телепортируем в случайную позицию
                        random_angle = self._rng.uniform(0, 2 * math.pi)
                        teleport_dist = 3.0  # Телепортируем на 3 метра от текущей позиции
                        new_x = pos[0] + math.cos(random_angle) * teleport_dist
                        new_y = pos[1] + math.sin(random_angle) * teleport_dist

                        # Ограничиваем позицию границами арены
                        half_size = self.ARENA_SIZE / 2 - 2
                        new_x = max(-half_size, min(half_size, new_x))
                        new_y = max(-half_size, min(half_size, new_y))

                        # Высота над террейном
                        new_z = self._get_terrain_height(new_x, new_y) + 0.5

                        # Телепортируем машину
                        p.resetBasePositionAndOrientation(
                            car.body_id,
                            [new_x, new_y, new_z],
                            p.getQuaternionFromEuler([0, 0, random_angle])
                        )
                        # Сбрасываем скорость
                        p.resetBaseVelocity(car.body_id, [0, 0, 0], [0, 0, 0])

                        car.stuck_counter = 0
                    else:
                        # Лёгкое застревание - просто толчок
                        unstuck_force = 2000.0
                        random_angle = self._rng.uniform(0, 2 * math.pi)
                        force = [
                            math.cos(random_angle) * unstuck_force,
                            math.sin(random_angle) * unstuck_force,
                            800
                        ]
                        p.applyExternalForce(car.body_id, -1, force, pos, p.WORLD_FRAME)
                        random_torque = self._rng.uniform(-300, 300)
                        p.applyExternalTorque(car.body_id, -1, [0, 0, random_torque], p.WORLD_FRAME)
            else:
                car.stuck_counter = 0

            # === ГАЗ (вперёд) ===
            if throttle > 0:
                force_magnitude = throttle * 800.0
                force = [forward[0] * force_magnitude, forward[1] * force_magnitude, 0]
                p.applyExternalForce(car.body_id, -1, force, pos, p.WORLD_FRAME)

            # === ТОРМОЗ / ЗАДНИЙ ХОД ===
            if brake > 0:
                if forward_vel > 0.5:
                    # Едем вперёд - тормозим
                    brake_force = brake * 600.0
                    brake_vec = [
                        -forward[0] * brake_force * (forward_vel / max(speed, 0.1)),
                        -forward[1] * brake_force * (forward_vel / max(speed, 0.1)),
                        0
                    ]
                    p.applyExternalForce(car.body_id, -1, brake_vec, pos, p.WORLD_FRAME)
                else:
                    # Стоим или едем назад - даём задний ход
                    reverse_force = brake * 400.0  # Задний ход слабее
                    force = [-forward[0] * reverse_force, -forward[1] * reverse_force, 0]
                    p.applyExternalForce(car.body_id, -1, force, pos, p.WORLD_FRAME)

            # === РУЛЬ (поворот) ===
            turn_factor = 0.5 + min(0.5, speed / 5.0)
            torque = [0, 0, steering * 100.0 * turn_factor]
            p.applyExternalTorque(car.body_id, -1, torque, p.WORLD_FRAME)

            # Боковое трение (предотвращает занос)
            if is_grounded:
                lateral_vel = vel[0] * right[0] + vel[1] * right[1]
                anti_drift_force = [
                    -right[0] * lateral_vel * 15.0 * friction_mult,
                    -right[1] * lateral_vel * 15.0 * friction_mult,
                    0
                ]
                p.applyExternalForce(car.body_id, -1, anti_drift_force, pos, p.WORLD_FRAME)

            # Расход энергии
            energy_drain = self.ENERGY_DRAIN_MOVE * (0.5 + throttle + brake * 0.3)

            # Дополнительный расход на подъёме
            if hasattr(car, 'velocity') and len(car.velocity) > 2 and car.velocity[2] > 0.1:
                energy_drain += self.ENERGY_DRAIN_UPHILL

            car.energy -= energy_drain
            rewards[car_idx] -= energy_drain * 0.1  # Небольшой штраф за расход энергии

            # === СТРЕЛЬБА ===
            # Уменьшаем кулдаун
            if car.shoot_cooldown > 0:
                car.shoot_cooldown -= 1

            # Обработка выстрела
            if shoot and car.ammo > 0 and car.shoot_cooldown == 0:
                self._fire_projectile(car_idx, rewards)

        # Шаг физики
        for _ in range(4):  # 4 подшага для стабильности
            p.stepSimulation()

        # Тороидальная телепортация (замкнутая карта)
        self._wrap_positions()

        # Обновляем визуальные колёса
        self._update_wheel_visuals()

        # Обновляем снаряды (проверка отскоков и попаданий)
        self._update_projectiles(rewards)

        # Проверка столкновений и сбора кристаллов
        self._process_collisions(rewards)
        self._process_crystals(rewards)

        # Проверка условий окончания
        alive_cars = [i for i, car in enumerate(self.cars) if car.alive]

        for i, car in enumerate(self.cars):
            if car.energy <= 0:
                car.alive = False
                dones[i] = True
                rewards[i] -= 50.0  # Штраф за смерть

            if car.score >= self.WIN_SCORE:
                dones[i] = True
                rewards[i] += 100.0  # Бонус за победу
                info['winner'] = i

        # Последняя выжившая машинка побеждает
        if len(alive_cars) == 1:
            winner = alive_cars[0]
            rewards[winner] += 50.0
            info['winner'] = winner
            for i in range(self.num_cars):
                dones[i] = True

        # Лимит шагов
        if self.steps_done >= self.max_steps:
            for i in range(self.num_cars):
                dones[i] = True
            # Победитель - с максимальным счётом
            best_score = max(car.score for car in self.cars)
            for i, car in enumerate(self.cars):
                if car.score == best_score:
                    info['winner'] = i
                    break

        observations = self._get_observations()

        return observations, rewards, dones, info

    def _wrap_positions(self) -> None:
        """Тороидальная телепортация - выход за границу переносит на другую сторону."""
        half_size = self.ARENA_SIZE / 2

        for car in self.cars:
            if not car.alive:
                continue

            pos, orn = p.getBasePositionAndOrientation(car.body_id)
            vel, ang_vel = p.getBaseVelocity(car.body_id)

            new_x, new_y = pos[0], pos[1]
            wrapped = False

            # Телепортация по X
            if pos[0] > half_size:
                new_x = -half_size + (pos[0] - half_size)
                wrapped = True
            elif pos[0] < -half_size:
                new_x = half_size + (pos[0] + half_size)
                wrapped = True

            # Телепортация по Y
            if pos[1] > half_size:
                new_y = -half_size + (pos[1] - half_size)
                wrapped = True
            elif pos[1] < -half_size:
                new_y = half_size + (pos[1] + half_size)
                wrapped = True

            if wrapped:
                # Телепортируем машинку
                p.resetBasePositionAndOrientation(
                    car.body_id,
                    [new_x, new_y, pos[2]],
                    orn,
                    physicsClientId=self.physics_client
                )
                # Сохраняем скорость
                p.resetBaseVelocity(
                    car.body_id, vel, ang_vel,
                    physicsClientId=self.physics_client
                )

                # Телепортируем колёса (если есть)
                dx = new_x - pos[0]
                dy = new_y - pos[1]
                for wheel_id in car.wheel_ids:
                    try:
                        wheel_pos, wheel_orn = p.getBasePositionAndOrientation(
                            wheel_id, physicsClientId=self.physics_client
                        )
                        p.resetBasePositionAndOrientation(
                            wheel_id,
                            [wheel_pos[0] + dx, wheel_pos[1] + dy, wheel_pos[2]],
                            wheel_orn,
                            physicsClientId=self.physics_client
                        )
                    except Exception:
                        # Колесо может быть частью мультибоди
                        pass

    def _process_collisions(self, rewards: Dict[int, float]) -> None:
        """Обработка столкновений между машинками с резиновым отскоком."""
        BOUNCE_FORCE = 800.0  # Сила отскока

        for i, car_i in enumerate(self.cars):
            if not car_i.alive:
                continue

            for j, car_j in enumerate(self.cars):
                if i >= j or not car_j.alive:
                    continue

                # Проверяем контакт
                contacts = p.getContactPoints(car_i.body_id, car_j.body_id)
                if contacts:
                    # Обе машинки получают урон
                    car_i.energy -= self.COLLISION_DAMAGE
                    car_j.energy -= self.COLLISION_DAMAGE
                    rewards[i] -= 1.0
                    rewards[j] -= 1.0

                    # Резиновый отскок - отталкиваем машинки друг от друга
                    pos_i, _ = p.getBasePositionAndOrientation(car_i.body_id)
                    pos_j, _ = p.getBasePositionAndOrientation(car_j.body_id)

                    # Вектор от j к i
                    dx = pos_i[0] - pos_j[0]
                    dy = pos_i[1] - pos_j[1]
                    dist = math.sqrt(dx*dx + dy*dy) + 0.001  # Избегаем деления на 0

                    # Нормализуем
                    nx = dx / dist
                    ny = dy / dist

                    # Применяем силу отскока
                    p.applyExternalForce(
                        car_i.body_id, -1,
                        [nx * BOUNCE_FORCE, ny * BOUNCE_FORCE, 50],  # Немного вверх
                        pos_i, p.WORLD_FRAME
                    )
                    p.applyExternalForce(
                        car_j.body_id, -1,
                        [-nx * BOUNCE_FORCE, -ny * BOUNCE_FORCE, 50],
                        pos_j, p.WORLD_FRAME
                    )

    def _fire_projectile(self, car_idx: int, rewards: Dict[int, float]) -> None:
        """Создание снаряда (выстрел)."""
        car = self.cars[car_idx]

        # Получаем позицию и направление машинки
        pos, orn = p.getBasePositionAndOrientation(car.body_id)
        rot_matrix = p.getMatrixFromQuaternion(orn)
        forward = [rot_matrix[0], rot_matrix[3], rot_matrix[6]]

        # Позиция спавна снаряда (перед машинкой)
        spawn_pos = [
            pos[0] + forward[0] * 1.0,
            pos[1] + forward[1] * 1.0,
            pos[2] + 0.3
        ]

        # Создаём визуальную форму (жёлтый шар)
        visual_shape = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=self.PROJECTILE_RADIUS,
            rgbaColor=[1.0, 0.8, 0.0, 1.0]  # Жёлтый
        )

        # Создаём коллизию
        collision_shape = p.createCollisionShape(
            p.GEOM_SPHERE,
            radius=self.PROJECTILE_RADIUS
        )

        # Создаём тело снаряда
        projectile_id = p.createMultiBody(
            baseMass=0.5,
            baseCollisionShapeIndex=collision_shape,
            baseVisualShapeIndex=visual_shape,
            basePosition=spawn_pos
        )

        # Задаём начальную скорость (направление вперёд от машинки)
        velocity = [
            forward[0] * self.PROJECTILE_SPEED,
            forward[1] * self.PROJECTILE_SPEED,
            forward[2] * self.PROJECTILE_SPEED * 0.3  # Немного вверх
        ]
        p.resetBaseVelocity(projectile_id, velocity, [0, 0, 0])

        # Настраиваем физику снаряда (высокий restitution для отскоков)
        p.changeDynamics(
            projectile_id, -1,
            restitution=0.9,  # Высокий отскок
            linearDamping=0.01,
            angularDamping=0.01
        )

        # Добавляем в список снарядов
        projectile = Projectile(
            body_id=projectile_id,
            owner_idx=car_idx,
            bounces=0,
            lifetime=300
        )
        self.projectiles.append(projectile)

        # Уменьшаем патроны и ставим кулдаун
        car.ammo -= 1
        car.shoot_cooldown = self.SHOOT_COOLDOWN

        # Небольшая награда за выстрел (поощряем использование механики)
        rewards[car_idx] += 0.5

    def _update_projectiles(self, rewards: Dict[int, float]) -> None:
        """Обновление снарядов: проверка попаданий и отскоков."""
        projectiles_to_remove = []

        for proj in self.projectiles:
            proj.lifetime -= 1

            # Удаляем по истечении времени жизни
            if proj.lifetime <= 0:
                projectiles_to_remove.append(proj)
                continue

            # Получаем позицию снаряда
            pos, _ = p.getBasePositionAndOrientation(proj.body_id)

            # Проверяем столкновения с машинками
            for car_idx, car in enumerate(self.cars):
                if not car.alive:
                    continue
                if car_idx == proj.owner_idx:
                    continue  # Не попадаем в себя

                # Проверяем контакт с машинкой
                contacts = p.getContactPoints(proj.body_id, car.body_id)
                if contacts:
                    # Попадание! Уменьшаем энергию в 3 раза
                    old_energy = car.energy
                    car.energy = car.energy / self.PROJECTILE_DAMAGE_FACTOR
                    damage_dealt = old_energy - car.energy

                    # Награда стрелку за попадание
                    rewards[proj.owner_idx] += 10.0 + damage_dealt * 0.1

                    # Штраф получившему урон
                    rewards[car_idx] -= 5.0

                    # Удаляем снаряд
                    projectiles_to_remove.append(proj)
                    break

            # Проверяем столкновения с террейном и препятствиями (отскоки)
            if proj not in projectiles_to_remove:
                # Проверяем контакт с террейном
                terrain_contacts = p.getContactPoints(proj.body_id, self.terrain_id)

                # Проверяем контакт с препятствиями
                obstacle_hit = False
                for obs_id in self.obstacles:
                    obs_contacts = p.getContactPoints(proj.body_id, obs_id)
                    if obs_contacts:
                        obstacle_hit = True
                        break

                if terrain_contacts or obstacle_hit:
                    proj.bounces += 1

                    if proj.bounces > self.MAX_BOUNCES:
                        # Третье касание - удаляем снаряд
                        projectiles_to_remove.append(proj)

        # Удаляем снаряды
        for proj in projectiles_to_remove:
            if proj in self.projectiles:
                p.removeBody(proj.body_id)
                self.projectiles.remove(proj)

    def _process_crystals(self, rewards: Dict[int, float]) -> None:
        """Обработка сбора кристаллов."""
        for crystal in self.crystals:
            # Обработка таймера респавна
            if crystal.collected:
                if crystal.respawn_timer > 0:
                    crystal.respawn_timer -= 1
                else:
                    # Время вышло - респавн в новом месте
                    self._respawn_crystal(crystal)
                continue

            for i, car in enumerate(self.cars):
                if not car.alive:
                    continue

                # Проверяем контакт
                contacts = p.getContactPoints(car.body_id, crystal.body_id)
                if contacts:
                    crystal.collected = True
                    crystal.respawn_timer = 120  # ~2 секунды при 60 FPS

                    # Скрываем кристалл (перемещаем под землю)
                    p.resetBasePositionAndOrientation(
                        crystal.body_id,
                        [0, 0, -100],  # Под землёй
                        p.getQuaternionFromEuler([0, 0, 0])
                    )

                    if crystal.crystal_type == 'red':
                        # Красный кристалл - урон
                        car.energy += crystal.energy_value  # Отрицательное значение
                        rewards[i] -= 10.0
                    else:
                        # Зелёный/синий - энергия и очки
                        car.energy = min(self.MAX_ENERGY, car.energy + crystal.energy_value)
                        car.score += abs(crystal.energy_value)
                        rewards[i] += crystal.energy_value * 0.5
                    break

        # === REWARD SHAPING ===
        # Награда за приближение к ближайшему хорошему кристаллу
        for i, car in enumerate(self.cars):
            if not car.alive:
                continue

            # Находим ближайший хороший кристалл (не красный)
            min_dist = float('inf')
            for crystal in self.crystals:
                if crystal.collected or crystal.crystal_type == 'red':
                    continue
                dist = np.sqrt(
                    (car.position[0] - crystal.position[0])**2 +
                    (car.position[1] - crystal.position[1])**2
                )
                if dist < min_dist:
                    min_dist = dist

            # Награда за близость к кристаллу (чем ближе, тем больше)
            if min_dist < float('inf'):
                # Инвертированное расстояние как награда (макс 0.1 когда рядом)
                proximity_reward = max(0, (10.0 - min_dist) / 100.0)
                rewards[i] += proximity_reward

            # Штраф за застревание (низкая скорость)
            speed = np.sqrt(car.velocity[0]**2 + car.velocity[1]**2) if hasattr(car, 'velocity') else 0
            if speed < 0.5:  # Почти стоит на месте
                rewards[i] -= 0.02  # Небольшой штраф за застревание

            # Награда за движение
            rewards[i] += min(speed * 0.01, 0.05)  # До 0.05 за движение

    def render(self) -> None:
        """Отрисовка (для GUI режима)."""
        if self.render_mode:
            # PyBullet GUI автоматически рендерит
            pass

    def close(self) -> None:
        """Закрытие среды."""
        if self.physics_client >= 0:
            p.disconnect(self.physics_client)
            self.physics_client = -1


# Тестовый запуск
if __name__ == "__main__":
    print("Создание арены...")
    env = CarArenaEnv(num_cars=2, render=True, seed=42)

    print("Сброс среды...")
    obs = env.reset()

    print(f"Наблюдения для машинки 0:")
    print(f"  Grayscale shape: {obs[0]['grayscale'].shape}")
    print(f"  Depth shape: {obs[0]['depth'].shape}")
    print(f"  State: {obs[0]['state']}")

    print("\nЗапуск симуляции (100 шагов)...")
    for step in range(100):
        # Случайные действия
        actions = {
            0: np.array([0.5, np.sin(step * 0.1) * 0.3]),
            1: np.array([0.3, np.cos(step * 0.1) * 0.5]),
        }

        obs, rewards, dones, info = env.step(actions)

        if step % 20 == 0:
            print(f"Step {step}: rewards={rewards}, energies={[c.energy for c in env.cars]}")

        if all(dones.values()):
            print(f"Игра окончена на шаге {step}")
            if 'winner' in info:
                print(f"Победитель: машинка {info['winner']}")
            break

    input("Нажмите Enter для выхода...")
    env.close()
