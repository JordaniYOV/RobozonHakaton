"""
Базовая сцена: рабочая зона 6 x 10 м + основной конвейер 5 x 0.5 м по центру.

Система координат:
    X — поперёк рабочей зоны (короткая сторона, 6 м)
    Y — вдоль рабочей зоны (длинная сторона, 10 м), объекты едут вдоль Y
    Z — вверх

Конвейер расположен по центру зоны, вытянут вдоль Y (наиболее естественно для
ленты длиной 5 м при зоне 10 м — оставляет по 2.5 м свободного пространства
с каждого торца под входной/выходной участки, доупаковку и т.д.)

ЗАПУСК:
    python pybullet_workzone_setup.py            # интерактивный GUI
    python pybullet_workzone_setup.py --headless # headless, один снимок сцены
"""
import os

import pybullet as p
import pybullet_data
import numpy as np
import argparse
import time

# ----------------------------------------------------------------------------
# ГЕОМЕТРИЯ — все размеры в метрах
# ----------------------------------------------------------------------------

WORKZONE_WIDTH = 6.0     # м, по X
WORKZONE_LENGTH = 10.0   # м, по Y

CONVEYOR_LENGTH = 5.0    # м, вдоль Y
CONVEYOR_WIDTH = 0.5     # м, вдоль X
CONVEYOR_HEIGHT = 0.6    # м, высота ленты над полом (типичный уровень для конвейера)
BELT_THICKNESS = 0.02

WALL_HEIGHT = 0.08       # высота бортиков по краям ленты
WALL_THICKNESS = 0.01

# Конвейер стоит по центру зоны — координаты его центра:
CONVEYOR_CENTER = [0.0, 0.0, CONVEYOR_HEIGHT]

# ----------------------------------------------------------------------------


def setup_world():
    p.setGravity(0, 0, -9.8)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setPhysicsEngineParameter(fixedTimeStep=1.0 / 240.0, numSolverIterations=150, numSubSteps=4)


def create_floor():
    """Пол всей рабочей зоны 6x10 м — для ориентира и как опора для стоек."""
    half_extents = [WORKZONE_WIDTH / 2, WORKZONE_LENGTH / 2, 0.01]
    col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
    vis_id = p.createVisualShape(
        p.GEOM_BOX, halfExtents=half_extents, rgbaColor=[0.85, 0.85, 0.85, 1]
    )
    floor_id = p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=col_id,
        baseVisualShapeIndex=vis_id,
        basePosition=[0, 0, -0.01],
    )
    return floor_id


def draw_workzone_boundary():
    """
    Визуальная разметка границ рабочей зоны 6x10 м тонкими линиями на полу —
    удобно для ориентирования в сцене, не участвует в физике.
    """
    hw, hl = WORKZONE_WIDTH / 2, WORKZONE_LENGTH / 2
    corners = [
        [-hw, -hl, 0.001], [hw, -hl, 0.001],
        [hw, hl, 0.001], [-hw, hl, 0.001],
        [-hw, -hl, 0.001],
    ]
    for i in range(len(corners) - 1):
        p.addUserDebugLine(corners[i], corners[i + 1], lineColorRGB=[1, 0, 0], lineWidth=2)

    # Разметка центральных осей для ориентира
    p.addUserDebugLine([0, -hl, 0.001], [0, hl, 0.001], lineColorRGB=[0, 0, 1], lineWidth=1)
    p.addUserDebugLine([-hw, 0, 0.001], [hw, 0, 0.001], lineColorRGB=[0, 0, 1], lineWidth=1)


def create_conveyor(center=CONVEYOR_CENTER, length=CONVEYOR_LENGTH, width=CONVEYOR_WIDTH,
                     name_prefix="main"):
    """
    Создаёт секцию конвейера: несущие стойки (визуальная опора) + сама лента
    (плоскость с коллизией) + бортики по бокам вдоль всей длины.
    Возвращает словарь id всех созданных тел — пригодится для дальнейшей
    привязки камер/толкателей к конкретным координатам вдоль ленты.
    """
    cx, cy, cz = center
    half_extents_belt = [width / 2, length / 2, BELT_THICKNESS / 2]

    # --- сама лента ---
    col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents_belt)
    vis_id = p.createVisualShape(
        p.GEOM_BOX, halfExtents=half_extents_belt, rgbaColor=[0.12, 0.12, 0.12, 1]
    )
    belt_id = p.createMultiBody(
        baseMass=0,
        baseCollisionShapeIndex=col_id,
        baseVisualShapeIndex=vis_id,
        basePosition=[cx, cy, cz],
    )

    p.changeDynamics(belt_id, -1, contactStiffness=10000, contactDamping=50) # увели жесткости контакта

    # --- бортики по обеим длинным сторонам (вдоль Y) ---
    wall_half = [WALL_THICKNESS, length / 2, WALL_HEIGHT / 2]
    wall_z = cz + BELT_THICKNESS / 2 + WALL_HEIGHT / 2
    wall_ids = []
    for side in (-1, 1):
        wx = cx + side * (width / 2 + WALL_THICKNESS)
        col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=wall_half)
        vis_id = p.createVisualShape(
            p.GEOM_BOX, halfExtents=wall_half, rgbaColor=[0.7, 0.1, 0.1, 0.3]
        )
        wall_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=col_id,
            baseVisualShapeIndex=vis_id,
            basePosition=[wx, cy, wall_z],
        )
        wall_ids.append(wall_id)

    # --- несущие стойки-опоры (чисто визуальные, несколько штук вдоль длины) ---
    leg_ids = []
    n_legs = max(2, int(length // 1.0) + 1)  # опора примерно каждый метр
    leg_positions_y = np.linspace(cy - length / 2 + 0.2, cy + length / 2 - 0.2, n_legs)
    leg_half = [0.03, 0.03, cz / 2]
    for ly in leg_positions_y:
        for side in (-1, 1):
            lx = cx + side * (width / 2 - 0.03)
            col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=leg_half)
            vis_id = p.createVisualShape(
                p.GEOM_BOX, halfExtents=leg_half, rgbaColor=[0.3, 0.3, 0.3, 1]
            )
            leg_id = p.createMultiBody(
                baseMass=0,
                baseCollisionShapeIndex=col_id,
                baseVisualShapeIndex=vis_id,
                basePosition=[lx, ly, cz / 2],
            )
            leg_ids.append(leg_id)

    conveyor_bounds = {
        "y_start": cy - length / 2,   # "вход" ленты
        "y_end": cy + length / 2,     # "выход" ленты
        "x_center": cx,
        "z_top": cz + BELT_THICKNESS / 2,  # поверхность, на которую кладутся объекты
        "width": width,
        "length": length,
    }

    return {
        "belt_id": belt_id,
        "wall_ids": wall_ids,
        "leg_ids": leg_ids,
        "bounds": conveyor_bounds,
        "name": name_prefix,
    }


def place_test_box(bounds, size=(0.2, 0.2, 0.15), y_offset=0.0, x_offset=0.0, mass=2.0):
    """
    Кладёт тестовый бокс на поверхность ленты. y_offset — смещение вдоль ленты
    от её начала (y_start), x_offset — поперечное смещение от центра.
    По умолчанию объект ставится с небольшим запасом над лентой, чтобы мягко
    "довалиться" физикой, а не пересекаться с поверхностью в момент создания.
    """
    half_extents = [s / 2 for s in size]
    x = bounds["x_center"] + x_offset
    y = bounds["y_start"] + y_offset
    z = bounds["z_top"] + half_extents[2] + 0.01  # чуть выше поверхности ленты

    col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
    vis_id = p.createVisualShape(
        p.GEOM_BOX, halfExtents=half_extents,
        rgbaColor=[np.random.uniform(0.3, 0.9), np.random.uniform(0.3, 0.9),
                   np.random.uniform(0.3, 0.9), 1]
    )
    obj_id = p.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=col_id,
        baseVisualShapeIndex=vis_id,
        basePosition=[x, y, z],
    )
    return obj_id


def place_mesh_object(bounds, path, scale=0.001, y_offset=0.0, x_offset=0.0, mass=2.0,
                       z_lift=0.05):
    """
    Кладёт реальную модель (STL/OBJ из Компаса) на ленту. scale=0.001 — перевод
    мм в метры (стандартный экспорт из Компаса). z_lift — запас высоты над
    лентой перед физическим "довалом" (нужен с запасом для объектов сложной
    формы, у которых origin может быть не в центре — см. обсуждение раньше
    про происхождение проблемы "проваливания").
    """
    x = bounds["x_center"] + x_offset
    y = bounds["y_start"] + y_offset
    z_guess = bounds["z_top"] + 0.3

    col_id = p.createCollisionShape(p.GEOM_MESH, fileName=path, meshScale=[scale] * 3)
    vis_id = p.createVisualShape(p.GEOM_MESH, fileName=path, meshScale=[scale] * 3,
                                   rgbaColor=[0.6, 0.6, 0.6, 1])
    
    temp_id = p.createMultiBody(baseMass=mass, baseCollisionShapeIndex=col_id,
                                baseVisualShapeIndex=vis_id, basePosition=[x, y, z_guess])
    aabb_min, aabb_max = p.getAABB(temp_id)
    p.removeBody(temp_id)

    center_offset = [
        (aabb_min[i] + aabb_max[i]) / 2 - (x, y, z_guess)[i] for i in range(3)
    ]
    bottom_offset = z_guess - aabb_min[2]

    z = bounds["z_top"] + bottom_offset + 0.05

    obj_id = p.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=col_id,
        baseVisualShapeIndex=vis_id,
        basePosition=[x, y, z],
        baseInertialFramePosition=center_offset,
    )
    p.changeDynamics(obj_id, -1, contactStiffness=10000, contactDamping=50,
                  ccdSweptSphereRadius=0.01) # увеличиени жесткости
    return obj_id


def place_test_batch(bounds, n=5, spacing=0.7):
    """
    Размещает n тестовых товаров вдоль ленты с равным интервалом spacing
    (по условию задачи — 0.7 м между товарами), начиная от входа ленты.
    Габариты и масса каждого — немного разные, для наглядности на демо.
    """
    obj_ids = []
    sizes = [
        (0.15, 0.15, 0.10), (0.30, 0.20, 0.15), (0.08, 0.08, 0.08),
        (0.40, 0.40, 0.30), (0.20, 0.20, 0.20),
    ]
    for i in range(n):
        size = sizes[i % len(sizes)]
        mass = np.clip(np.prod(size) * 400, 0.1, 20.0)  # грубая оценка массы по объёму
        obj_id = place_test_box(bounds, size=size, y_offset=0.3 + i * spacing, mass=mass)
        obj_ids.append(obj_id)
    return obj_ids


def build_scene():
    setup_world()
    create_floor()
    draw_workzone_boundary()
    main_conveyor = create_conveyor(
        center=CONVEYOR_CENTER,
        length=CONVEYOR_LENGTH,
        width=CONVEYOR_WIDTH,
        name_prefix="main",
    )
    print("Основной конвейер создан.")
    print(f"  Вход (y_start):  {main_conveyor['bounds']['y_start']:.2f} м")
    print(f"  Выход (y_end):   {main_conveyor['bounds']['y_end']:.2f} м")
    print(f"  Верх ленты (z):  {main_conveyor['bounds']['z_top']:.3f} м")
    print(f"  Центр по X:      {main_conveyor['bounds']['x_center']:.2f} м")

    # Размещаем несколько тестовых товаров вдоль ленты с интервалом 0.7 м
    # (по условию задачи — расстояние между товарами)
    # obj_ids = place_test_batch(main_conveyor["bounds"], n=5, spacing=0.7)
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(BASE_DIR, "blender_", "models", "cleanser.stl")
    print(path)
    obj_ids = [place_mesh_object(
            main_conveyor["bounds"],
            path,  # переименованный файл
            y_offset=0.5,
            z_lift=0.5
        )]
    print(f"Размещено {len(obj_ids)} тестовых товаров с интервалом 0.7 м.")

    main_conveyor["object_ids"] = obj_ids
    return main_conveyor


def run_gui():
    p.connect(p.GUI)
    p.resetDebugVisualizerCamera(
        cameraDistance=8, cameraYaw=45, cameraPitch=-35, cameraTargetPosition=[0, 0, 0.6]
    )
    main_conveyor = build_scene()
    print("GUI запущен. Красный контур — границы рабочей зоны 6x10 м.")
    print("Синие линии — центральные оси для ориентира.")
    print("Товары появятся над лентой и физически довалятся на её поверхность.")
    try:
        while True:
            p.stepSimulation()
            time.sleep(1.0 / 240.0)
    except KeyboardInterrupt:
        pass
    finally:
        p.disconnect()


def run_headless():
    p.connect(p.DIRECT)
    main_conveyor = build_scene()
    print("Headless-прогон завершён (сцена создана, снимок не делается в этом скрипте).")
    p.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()

    if args.headless:
        run_headless()
    else:
        run_gui()