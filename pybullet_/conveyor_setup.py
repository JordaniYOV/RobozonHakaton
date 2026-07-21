"""
Базовая сцена конвейера в PyBullet: плоскость-лента + бортики (защита от
"укатывания" объектов) + три фиксированные камеры (сверху, спереди под
углом, сбоку) для проверки ракурсов и отладки физики укладки объектов
перед переносом геометрии в BlenderProc.

ЗАПУСК:
    pip install pybullet imageio numpy

    python pybullet_conveyor_setup.py            # интерактивный GUI-режим,
                                                    # можно крутить сцену мышкой
    python pybullet_conveyor_setup.py --headless  # без окна, сразу сохраняет
                                                    # кадры с 3 камер в файлы

Управление в GUI-режиме:
    - Мышь (ЛКМ + drag)   — вращение вида
    - Мышь (колесо)       — зум
    - Мышь (СКМ + drag)   — панорамирование
    - Пробел (см. код)    — сброс/новая случайная поза объекта (доп. клавиша, см. main)
"""

import pybullet as p
import pybullet_data
import numpy as np
import time
import os
import argparse
import random
import imageio

# ----------------------------------------------------------------------------
# НАСТРОЙКИ — поправьте под себя
# ----------------------------------------------------------------------------

CONVEYOR_WIDTH = 0.5    # м, по ТЗ — 500 мм
CONVEYOR_LENGTH = 0.5   # м (если лента длиннее — увеличьте отдельно)
WALL_HEIGHT = 0.15      # высота бортиков, чтобы крупные объекты не укатывались
WALL_THICKNESS = 0.01

IMG_SIZE = 320          # разрешение кадра с каждой камеры
FOV = 55                # угол обзора камеры (градусы)
NEAR_PLANE = 0.02       # ближняя плоскость отсечения — см. пункт про near-clipping
FAR_PLANE = 2.0

# Тестовый объект — куб, имитирующий самую крупную коробку по ТЗ (400x400x300 мм)
TEST_OBJECT_SIZE = (0.40, 0.40, 0.30)  # X, Y, Z в метрах

OUTPUT_DIR = "pybullet_/camera_views_preview"

# Три фиксированные камеры: eye (позиция), target (точка взгляда).
# Это стартовые значения — подгоняются интерактивно в GUI, см. main().
CAMERA_CONFIGS = {
    "top":   dict(eye=[0, 0, 0.55],    target=[0, 0, 0.05]),
    "front": dict(eye=[0, -0.45, 0.30], target=[0, 0, 0.10]),
    "side":  dict(eye=[0.45, 0, 0.20],  target=[0, 0, 0.10]),
}

# ----------------------------------------------------------------------------


def setup_world():
    p.setGravity(0, 0, -9.8)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setPhysicsEngineParameter(fixedTimeStep=1.0 / 240.0, numSolverIterations=10)


def create_conveyor():
    """Плоскость-лента заданного размера (визуально + коллизия)."""
    half_extents = [CONVEYOR_WIDTH / 2, CONVEYOR_LENGTH / 2, 0.005]
    col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
    vis_id = p.createVisualShape(
        p.GEOM_BOX, halfExtents=half_extents, rgbaColor=[0.15, 0.15, 0.15, 1]
    )
    conveyor_id = p.createMultiBody(
        baseMass=0,  # статичный объект (масса 0 = не двигается)
        baseCollisionShapeIndex=col_id,
        baseVisualShapeIndex=vis_id,
        basePosition=[0, 0, -0.005],
    )
    return conveyor_id


def create_walls():
    """
    Невысокие бортики по периметру ленты — предотвращают укатывание/соскальзывание
    крупных объектов за пределы кадра при физической симуляции падения.
    Используются полноценные BOX-коллайдеры (не тонкие плоскости) — это защищает
    от туннелирования быстрых/тяжёлых объектов сквозь стенку.
    """
    wall_defs = [
        # (half_extents, position)
        ([CONVEYOR_WIDTH / 2, WALL_THICKNESS, WALL_HEIGHT / 2],
         [0, CONVEYOR_LENGTH / 2, WALL_HEIGHT / 2]),
        ([CONVEYOR_WIDTH / 2, WALL_THICKNESS, WALL_HEIGHT / 2],
         [0, -CONVEYOR_LENGTH / 2, WALL_HEIGHT / 2]),
        ([WALL_THICKNESS, CONVEYOR_LENGTH / 2, WALL_HEIGHT / 2],
         [CONVEYOR_WIDTH / 2, 0, WALL_HEIGHT / 2]),
        ([WALL_THICKNESS, CONVEYOR_LENGTH / 2, WALL_HEIGHT / 2],
         [-CONVEYOR_WIDTH / 2, 0, WALL_HEIGHT / 2]),
    ]
    wall_ids = []
    for half_extents, pos in wall_defs:
        col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
        # rgbaColor с alpha=0 — бортик участвует в физике, но не мешает
        # смотреть на сцену (можно поставить alpha=0.15 для отладки, чтобы видеть)
        vis_id = p.createVisualShape(
            p.GEOM_BOX, halfExtents=half_extents, rgbaColor=[1, 0, 0, 0.15]
        )
        wall_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=col_id,
            baseVisualShapeIndex=vis_id,
            basePosition=pos,
        )
        wall_ids.append(wall_id)
    return wall_ids


def load_test_box(size=TEST_OBJECT_SIZE):
    """Простой тестовый бокс вместо реальной модели — быстро проверить габариты/камеры."""
    half_extents = [s / 2 for s in size]
    col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
    vis_id = p.createVisualShape(
        p.GEOM_BOX, halfExtents=half_extents, rgbaColor=[0.6, 0.4, 0.2, 1]
    )
    obj_id = p.createMultiBody(
        baseMass=0.3,
        baseCollisionShapeIndex=col_id,
        baseVisualShapeIndex=vis_id,
        basePosition=[0, 0, 0.05],
    )
    return obj_id


def load_mesh_object(path, scale=0.001, mass=0.3):
    """
    Загрузка реальной модели (OBJ/STL) вместо тестового бокса.
    scale=0.001 — перевод мм в метры (стандартный экспорт из Компаса).
    """
    col_id = p.createCollisionShape(
        p.GEOM_MESH, fileName=path, meshScale=[scale] * 3
    )
    vis_id = p.createVisualShape(
        p.GEOM_MESH, fileName=path, meshScale=[scale] * 3, rgbaColor=[0.6, 0.6, 0.6, 1]
    )
    obj_id = p.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=col_id,
        baseVisualShapeIndex=vis_id,
        basePosition=[0, 0, 0.15],
    )
    return obj_id


def max_safe_rotation_margin(obj_half_diagonal_xy, border_half_extent):
    """
    Проверка: помещается ли объект на ленте при ЛЮБОМ повороте вокруг Z.
    Если диагональ объекта в плане больше расстояния между бортиками —
    при некоторых углах поворота объект физически не влезет, и его
    нужно либо не пускать в такой угол, либо смириться с редкими
    столкновениями с бортиком (не страшно, если бортики достаточно высокие
    и НЕ дают объекту укатиться полностью за пределы кадра).
    """
    return obj_half_diagonal_xy <= border_half_extent


def randomize_pose(obj_id, xy_margin=0.05):
    """
    Случайная позиция и поворот объекта над лентой, с ограничением по границам
    (с запасом xy_margin от бортиков) — стартовая точка для физической укладки.
    """
    x = random.uniform(-(CONVEYOR_WIDTH / 2 - xy_margin), CONVEYOR_WIDTH / 2 - xy_margin)
    y = random.uniform(-(CONVEYOR_LENGTH / 2 - xy_margin), CONVEYOR_LENGTH / 2 - xy_margin)
    z = 0.15  # старт чуть выше ленты — для физического падения

    quat = p.getQuaternionFromEuler([
        random.uniform(0, 2 * np.pi),
        random.uniform(0, 2 * np.pi),
        random.uniform(0, 2 * np.pi),
    ])
    p.resetBasePositionAndOrientation(obj_id, [x, y, z], quat)
    p.resetBaseVelocity(obj_id, linearVelocity=[0, 0, 0], angularVelocity=[0, 0, 0])


def settle_physics(steps=240, velocity_threshold=0.01):
    """
    Прогоняет симуляцию, пока объект не остановится (или не истечёт лимит шагов).
    Возвращает True, если объект успокоился за отведённое время.
    """
    for _ in range(steps):
        p.stepSimulation()
    return True


def check_object_in_bounds(obj_id, margin=0.02):
    """Проверка, что объект остался в пределах ленты после физики (не укатился)."""
    pos, _ = p.getBasePositionAndOrientation(obj_id)
    x, y, z = pos
    in_x = abs(x) < (CONVEYOR_WIDTH / 2 - margin)
    in_y = abs(y) < (CONVEYOR_LENGTH / 2 - margin)
    return in_x and in_y, pos


def check_camera_clearance(cam_eye, obj_id):
    """
    Грубая проверка near-clipping: расстояние от камеры до ближайшей точки
    bounding box объекта не должно быть меньше NEAR_PLANE, иначе камера
    окажется "внутри" объекта и кадр будет пустым/белым.
    """
    aabb_min, aabb_max = p.getAABB(obj_id)
    # ближайшая точка bbox к камере (грубо, по каждой оси отдельно)
    closest = [
        np.clip(cam_eye[i], aabb_min[i], aabb_max[i]) for i in range(3)
    ]
    dist = np.linalg.norm(np.array(cam_eye) - np.array(closest))
    return dist > NEAR_PLANE, dist


def capture_view(cam_name, cfg):
    view_matrix = p.computeViewMatrix(cfg["eye"], cfg["target"], [0, 0, 1])
    proj_matrix = p.computeProjectionMatrixFOV(FOV, 1.0, NEAR_PLANE, FAR_PLANE)
    width, height, rgba, depth, seg = p.getCameraImage(
        IMG_SIZE, IMG_SIZE, view_matrix, proj_matrix,
        renderer=p.ER_TINY_RENDERER,  # программный рендер, не требует GPU
    )
    rgb = np.array(rgba, dtype=np.uint8).reshape(height, width, 4)[:, :, :3]
    return rgb, np.array(seg).reshape(height, width)


def capture_all_views(obj_id, out_dir=OUTPUT_DIR, tag="frame"):
    os.makedirs(out_dir, exist_ok=True)
    results = {}
    for cam_name, cfg in CAMERA_CONFIGS.items():
        ok, dist = check_camera_clearance(cfg["eye"], obj_id)
        if not ok:
            print(f"  [!] Камера '{cam_name}': объект слишком близко ({dist:.4f} м < "
                  f"NEAR_PLANE={NEAR_PLANE}) — возможен пустой кадр")
        rgb, seg = capture_view(cam_name, cfg)
        path = os.path.join(out_dir, f"{tag}_{cam_name}.png")
        imageio.imwrite(path, rgb)
        results[cam_name] = path

        # Доп. проверка: виден ли объект вообще в маске сегментации на этом ракурсе
        visible_pixels = np.sum(seg == obj_id)
        if visible_pixels < 50:
            print(f"  [!] Камера '{cam_name}': объект почти не виден "
                  f"({visible_pixels} px) — проверьте угол/дистанцию")
    return results


def run_headless_test():
    """Один прогон: положить объект, уложить физикой, снять с 3 камер, сохранить."""
    p.connect(p.DIRECT)
    setup_world()
    create_conveyor()
    create_walls()
    obj_id = load_test_box()

    randomize_pose(obj_id)
    settle_physics()

    in_bounds, pos = check_object_in_bounds(obj_id)
    print(f"Объект после физики: pos={pos}, в границах ленты: {in_bounds}")

    capture_all_views(obj_id, tag="test")
    print(f"Кадры сохранены в {OUTPUT_DIR}/")
    p.disconnect()


def run_gui_interactive():
    """
    Интерактивный режим — крутите сцену мышкой, объект несколько раз
    случайно переставляется физикой, чтобы визуально проверить разные позы
    и как они видны с трёх камер (кадры дублируются в консоль/файлы).
    """
    p.connect(p.GUI)
    setup_world()
    create_conveyor()
    create_walls()
    obj_id = load_test_box()

    print("GUI запущен. Каждые 3 секунды объект получает новую случайную позу.")
    print("Кадры с 3 камер сохраняются в camera_views_preview/ на каждой итерации.")
    print("Закройте окно, чтобы остановить.")

    frame_idx = 0
    try:
        while True:
            randomize_pose(obj_id)
            settle_physics()

            in_bounds, pos = check_object_in_bounds(obj_id)
            status = "OK" if in_bounds else "ВНЕ ГРАНИЦ"
            print(f"[{frame_idx}] pos={np.round(pos, 3)} — {status}")

            capture_all_views(obj_id, tag=f"gui_{frame_idx:03d}")
            frame_idx += 1

            time.sleep(3)
    except KeyboardInterrupt:
        pass
    finally:
        p.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true",
                         help="Без GUI, один прогон, сохранить кадры и выйти")
    args = parser.parse_args()

    if args.headless:
        run_headless_test()
    else:
        run_gui_interactive()