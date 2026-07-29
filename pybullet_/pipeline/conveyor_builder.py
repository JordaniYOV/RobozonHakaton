"""
Универсальный модуль построения конвейеров.

Ключевая идея: ОДНА функция create_conveyor() строит секцию ленты любой
длины/ширины/положения/наклона — и горизонтальный основной конвейер, и
наклонные ответвления, это просто разные параметры одного и того же вызова.

Локальная система координат ленты (до поворота):
    локальная X — поперёк ленты (ширина)
    локальная Y — вдоль ленты, направление движения товара (длина)
    локальная Z — вверх от поверхности ленты

Ориентация ленты в мире задаётся двумя углами:
    yaw_deg  — поворот в горизонтальной плоскости (0° = лента вытянута
               вдоль мировой +Y, 90°/-90° = поперёк, вдоль ±X)
    tilt_deg — наклон вниз от горизонтали (0° = горизонтальная лента,
               положительные значения — уклон вниз по направлению движения)

Проверено численно (см. историю разработки): при yaw=-90°, tilt=30° лента
уходит вправо-вниз (+X,-Z), при yaw=+90°, tilt=30° — влево-вниз (-X,-Z).
Основной конвейер — частный случай yaw=0, tilt=0.
"""

import pybullet as p
import numpy as np


def _quat_axis_angle(axis, angle_rad):
    axis = np.array(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    s = np.sin(angle_rad / 2)
    return [axis[0] * s, axis[1] * s, axis[2] * s, np.cos(angle_rad / 2)]


def _quat_mul(q1, q2):
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return [
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ]


def _rotate_vec(q, v):
    x, y, z, w = q
    qv = np.array([x, y, z])
    v = np.array(v, dtype=float)
    return v + 2 * w * np.cross(qv, v) + 2 * np.cross(qv, np.cross(qv, v))


def conveyor_orientation(yaw_deg=0.0, tilt_deg=0.0):
    """
    Строит кватернион ориентации ленты по yaw (поворот в плане) и tilt
    (наклон вниз от горизонтали). См. конвенцию в докстринге модуля.
    """
    yaw = np.radians(yaw_deg)
    tilt = np.radians(tilt_deg)
    q_yaw = _quat_axis_angle([0, 0, 1], yaw)
    q_tilt = _quat_axis_angle([1, 0, 0], -tilt)  # наклон вокруг локальной X, до yaw
    return _quat_mul(q_yaw, q_tilt)


def _box(half_extents, position, orientation, color, mass=0):
    col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
    vis_id = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents, rgbaColor=color)
    return p.createMultiBody(
        baseMass=mass, baseCollisionShapeIndex=col_id, baseVisualShapeIndex=vis_id,
        basePosition=position, baseOrientation=orientation,
    )


def create_conveyor(cfg, name="conveyor"):
    """
    Универсальное построение секции конвейера — любая длина/ширина/позиция/
    наклон. Один и тот же вызов используется и для основного горизонтального
    конвейера, и для наклонных веток-ответвлений.

    cfg — словарь с полями:
        center        [x, y, z]  — мировая точка привязки (см. anchor)
        anchor        "center" (по умолчанию) или "start" — что задаёт center:
                       геометрический центр ленты, или её начальная точка
                       (откуда лента "растёт" в направлении yaw/tilt на length)
        length, width            — размеры ленты, м
        belt_thickness            — толщина полотна ленты, м
        wall_height, wall_thickness — бортики по бокам (0 — без бортиков)
        yaw_deg        (default 0)   — направление в плане
        tilt_deg       (default 0)   — наклон вниз от горизонтали
        with_legs      (default True для tilt=0, иначе False) — несущие опоры
                        (строятся вертикально в мировых координатах, имеют
                        смысл только для горизонтальных секций)
        belt_color, wall_color — цвета (опционально, есть разумные дефолты)

    Возвращает id тел + bounds — универсальные границы:
        start           мировая точка начала ленты (Y_local = -length/2)
        end             мировая точка конца ленты (Y_local = +length/2)
        center          мировой центр
        orientation     кватернион
        z_top           смещение по локальной Z до поверхности ленты
                        относительно center (= belt_thickness/2, для
                        совместимости со старым плоским API см. z_top_world)
        z_top_world     мировая Z поверхности ленты В ТОЧКЕ center (для
                        горизонтальных конвейеров, где это имеет смысл;
                        для наклонных используйте local_to_world)
        width, length
        local_to_world  функция(local_xyz) -> world_xyz, для размещения
                        объектов/камер на поверхности ленты независимо от
                        наклона (см. пример использования ниже)
    """
    length = cfg["length"]
    width = cfg["width"]
    belt_thickness = cfg.get("belt_thickness", 0.02)
    wall_height = cfg.get("wall_height", 0.0)
    wall_thickness = cfg.get("wall_thickness", 0.0)
    yaw_deg = cfg.get("yaw_deg", 0.0)
    tilt_deg = cfg.get("tilt_deg", 0.0)
    with_legs = cfg.get("with_legs", tilt_deg == 0.0)
    belt_color = cfg.get("belt_color", [0.10, 0.10, 0.11, 1.0])
    wall_color = cfg.get("wall_color", [0.55, 0.55, 0.58, 0.55])

    quat = conveyor_orientation(yaw_deg, tilt_deg)

    def local_to_world(local_xyz, base_point):
        return [base_point[i] + _rotate_vec(quat, local_xyz)[i] for i in range(3)]

    anchor = cfg.get("anchor", "center")
    anchor_point = cfg["center"]

    if anchor == "start":
        # center ленты = anchor_point + length/2 вдоль локальной Y
        center = local_to_world([0, length / 2, 0], anchor_point)
    else:
        center = list(anchor_point)

    # --- сама лента ---
    half_extents_belt = [width / 2, length / 2, belt_thickness / 2]
    belt_id = _box(half_extents_belt, center, quat, belt_color)

    # --- бортики по бокам (опционально) ---
    wall_ids = []
    if wall_height > 0 and wall_thickness > 0:
        wall_half = [wall_thickness / 2, length / 2, wall_height / 2]
        for side in (-1, 1):
            local_offset = [
                side * (width / 2 + wall_thickness / 2), 0,
                belt_thickness / 2 + wall_height / 2,
            ]
            wall_center = local_to_world(local_offset, center)
            wall_id = _box(wall_half, wall_center, quat, wall_color)
            wall_ids.append(wall_id)

    # --- несущие опоры (только для горизонтальных секций по умолчанию) ---
    leg_ids = []
    if with_legs:
        z_floor_to_belt = center[2]  # высота от пола (z=0) до центра ленты
        n_legs = max(2, int(length // 1.0) + 1)
        start_pt = local_to_world([0, -length / 2 + 0.2, 0], center)
        end_pt = local_to_world([0, length / 2 - 0.2, 0], center)
        leg_ys = np.linspace(start_pt[1], end_pt[1], n_legs)
        leg_half = [0.03, 0.03, z_floor_to_belt / 2]
        for ly in leg_ys:
            for side in (-1, 1):
                lx = center[0] + side * (width / 2 - 0.03)
                leg_id = _box(leg_half, [lx, ly, z_floor_to_belt / 2], [0, 0, 0, 1],
                               [0.3, 0.3, 0.3, 1])
                leg_ids.append(leg_id)

    start_point = local_to_world([0, -length / 2, 0], center)
    end_point = local_to_world([0, length / 2, 0], center)
    z_top_world = local_to_world([0, 0, belt_thickness / 2], center)

    bounds = {
        "start": start_point,
        "end": end_point,
        "center": center,
        "orientation": quat,
        "surface_offset_local": belt_thickness / 2,  # локальная Z поверхности ленты
                                                        # относительно center — ВСЕГДА
                                                        # однозначно, не путать с z_top ниже
        "z_top": belt_thickness / 2,
        "z_top_world": z_top_world,
        "width": width,
        "length": length,
        "local_to_world": lambda local_xyz, base=center: local_to_world(local_xyz, base),

        # --- поля для обратной совместимости со старым "плоским" API,
        # имеют физический смысл ТОЛЬКО при yaw=0, tilt=0 (горизонтальная
        # лента вдоль мировой Y) — старый код (размещение объектов на
        # основном конвейере, камеры) может продолжать их использовать
        # без изменений ---
        "y_start": start_point[1],
        "y_end": end_point[1],
        "x_center": center[0],
    }
    if tilt_deg == 0.0 and yaw_deg == 0.0:
        bounds["z_top"] = center[2] + belt_thickness / 2

    return {
        "name": name,
        "belt_id": belt_id,
        "wall_ids": wall_ids,
        "leg_ids": leg_ids,
        "bounds": bounds,
    }


def create_branch_from_edge(main_bounds, y_offset, side, length, width,
                             tilt_deg=30.0, **extra_cfg):
    """
    Удобная обёртка над create_conveyor специально для веток-ответвлений,
    "растущих" от края основного конвейера. Считает точку старта на кромке
    основной ленты (на нужном y_offset вдоль неё) и yaw по стороне (-1/+1),
    дальше просто вызывает create_conveyor с anchor="start".

    Работает только когда main_bounds получен от ГОРИЗОНТАЛЬНОГО конвейера
    (yaw=0, tilt=0) — что и есть основной конвейер в проекте.
    """
    x_edge = main_bounds["x_center"] + side * (main_bounds["width"] / 2)
    y_abs = main_bounds["y_start"] + y_offset
    z_belt = main_bounds["z_top"]

    yaw_deg = -90.0 if side > 0 else 90.0

    cfg = {
        "center": [x_edge, y_abs, z_belt],
        "anchor": "start",
        "length": length,
        "width": width,
        "yaw_deg": yaw_deg,
        "tilt_deg": tilt_deg,
        "with_legs": False,
        **extra_cfg,
    }
    return create_conveyor(cfg, name=extra_cfg.get("name", f"branch_{side}"))