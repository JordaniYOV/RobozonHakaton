"""
Отдельный демо-файл: только геометрия стенки и рамки на конвейере, без камер.

Компоновка вдоль ленты (Y), от левого конца к правому:

    [левый конец ленты] -> [СТЕНКА] --- 0.7 м --- [РАМКА] -> ... остальная лента ...

Стенка стоит прямо на левом торце конвейера (y_start) — сплошная панель с
прямоугольным проёмом (тоннелем) для прохода товара, обрамлённым бортиком
(выглядит как реальный портал, а не два обрубка плиты).

Рамка — арка из двух цилиндрических стоек с опорными плитами и перекладиной,
в промышленной жёлто-чёрной раскраске (сигнальные цвета) для контраста с
тёмной лентой и лучшей читаемости в кадре.

ЗАПУСК:
    python frame_and_wall_preview.py            # GUI, можно покрутить сцену
    python frame_and_wall_preview.py --headless # без окна, просто строит сцену
"""

import pybullet as p
import pybullet_data
import numpy as np
import argparse
import time

# ----------------------------------------------------------------------------
# ГЕОМЕТРИЯ — все размеры в метрах
# ----------------------------------------------------------------------------

WORKZONE_WIDTH = 6.0
WORKZONE_LENGTH = 10.0

CONVEYOR_LENGTH = 5.0
CONVEYOR_WIDTH = 0.5
CONVEYOR_HEIGHT = 0.6
BELT_THICKNESS = 0.02
WALL_HEIGHT_SIDE = 0.08   # бортики самой ленты (не путать со стенкой поста)
WALL_THICKNESS_SIDE = 0.01

FRAME_OFFSET_FROM_WALL = 0.7   # расстояние вдоль ленты от стенки до рамки

# --- стенка (портал на левом конце ленты) ---
GATE_WALL_HEIGHT = 0.55
GATE_WALL_THICKNESS = 0.035
GATE_TUNNEL_WIDTH = CONVEYOR_WIDTH + 0.06   # проём чуть шире ленты
GATE_TUNNEL_HEIGHT = 0.30                    # высота проёма над лентой
GATE_WALL_COLOR = [0.16, 0.18, 0.22, 1.0]    # тёмно-графитовый, промышленный
GATE_TRIM_COLOR = [0.85, 0.65, 0.05, 1.0]    # янтарная окантовка проёма

# --- рамка (арка со стойками) ---
FRAME_POST_HEIGHT = 0.85
FRAME_POST_RADIUS = 0.02
FRAME_CROSSBAR_RADIUS = 0.018
FRAME_BASE_PLATE_SIZE = [0.10, 0.10, 0.015]
STRIPE_COLOR_A = [0.95, 0.75, 0.05, 1.0]     # жёлтый (сигнальный)
STRIPE_COLOR_B = [0.08, 0.08, 0.08, 1.0]     # чёрный

# ---------------------------------------------------------------------------

def _box(half_extents, position, color, orientation=None, mass=0):
    col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
    vis_id = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents, rgbaColor=color)
    kwargs = dict(baseMass=mass, baseCollisionShapeIndex=col_id,
                  baseVisualShapeIndex=vis_id, basePosition=position)
    if orientation is not None:
        kwargs["baseOrientation"] = orientation
    return p.createMultiBody(**kwargs)


def create_gate_wall(bounds, y_abs):
    """
    Сплошная стенка (глухая заглушка/ограждение) — без проёма для прохода
    товара. Одна цельная панель во всю ширину и высоту + тонкая янтарная
    окантовка по верхнему краю для контраста и завершённого вида.
    """
    cx = bounds["x_center"]
    z_belt = bounds["z_top"]
 
    full_span = bounds["width"] + 0.4  # стенка чуть шире ленты
    z_center_wall = z_belt + GATE_WALL_HEIGHT / 2
 
    ids = []
 
    # основная панель — одна цельная плита
    ids.append(_box(
        [full_span / 2, GATE_WALL_THICKNESS / 2, GATE_WALL_HEIGHT / 2],
        [cx, y_abs, z_center_wall], GATE_WALL_COLOR,
    ))
 
    # янтарная окантовка по верхнему краю — тонкая полоса во всю ширину
    trim_t = 0.02
    ids.append(_box(
        [full_span / 2, GATE_WALL_THICKNESS / 2 + 0.002, trim_t / 2],
        [cx, y_abs, z_belt + GATE_WALL_HEIGHT - trim_t / 2], GATE_TRIM_COLOR,
    ))
 
    return {"ids": ids, "y_abs": y_abs}
 
 
def create_frame(bounds, y_abs):
    """
    Арка-рамка: два цилиндрических столба на опорных плитах + горизонтальная
    цилиндрическая перекладина, сигнальная жёлто-чёрная раскраска (полосы
    ближе к основанию столбов — как на реальном промышленном оборудовании).
    """
    cx = bounds["x_center"]
    z_belt = bounds["z_top"]
    half_span = bounds["width"] / 2 + 0.05
 
    post_ids = []
    for side in (-1, 1):
        x = cx + side * half_span
 
        # опорная плита
        plate_half = [s / 2 for s in FRAME_BASE_PLATE_SIZE]
        _box(plate_half, [x, y_abs, z_belt + plate_half[2]], [0.2, 0.2, 0.22, 1])
 
        # столб — цилиндр, смотрится аккуратнее бокса
        col_id = p.createCollisionShape(
            p.GEOM_CYLINDER, radius=FRAME_POST_RADIUS, height=FRAME_POST_HEIGHT
        )
        vis_id = p.createVisualShape(
            p.GEOM_CYLINDER, radius=FRAME_POST_RADIUS, length=FRAME_POST_HEIGHT,
            rgbaColor=STRIPE_COLOR_B,
        )
        post_id = p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=col_id, baseVisualShapeIndex=vis_id,
            basePosition=[x, y_abs, z_belt + FRAME_BASE_PLATE_SIZE[2] + FRAME_POST_HEIGHT / 2],
        )
        post_ids.append(post_id)
 
        # сигнальные полосы у основания столба (2 жёлтых кольца-насечки)
        stripe_h = 0.03
        for i, sz in enumerate([0.10, 0.20]):
            col_id = p.createCollisionShape(
                p.GEOM_CYLINDER, radius=FRAME_POST_RADIUS + 0.002, height=stripe_h
            )
            vis_id = p.createVisualShape(
                p.GEOM_CYLINDER, radius=FRAME_POST_RADIUS + 0.002, length=stripe_h,
                rgbaColor=STRIPE_COLOR_A,
            )
            p.createMultiBody(
                baseMass=0, baseCollisionShapeIndex=col_id, baseVisualShapeIndex=vis_id,
                basePosition=[x, y_abs, z_belt + FRAME_BASE_PLATE_SIZE[2] + sz],
            )
 
    # перекладина сверху
    crossbar_z = z_belt + FRAME_BASE_PLATE_SIZE[2] + FRAME_POST_HEIGHT
    span = 2 * half_span
    col_id = p.createCollisionShape(
        p.GEOM_CYLINDER, radius=FRAME_CROSSBAR_RADIUS, height=span
    )
    vis_id = p.createVisualShape(
        p.GEOM_CYLINDER, radius=FRAME_CROSSBAR_RADIUS, length=span,
        rgbaColor=STRIPE_COLOR_B,
    )
    quat = p.getQuaternionFromEuler([0, np.pi / 2, 0])  # цилиндр по умолчанию вдоль Z -> кладём вдоль X
    crossbar_id = p.createMultiBody(
        baseMass=0, baseCollisionShapeIndex=col_id, baseVisualShapeIndex=vis_id,
        basePosition=[cx, y_abs, crossbar_z], baseOrientation=quat,
    )
 
    return {"post_ids": post_ids, "crossbar_id": crossbar_id, "y_abs": y_abs}
 