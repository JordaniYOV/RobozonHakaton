"""
Построение статичной геометрии сцены: рабочая зона, конвейер(ы), бортики
(полноценные BOX-коллайдеры, не тонкие плоскости — защита от туннелирования),
несущие опоры.
"""

import pybullet as p
import numpy as np

from .frame import create_gate_wall, create_frame, _box
from .conveyor_builder import create_conveyor, create_branch_from_edge

def create_floor(workzone_cfg):
    half_extents = [workzone_cfg["width"] / 2, workzone_cfg["length"] / 2, 0.01]
    col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
    vis_id = p.createVisualShape(
        p.GEOM_BOX, halfExtents=half_extents, rgbaColor=[0.85, 0.85, 0.85, 1]
    )
    return p.createMultiBody(
        baseMass=0, baseCollisionShapeIndex=col_id, baseVisualShapeIndex=vis_id,
        basePosition=[0, 0, -0.01],
    )


def draw_workzone_boundary(workzone_cfg):
    """Чисто визуальная разметка границ зоны — не участвует в физике."""
    hw, hl = workzone_cfg["width"] / 2, workzone_cfg["length"] / 2
    corners = [
        [-hw, -hl, 0.001], [hw, -hl, 0.001],
        [hw, hl, 0.001], [-hw, hl, 0.001],
        [-hw, -hl, 0.001],
    ]
    for i in range(len(corners) - 1):
        p.addUserDebugLine(corners[i], corners[i + 1], lineColorRGB=[1, 0, 0], lineWidth=2)
    p.addUserDebugLine([0, -hl, 0.001], [0, hl, 0.001], lineColorRGB=[0, 0, 1], lineWidth=1)
    p.addUserDebugLine([-hw, 0, 0.001], [hw, 0, 0.001], lineColorRGB=[0, 0, 1], lineWidth=1)

def create_width_dividers(bounds, y_start, y_end, cfg):
    """
    Ставит поперечные бортики-разделители во всю ширину ленты (по оси X),
    с равным шагом spacing вдоль ленты (по Y), в диапазоне [y_start, y_end].
    Бортик — тонкая невысокая перемычка (высота height, толщина thickness),
    не полноценная стенка: чисто визуальная разметка "слотов" под товары
    и лёгкое физическое препятствие для позиционирования объекта на ленте.
    """
    thickness = cfg["dividers"]["divider_thickness"]
    height = cfg["dividers"]["divider_height"]
    spacing = cfg["dividers"]["divider_spacing"]
    color = cfg["dividers"]["divider_color"]

    cx = bounds["x_center"]
    z_belt = bounds["z_top"]
    half_extents = [bounds["width"] / 2, thickness / 2, height / 2]

    ys = np.arange(y_start, y_end + 1e-6, spacing)
    ids = []
    for y in ys:
        ids.append(_box(
            half_extents, [cx, y, z_belt + height / 2], color,
        ))
    return ids


def build_static_scene(scene_cfg):
    """
    Строит всю статичную геометрию из конфига: пол, границы зоны, основной
    конвейер, опционально доупаковочный конвейер (если enabled: true).
    Возвращает словарь с id/bounds всех построенных лент — используется
    дальше для размещения объектов и камер.
    """
    create_floor(scene_cfg["workzone"])
    draw_workzone_boundary(scene_cfg["workzone"])
    
    conveyors = {}
    conveyors["main"] = create_conveyor(scene_cfg["main_conveyor"], name="main")
    bounds = conveyors["main"]["bounds"]
 
    # стенка — прямо на левом конце ленты (y_start)
    wall_y = bounds["y_start"]
    gate_wall = create_gate_wall(bounds, wall_y)
    
    FRAME_OFFSET_FROM_WALL = 0.7

    # рамка — в 70 см от стенки, вглубь ленты
    frame_y = wall_y + FRAME_OFFSET_FROM_WALL
    frame = create_frame(bounds, frame_y)

    branch_a = create_branch_from_edge(bounds, y_offset=0.20, side=-1,
                                     length=0.5, width=0.35, tilt_deg=30)
    branch_b = create_branch_from_edge(bounds, y_offset=0.45, side=1,
                                     length=0.5, width=0.35, tilt_deg=30)

    divider_ids = create_width_dividers(bounds, bounds["y_start"], bounds["y_end"], scene_cfg)
    repack_cfg = scene_cfg.get("repack_conveyor", {})
    if repack_cfg.get("enabled"):
        conveyors["repack"] = create_conveyor(repack_cfg, name="repack")

    return conveyors, frame, gate_wall, divider_ids