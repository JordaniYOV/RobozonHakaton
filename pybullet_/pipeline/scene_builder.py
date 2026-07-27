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


# def create_conveyor(cfg, name="main"):
#     """
#     Создаёт секцию конвейера по конфигу (см. scene_config.yaml: main_conveyor
#     или repack_conveyor). Возвращает id тел + bounds — реальные границы для
#     дальнейшего размещения объектов и камер.
#     """
#     cx, cy = cfg["center"]
#     cz = cfg["height"]
#     length, width = cfg["length"], cfg["width"]
#     belt_thickness = cfg["belt_thickness"]
#     wall_height, wall_thickness = cfg["wall_height"], cfg["wall_thickness"]

#     half_extents_belt = [width / 2, length / 2, belt_thickness / 2]
#     col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents_belt)
#     vis_id = p.createVisualShape(
#         p.GEOM_BOX, halfExtents=half_extents_belt, rgbaColor=[0.12, 0.12, 0.12, 1]
#     )
#     belt_id = p.createMultiBody(
#         baseMass=0, baseCollisionShapeIndex=col_id, baseVisualShapeIndex=vis_id,
#         basePosition=[cx, cy, cz],
#     )

#     wall_half = [wall_thickness, length / 2, wall_height / 2]
#     wall_z = cz + belt_thickness / 2 + wall_height / 2
#     wall_ids = []
#     for side in (-1, 1):
#         wx = cx + side * (width / 2 + wall_thickness)
#         col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=wall_half)
#         vis_id = p.createVisualShape(
#             p.GEOM_BOX, halfExtents=wall_half, rgbaColor=[0.7, 0.1, 0.1, 0.3]
#         )
#         wall_id = p.createMultiBody(
#             baseMass=0, baseCollisionShapeIndex=col_id, baseVisualShapeIndex=vis_id,
#             basePosition=[wx, cy, wall_z],
#         )
#         wall_ids.append(wall_id)

#     leg_ids = []
#     n_legs = max(2, int(length // 1.0) + 1)
#     leg_positions_y = np.linspace(cy - length / 2 + 0.2, cy + length / 2 - 0.2, n_legs)
#     leg_half = [0.03, 0.03, cz / 2]
#     for ly in leg_positions_y:
#         for side in (-1, 1):
#             lx = cx + side * (width / 2 - 0.03)
#             col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=leg_half)
#             vis_id = p.createVisualShape(
#                 p.GEOM_BOX, halfExtents=leg_half, rgbaColor=[0.3, 0.3, 0.3, 1]
#             )
#             leg_id = p.createMultiBody(
#                 baseMass=0, baseCollisionShapeIndex=col_id, baseVisualShapeIndex=vis_id,
#                 basePosition=[lx, ly, cz / 2],
#             )
#             leg_ids.append(leg_id)

#     bounds = {
#         "y_start": cy - length / 2,
#         "y_end": cy + length / 2,
#         "x_center": cx,
#         "z_top": cz + belt_thickness / 2,
#         "width": width,
#         "length": length,
#     }

#     return {
#         "name": name,
#         "belt_id": belt_id,
#         "wall_ids": wall_ids,
#         "leg_ids": leg_ids,
#         "bounds": bounds,
#     }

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

    return conveyors, frame, gate_wall