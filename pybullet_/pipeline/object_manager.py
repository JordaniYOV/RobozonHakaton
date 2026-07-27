"""
Загрузка и размещение товаров на конвейере из конфигурационного файла.
Все объекты создаются через единую безопасную процедуру: динамический
расчёт смещения origin по AABB (устраняет и "падение с 5 метров", и
"проваливание сквозь ленту"), корректный центр масс для сложных мешей.
"""

import os
import pybullet as p
import numpy as np

from . import physics_utils


def _create_shapes_for_object(obj_cfg, base_dir):
    """Создаёт collision/visual shape в зависимости от type: box или mesh."""
    obj_type = obj_cfg.get("type", "box")

    if obj_type == "box":
        size_m = [d / 1000 for d in obj_cfg["size_mm"]]
        half_extents = [s / 2 for s in size_m]
        col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
        vis_id = p.createVisualShape(
            p.GEOM_BOX, halfExtents=half_extents,
            rgbaColor=obj_cfg.get("color_rgba", [0.6, 0.6, 0.6, 1.0]),
        )
        return col_id, vis_id

    elif obj_type == "mesh":
        mesh_path = obj_cfg["mesh_path"]
        if not os.path.isabs(mesh_path):
            mesh_path = os.path.join(base_dir, mesh_path)
        if not os.path.exists(mesh_path):
            raise FileNotFoundError(
                f"Не найден файл модели: {mesh_path}. Проверьте путь в "
                f"objects_config.yaml и что имя файла — латиницей без пробелов."
            )
        scale = obj_cfg.get("mesh_scale", 0.001)
        col_id = p.createCollisionShape(
            p.GEOM_MESH, fileName=mesh_path, meshScale=[scale] * 3
        )
        vis_id = p.createVisualShape(
            p.GEOM_MESH, fileName=mesh_path, meshScale=[scale] * 3,
            rgbaColor=obj_cfg.get("color_rgba", [0.6, 0.6, 0.6, 1.0]),
        )
        return col_id, vis_id

    else:
        raise ValueError(f"Неизвестный type объекта: {obj_type}")


def place_object(obj_cfg, bounds, physics_cfg, placement_cfg, y_offset, base_dir,
                  x_offset=0.0):
    """
    Размещает один объект на ленте по конфигу. Корректно учитывает смещение
    origin меша (объект не проваливается и не падает с большой высоты),
    задаёт физически верный центр масс, применяет настройки контакта/CCD.
    """
    mass = min(obj_cfg.get("mass_kg", 1.0), placement_cfg["max_mass_kg"])
    col_id, vis_id = _create_shapes_for_object(obj_cfg, base_dir)

    x = bounds["x_center"] + x_offset
    y = bounds["y_start"] + y_offset
    probe_z = bounds["z_top"] + 0.3  # безопасная высота только для замера AABB

    bottom_offset, center_offset = physics_utils.measure_aabb_offsets(
        col_id, vis_id, [x, y, probe_z]
    )

    z_final = bounds["z_top"] + bottom_offset + placement_cfg["drop_height"]

    body_id = p.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=col_id,
        baseVisualShapeIndex=vis_id,
        basePosition=[x, y, z_final],
        baseInertialFramePosition=center_offset,
    )

    physics_utils.apply_contact_settings(body_id, physics_cfg)

    return body_id


def load_objects_batch(objects_cfg, bounds, physics_cfg, placement_cfg, base_dir,
                        start_y=0.3):
    """
    Размещает все enabled=true объекты из конфига вдоль ленты с интервалом
    placement_cfg['spacing'] (по ТЗ — 0.7 м), начиная от start_y.
    Возвращает список {"name", "body_id", "config"} для дальнейшей работы
    (привязки категории после классификации, логирования и т.д.).
    """
    placed = []
    body_ids = []
    spacing = placement_cfg["spacing"]

    active_objects = [o for o in objects_cfg if o.get("enabled", True)]

    for i, obj_cfg in enumerate(active_objects):
        y_offset = start_y + i * spacing
        body_id = place_object(
            obj_cfg, bounds, physics_cfg, placement_cfg, y_offset, base_dir
        )
        body_ids.append(body_id)
        placed.append({"name": obj_cfg["name"], "body_id": body_id, "config": obj_cfg})
        print(f"  [+] {obj_cfg['name']} -> body_id={body_id}, y_offset={y_offset:.2f} м")

    return placed, body_ids


def swap_to_box(body_id, box_size_mm, bounds_or_pos, physics_cfg, mass_kg=2.0,
                 color_rgba=(0.6, 0.45, 0.3, 1.0)):
    """
    Заменяет тело (например, сложную mesh-модель товара с круглым сечением)
    на простой примитивный бокс — имитация переупаковки в коробку перед
    возвратом на основную ленту манипулятором. Физика для круглых объектов
    после этого момента не важна (см. обсуждение) — коробка не требует
    точной коллизии сложной геометрии.
    """
    pos, _ = p.getBasePositionAndOrientation(body_id)
    p.removeBody(body_id)

    size_m = [d / 1000 for d in box_size_mm]
    half_extents = [s / 2 for s in size_m]

    col_id = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
    vis_id = p.createVisualShape(
        p.GEOM_BOX, halfExtents=half_extents, rgbaColor=list(color_rgba)
    )
    box_id = p.createMultiBody(
        baseMass=mass_kg,
        baseCollisionShapeIndex=col_id,
        baseVisualShapeIndex=vis_id,
        basePosition=[pos[0], pos[1], pos[2] + 0.05],
        baseOrientation=[0, 0, 0, 1],
    )
    physics_utils.apply_contact_settings(box_id, physics_cfg)
    return box_id