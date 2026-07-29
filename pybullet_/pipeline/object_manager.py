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
    """Создаёт collision/visual shape в зависимости от type: box, sphere, cylinder или mesh."""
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

    elif obj_type == "sphere":
        radius_m = obj_cfg["radius_mm"] / 1000
        col_id = p.createCollisionShape(p.GEOM_SPHERE, radius=radius_m)
        vis_id = p.createVisualShape(
            p.GEOM_SPHERE, radius=radius_m,
            rgbaColor=obj_cfg.get("color_rgba", [0.6, 0.6, 0.6, 1.0]),
        )
        return col_id, vis_id

    elif obj_type == "cylinder":
        # ВАЖНО: цилиндр создаётся стоящим ВЕРТИКАЛЬНО (ось вдоль локальной Z
        # ленты) — устойчив на плоской поверхности без доп. поворота, и даёт
        # именно круглое сечение сверху / прямоугольный силуэт сбоку, что и
        # нужно проверять камерам поста детекции (круглое/не круглое).
        radius_m = obj_cfg["radius_mm"] / 1000
        height_m = obj_cfg["height_mm"] / 1000
        col_id = p.createCollisionShape(p.GEOM_CYLINDER, radius=radius_m, height=height_m)
        vis_id = p.createVisualShape(
            p.GEOM_CYLINDER, radius=radius_m, length=height_m,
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


def spawn_object_on_belt_kinematic(obj_cfg, bounds, y_offset, x_offset=0.0,
                                    orientation=None, random_yaw=True, base_dir="."):
    """
    Создаёт объект СРАЗУ на поверхности ленты, БЕЗ какой-либо физической
    симуляции падения/устаканивания. mass=0 — объект полностью
    кинематический (как бортики-разделители): не подвержен гравитации и
    столкновениям вообще, его движение полностью управляется
    belt_motion.move_objects_along_belt(..., force=True).

    Почему это решает проблему укатывания круглых объектов: раз для него
    никогда не запускается свободная физика (стадия "падение и
    устаканивание"), у него физически нет возможности завалиться на
    нестабильную сторону или покатиться — он остаётся ровно в той позе, в
    которой был создан, всегда. Цена этого решения — сам момент появления
    на ленте не анимирован падением (объект просто "материализуется" уже
    лежащим), что для демо-показа обычно не критично.

    orientation — явный кватернион (если нужна конкретная поза, например
    для проверки конкретного ракурса). Если None и random_yaw=True (по
    умолчанию) — случайный поворот вокруг вертикальной оси (имитирует
    случайную укладку товара на ленту, но объект остаётся "правильной
    стороной вверх" — устойчиво и реалистично для большинства грузов).
    Если нужна полностью случайная 3D-ориентация (объект может лежать на
    любой грани/боку) — передайте orientation с случайными all-3 углами
    самостоятельно через p.getQuaternionFromEuler(np.random.uniform(0,2*pi,3)).
    """
    col_id, vis_id = _create_shapes_for_object(obj_cfg, base_dir)

    if orientation is None:
        if random_yaw:
            yaw = np.random.uniform(0, 2 * np.pi)
            orientation = p.getQuaternionFromEuler([0, 0, yaw])
        else:
            orientation = (0, 0, 0, 1)

    x = bounds["x_center"] + x_offset
    y = bounds["y_start"] + y_offset
    probe_z = bounds["z_top"] + 0.3  # безопасная высота только для замера AABB

    bottom_offset, center_offset = physics_utils.measure_aabb_offsets(
        col_id, vis_id, [x, y, probe_z], orientation=orientation
    )
    z_final = bounds["z_top"] + bottom_offset  # НИКАКОГО drop_height — сразу на поверхности

    body_id = p.createMultiBody(
        baseMass=0,  # ключевое: без физики, полностью кинематический объект
        baseCollisionShapeIndex=col_id,
        baseVisualShapeIndex=vis_id,
        basePosition=[x, y, z_final],
        baseOrientation=orientation,
    )
    return body_id


def spawn_batch_kinematic(objects_cfg, bounds, spacing, start_y, base_dir,
                           x_jitter=0.0, random_yaw=True):
    """
    Создаёт все enabled=true товары из конфига сразу в кинематическом режиме
    (без физики), с равным шагом spacing вдоль ленты, начиная от start_y.
    x_jitter — опциональный случайный разброс поперёк ленты (имитирует
    неидеальную укладку товара по ширине), в метрах, +-x_jitter/2.
    """
    placed = []
    active_objects = [o for o in objects_cfg if o.get("enabled", True)]

    for i, obj_cfg in enumerate(active_objects):
        y_offset = start_y + i * spacing
        x_offset = np.random.uniform(-x_jitter / 2, x_jitter / 2) if x_jitter else 0.0

        body_id = spawn_object_on_belt_kinematic(
            obj_cfg, bounds, y_offset, x_offset=x_offset,
            random_yaw=random_yaw, base_dir=base_dir,
        )
        placed.append({"name": obj_cfg["name"], "body_id": body_id, "config": obj_cfg})
        print(f"  [+] {obj_cfg['name']} -> body_id={body_id}, y_offset={y_offset:.2f} м "
              f"(кинематический, без физики)")

    return placed


def place_object(obj_cfg, bounds, physics_cfg, placement_cfg, y_offset, base_dir,
                  x_offset=0.0):
    """
    Размещает один объект на ленте по конфигу С ФИЗИКОЙ (падение +
    устаканивание через p.stepSimulation, вызывается снаружи). Для товаров
    без плоской устойчивой опорной грани (шлем, лежащая бутылка) физическое
    устаканивание может закончиться неустойчивой позой и укатыванием — для
    таких случаев используйте spawn_object_on_belt_kinematic() выше (без
    физики вообще, объект создаётся сразу в финальной позе на ленте).

    Корректно учитывает смещение origin меша (объект не проваливается и не
    падает с большой высоты), задаёт физически верный центр масс, применяет
    настройки контакта/CCD.

    Для круглых объектов (is_round_hint / type sphere-cylinder) высота
    падения по умолчанию уменьшена почти до нуля — см. object_manager
    docs / README: даже небольшое падение может опрокинуть объект без
    плоской опорной грани (шлем, лежащая бутылка) на нестабильную
    криволинейную сторону, откуда он укатывается с ленты. Также можно
    задать spawn_orientation_euler_deg в конфиге объекта — явная поправка
    стартовой ориентации (в градусах, [roll, pitch, yaw]), если исходный
    STL был экспортирован с осями, не совпадающими с "верхом" по Z.
    """
    mass = min(obj_cfg.get("mass_kg", 1.0), placement_cfg["max_mass_kg"])
    col_id, vis_id = _create_shapes_for_object(obj_cfg, base_dir)

    obj_type = obj_cfg.get("type", "box")
    is_round = obj_type in ("sphere", "cylinder") or obj_cfg.get("is_round_hint", False)

    spawn_euler_deg = obj_cfg.get("spawn_orientation_euler_deg")
    if spawn_euler_deg:
        spawn_orientation = p.getQuaternionFromEuler(
            [np.radians(a) for a in spawn_euler_deg]
        )
    else:
        spawn_orientation = (0, 0, 0, 1)

    x = bounds["x_center"] + x_offset
    y = bounds["y_start"] + y_offset
    probe_z = bounds["z_top"] + 0.3  # безопасная высота только для замера AABB

    bottom_offset, center_offset = physics_utils.measure_aabb_offsets(
        col_id, vis_id, [x, y, probe_z], orientation=spawn_orientation
    )

    # drop_height: для круглых объектов — почти без падения (минимизирует
    # риск опрокидывания на нестабильную сторону при устаканивании физикой);
    # можно переопределить явно через obj_cfg["drop_height_m"]
    if "drop_height_m" in obj_cfg:
        drop_height = obj_cfg["drop_height_m"]
    elif is_round:
        drop_height = 0.002
    else:
        drop_height = placement_cfg["drop_height"]

    z_final = bounds["z_top"] + bottom_offset + drop_height

    body_id = p.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=col_id,
        baseVisualShapeIndex=vis_id,
        basePosition=[x, y, z_final],
        baseOrientation=spawn_orientation,
        baseInertialFramePosition=center_offset,
    )

    physics_utils.apply_contact_settings(body_id, physics_cfg)

    if is_round:
        # Ключевая правка физики для КРУГЛЫХ объектов — работает одинаково
        # для примитивов (sphere/cylinder) И для реальных STL/OBJ-моделей
        # (type: mesh) с is_round_hint: true (шлем, банка, мяч и т.п. из
        # Компаса). rollingFriction/spinningFriction — это общее свойство
        # тела в Bullet, не зависящее от того, mesh это, sphere или box, так
        # что применяется точно так же независимо от способа задания формы.
        #
        # По умолчанию в Bullet rollingFriction=0 и spinningFriction=0 —
        # круглый объект может катиться или бесконечно крутиться на месте от
        # малейшего численного толчка солвера. Задаём небольшое ненулевое
        # сопротивление + гашение вращения + нулевую упругость (без отскока).
        #
        # Важный нюанс для mesh: PyBullet строит collision shape динамического
        # mesh-тела как ВЫПУКЛУЮ ОБОЛОЧКУ (convex hull) от геометрии — для
        # реально круглых форм (шар, банка, шлем без острых вогнутостей) это
        # даёт достаточно точную физическую форму. Если модель имеет заметные
        # вогнутости (например, узкое горлышко бутылки) — выпуклая оболочка
        # их "запаяет", геометрия станет чуть более гладкой/устойчивой, чем
        # оригинал. Для наших целей это не проблема: круглые объекты всё
        # равно почти сразу заменяются на бокс (см. swap_to_box) после
        # детекции на первом посту камер, так что окно, где их физика вообще
        # имеет значение, короткое.
        p.changeDynamics(
            body_id, -1,
            rollingFriction=0.03,
            spinningFriction=0.03,
            restitution=0.0,
            angularDamping=0.4,
        )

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
    obj_ids = []
    spacing = placement_cfg["spacing"]

    active_objects = [o for o in objects_cfg if o.get("enabled", True)]

    for i, obj_cfg in enumerate(active_objects):
        y_offset = start_y + i * spacing
        body_id = place_object(
            obj_cfg, bounds, physics_cfg, placement_cfg, y_offset, base_dir
        )
        obj_ids.append(body_id)
        placed.append({"name": obj_cfg["name"], "body_id": body_id, "config": obj_cfg})
        print(f"  [+] {obj_cfg['name']} -> body_id={body_id}, y_offset={y_offset:.2f} м")

    return placed, obj_ids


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