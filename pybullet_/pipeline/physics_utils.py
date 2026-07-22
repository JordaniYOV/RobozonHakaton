"""
Настройка физического мира и утилиты для безопасного размещения объектов —
всё, что мы отлаживали по ходу разработки: солвер, CCD, границы, проверка
контакта.
"""

import pybullet as p
import pybullet_data
import numpy as np


def setup_world(physics_cfg):
    p.setGravity(0, 0, physics_cfg["gravity"])
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setPhysicsEngineParameter(
        fixedTimeStep=physics_cfg["fixed_time_step"],
        numSolverIterations=physics_cfg["num_solver_iterations"],
        numSubSteps=physics_cfg["num_sub_steps"],
    )


def apply_contact_settings(body_id, physics_cfg):
    """Единая точка применения жёсткости контакта + CCD — вызывать на каждом теле."""
    p.changeDynamics(
        body_id, -1,
        contactStiffness=physics_cfg["contact_stiffness"],
        contactDamping=physics_cfg["contact_damping"],
        ccdSweptSphereRadius=physics_cfg["ccd_swept_sphere_radius"],
        # ccdMotionThreshold=physics_cfg["ccd_motion_threshold"],
    )


def measure_aabb_offsets(col_id, vis_id, probe_position):
    """
    Создаёт временное тело в probe_position, замеряет его AABB и удаляет.
    Возвращает (bottom_offset, center_offset) — насколько origin меша выше
    нижней точки объекта, и насколько геометрический центр смещён от origin.
    Нужно, чтобы корректно поставить объект НА поверхность (не проваливаясь,
    не паря в воздухе) и задать физически верный центр масс, независимо от
    того, где реально находится origin в исходном файле модели.
    """
    temp_id = p.createMultiBody(
        baseMass=0, baseCollisionShapeIndex=col_id, baseVisualShapeIndex=vis_id,
        basePosition=probe_position,
    )
    aabb_min, aabb_max = p.getAABB(temp_id)
    p.removeBody(temp_id)

    bottom_offset = probe_position[2] - aabb_min[2]
    center_offset = [
        (aabb_min[i] + aabb_max[i]) / 2 - probe_position[i] for i in range(3)
    ]
    return bottom_offset, center_offset


def safe_simulate(body_id, bounds, physics_cfg, steps=240, max_retries=3, margin=0.02):
    """
    Прогоняет физику до устаканивания позы, проверяет что объект не укатился
    за пределы ленты. При выходе за границы — пробует переставить повыше и
    повторить (актуально в первую очередь для крупных объектов у бортиков).
    Возвращает (success: bool, final_pos: tuple).
    """
    for attempt in range(max_retries):
        for _ in range(steps):
            p.stepSimulation()

        pos, _ = p.getBasePositionAndOrientation(body_id)
        x, y, z = pos
        in_x = abs(x - bounds["x_center"]) < (bounds["width"] / 2 - margin)
        in_y = bounds["y_start"] + margin < y < bounds["y_end"] - margin

        if in_x and in_y:
            return True, pos

        # не улёгся в границах — приподнимаем и пробуем снова
        p.resetBasePositionAndOrientation(
            body_id,
            [bounds["x_center"], (bounds["y_start"] + bounds["y_end"]) / 2, bounds["z_top"] + 0.2],
            [0, 0, 0, 1],
        )
        p.resetBaseVelocity(body_id, [0, 0, 0], [0, 0, 0])

    return False, pos