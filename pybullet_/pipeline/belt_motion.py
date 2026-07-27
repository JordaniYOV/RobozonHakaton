"""
Движение товаров вдоль ленты конвейера со скоростью belt_speed_mps (по ТЗ — 1 м/с).

Подход — кинематический (не через физическую силу трения): на каждом шаге
симуляции для каждого товара проверяется, лежит ли он на поверхности данной
ленты (по локальной Z относительно центра ленты, независимо от наклона), и
если да — его позиция сдвигается вдоль локальной Y (направление движения)
на speed * dt. Ориентация объекта не меняется (скольжение, не качение) —
предсказуемо, без дрожания, точно соответствует заданной скорости.

Работает для ЛЮБОЙ секции конвейера, построенной через create_conveyor()
(conveyor_universal.py) — горизонтальной или наклонной — потому что вся
геометрия считается в локальных координатах ленты (rotate по orientation),
а не в предположении "лента вдоль мировой Y".
"""

import pybullet as p
import numpy as np


def _quat_conjugate(q):
    x, y, z, w = q
    return [-x, -y, -z, w]


def _rotate_vec(q, v):
    x, y, z, w = q
    qv = np.array([x, y, z])
    v = np.array(v, dtype=float)
    return v + 2 * w * np.cross(qv, v) + 2 * np.cross(qv, np.cross(qv, v))


def world_to_local(bounds, world_pos):
    """Переводит мировую точку в локальные координаты ленты (относительно center)."""
    q_inv = _quat_conjugate(bounds["orientation"])
    rel = np.array(world_pos) - np.array(bounds["center"])
    return _rotate_vec(q_inv, rel)


def local_to_world(bounds, local_xyz):
    return bounds["local_to_world"](local_xyz)


def is_on_belt(bounds, body_id, z_tolerance=0.03, y_margin=0.05):
    """
    Проверяет, лежит ли объект на поверхности ЭТОЙ ленты: локальная Z близка
    к поверхности (z_tolerance) и локальная Y в пределах длины ленты (с
    запасом y_margin по краям — чтобы объект не "срывался" из-под движения
    чуть раньше времени на входе/выходе).
    """
    pos, _ = p.getBasePositionAndOrientation(body_id)
    local = world_to_local(bounds, pos)
    surface_z = bounds["surface_offset_local"]

    on_surface = abs(local[2] - surface_z) < z_tolerance
    in_length = -(bounds["length"] / 2 + y_margin) <= local[1] <= (bounds["length"] / 2 + y_margin)
    in_width = abs(local[0]) <= (bounds["width"] / 2 + y_margin)

    return on_surface and in_length and in_width, local


def move_objects_along_belt(bounds, body_ids, speed_mps, dt, loop=False,
                             z_tolerance=0.03, y_margin=0.05, force=False):
    """
    Сдвигает объекты из body_ids вдоль локальной Y данной ленты на
    speed_mps * dt.

    force=False (по умолчанию) — режим для ТОВАРОВ: двигаются только те
    объекты, что реально лежат на поверхности ленты (see is_on_belt);
    объекты, которые ещё падают или уже сошли с ленты, не трогаются —
    для них продолжает действовать обычная физика.

    force=True — режим для ЭЛЕМЕНТОВ САМОЙ ЛЕНТЫ (например, поперечных
    бортиков-разделителей): они двигаются БЕЗУСЛОВНО каждый шаг, независимо
    от текущей позиции — это не "товар на ленте", а часть механизма ленты,
    которая обязана ехать всегда. loop в этом режиме обычно должен быть
    True, иначе разделители после одного прохода длины ленты укатятся в
    бесконечность и пропадут из вида.

    loop=True — при выходе за конец ленты (локальная Y > length/2) объект
    телепортируется обратно к началу.

    Возвращает список body_id, которые фактически были сдвинуты.
    """
    moved = []
    for body_id in body_ids:
        if force:
            pos, _ = p.getBasePositionAndOrientation(body_id)
            local = world_to_local(bounds, pos)
        else:
            on_belt, local = is_on_belt(bounds, body_id, z_tolerance, y_margin)
            if not on_belt:
                continue

        new_local_y = local[1] + speed_mps * dt

        if loop:
            length = bounds["length"]
            # приводим к диапазону (-length/2, length/2] через модуль —
            # устойчиво работает даже если объект уже сильно "убежал" вперёд
            new_local_y = ((new_local_y + length / 2) % length) - length / 2

        new_local = [local[0], new_local_y, local[2]]
        new_world = local_to_world(bounds, new_local)

        _, orn = p.getBasePositionAndOrientation(body_id)
        p.resetBasePositionAndOrientation(body_id, new_world, orn)
        p.resetBaseVelocity(body_id, linearVelocity=[0, 0, 0], angularVelocity=[0, 0, 0])

        moved.append(body_id)

    return moved


def object_progress(bounds, body_id):
    """
    Возвращает долю пройденного пути вдоль ленты (0.0 = начало, 1.0 = конец)
    для объекта — удобно для логики "объект достиг поста детекции на 40%
    длины" и т.п., независимо от наклона/ориентации ленты.
    """
    pos, _ = p.getBasePositionAndOrientation(body_id)
    local = world_to_local(bounds, pos)
    return (local[1] + bounds["length"] / 2) / bounds["length"]