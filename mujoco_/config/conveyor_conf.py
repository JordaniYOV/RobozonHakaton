"""
config/conveyor_conf.py

Конфигурация конвейера для сортировки объектов.
Меняя эти поля, ConveyorBuilder может строить конвейер любой длины,
ширины и угла наклона без изменения кода строителя.
"""
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class StlObjectSpec:
    """Описание объекта на ленте, заданного своей STL-моделью."""
    path: str                                         # путь к .stl файлу
    coll_size: Tuple[float, float]
    mass: float = 0.1
    scale: Tuple[float, float, float] = (0.001, 0.001, 0.001)
    rgba: Tuple[float, float, float, float] = (0.75, 0.75, 0.78, 1.0)
    name: str = ""  
    collision_form: str = ""                                

@dataclass
class ConveyorConfig:
    # --- Геометрия конвейера ---
    length: float = 2.1            # длина ленты, м
    width: float = 0.5             # ширина ленты, м (дефолт 50 см)
    belt_thickness: float = 0.01   # толщина ленты, м
    incline_deg: float = 0.0       # угол наклона конвейера, градусы (0 = горизонтально)
    height: float = 0.15           # высота верхней плоскости ленты над полом, м

    # --- Ролики ---
    roller_radius: float = 0.02    # радиус роликов на концах ленты, м

    # --- Ножки (опорные стойки рамы) ---
    enable_legs: bool = True
    leg_radius: float = 0.02       # радиус ножки, м
    leg_spacing: float = 1.0       # расстояние между парами ножек вдоль ленты, м
    leg_inset: float = 0.03        # отступ ножки от края ленты внутрь, м
    leg_margin: float = 0.15       # отступ первой/последней ножки от концов ленты, м

    # --- Бортики (side rails) ---
    enable_rails: bool = True
    rail_height: float = 0.08      # высота бортика над лентой, м
    rail_thickness: float = 0.01   # толщина бортика, м

    # --- Разделители (flights/dividers) ---
    enable_dividers: bool = True
    divider_spacing: float = 0.7   # расстояние между разделителями, м
    divider_height: float = 0.05   # высота разделителя над лентой, м
    divider_thickness: float = 0.01

    # --- Динамика ленты (вариант "прямое управление скоростью") ---
    belt_speed: float = 1                       # м/с
    # трение (скольжение, кручение, качение) - повышенные torsional/rolling
    # компоненты нужны, чтобы объекты не раскручивались и не катились сами по себе
    belt_friction: Tuple[float, float, float] = (1.5, 0.08, 0.02)
    freeze_rotation_on_belt: bool = True   # гасить угловую скорость объектов на ленте

    # --- Объекты на ленте (спавн для демонстрации сортировки) ---
    n_objects: int = 6
    object_size: float = 0.04      # половина стороны / радиус объекта, м
    spawn_margin: float = 0.15     # отступ от начала ленты при спавне, м
    object_angular_damping: float = 1.0  # общее демпфирование свободного сустава объектов
    reservoir_pos = (0, 0, -10) 
    # --- Лотки сортировки в конце ленты ---
    bin_width: float = 0.3
    bin_depth: float = 0.3
    bin_wall_height: float = 0.1

    # --- Симуляция ---
    timestep: float = 0.002
    gravity: Tuple[float, float, float] = (0.0, 0.0, -9.81)

    # --- Камера для рендера/детекции ---
    cam_distance: float = 1.4