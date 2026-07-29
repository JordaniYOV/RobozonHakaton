"""
Конфигурация конвейера.
Все параметры централизованы здесь.
"""
from dataclasses import dataclass
from typing import Tuple


@dataclass
class ConveyorConfig:
    """Настройки одного конвейера."""

    name: str = "conveyor_1"

    # === Геометрия ===
    length: float = 4.0               # Длина ленты, м
    width: float = 0.8                # Ширина ленты, м
    frame_height: float = 0.6         # Высота рамы (ось ленты от пола), м

    # === Ролики (визуал) ===
    roller_radius: float = 0.03       # Радиус ролика, м
    roller_count: int = 16            # Количество роликов (визуал)
    roller_speed: float = 10.0        # Скорость вращения роликов, рад/с

    # === Лента (рабочая поверхность) ===
    belt_thickness: float = 0.01      # Толщина ленты, м
    belt_speed: float = 1.0           # Целевая скорость ленты, м/с
    belt_friction: Tuple[float, float, float] = (1.0, 0.005, 0.0001)
    belt_rgba: Tuple[float, float, float, float] = (0.15, 0.15, 0.15, 1.0)

    # === Рама ===
    frame_thickness: float = 0.04
    leg_width: float = 0.06
    leg_count_x: int = 3              # 2, 3 или 4
    frame_rgba: Tuple[float, float, float, float] = (0.25, 0.25, 0.28, 1.0)

    # === Бортики ===
    side_walls: bool = True
    side_wall_height: float = 0.06
    side_wall_thickness: float = 0.02
    wall_rgba: Tuple[float, float, float, float] = (0.15, 0.55, 0.85, 0.9)

    # === Перегородки (разделители) ===
    dividers: bool = True
    divider_count: int = 3
    divider_height: float = 0.05
    divider_thickness: float = 0.02

    # === Позиция и наклон ===
    position: Tuple[float, float, float] = (0.0, 0.0, 1.0)
    euler: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    # === Физика контактов ===
    solref: Tuple[float, float] = (0.02, 1.0)
    solimp: Tuple[float, float, float, float, float] = (0.9, 0.95, 0.001, 0.5, 2.0)

    # === Контроллер (если surfacevel не работает) ===
    use_surfacevel: bool = True       # Попробовать surfacevel (MuJoCo 3.11+)
    controller_gain: float = 80.0     # Gain силового поля, Н/(м/с)
    controller_damping: float = 20.0  # Демпфирование поперёк ленты