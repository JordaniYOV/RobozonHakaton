"""
config/conveyor_conf.py

Конфигурация конвейера для сортировки объектов.
Меняя эти поля, ConveyorBuilder может строить конвейер любой длины,
ширины и угла наклона без изменения кода строителя.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Union


@dataclass
class StlObjectSpec:
    """
    Описание объекта на ленте, заданного своей STL-моделью.

    Всё физическое (габариты, масса, "округлость" формы) можно НЕ указывать -
    при сборке сцены ConveyorBuilder сам вызовет mesh_tools.analyze_mesh() и
    определит это по самому mesh-файлу (габариты - по bounding box, масса -
    объём * плотность материала из таблицы MATERIAL_DENSITY_KG_M3). Это и
    используется по умолчанию: add_stl_model("bag.stl") - без единого лишнего
    параметра.

    Ручное dims_mm/mass остаётся доступным, если автоопределение промахнулось
    (например, для объекта с внутренними полостями, которые меш не показывает)
    или просто для точности - явно указанные значения всегда приоритетнее
    автоопределения.

    Без габаритов (ни явных, ни автоопределённых) билдер расставляет
    STL-объекты по сетке для мелких примитивов (~40 мм) - для чего-то крупнее
    это почти гарантированно перехлёст при спавне -> взрыв контактного солвера
    (NaN/Inf в QACC) на первых шагах симуляции. Поэтому автоопределение
    включено по умолчанию (trimesh обязателен для этого).
    """
    path: str                                              # путь к .stl файлу
    scale: Union[float, Tuple[float, float, float]] = 1.0  # можно одно число или (sx, sy, sz)
    mass: Optional[float] = None                            # None = определить автоматически (объём * плотность)
    rgba: Tuple[float, float, float, float] = (0.75, 0.75, 0.78, 1.0)
    name: str = ""                                          # если пусто - сгенерируется автоматически
    dims_mm: Optional[Tuple[float, float, float]] = None    # None = определить автоматически из меша
    is_round_hint: Optional[bool] = None                     # None = определить автоматически (эвристика по форме)
    material: str = "plastic"                                # для оценки плотности, если mass не задан явно
    density: Optional[float] = None                          # кг/м^3; переопределяет таблицу material, если задан

    # --- Точная коллизия ---
    use_convex_decomposition: bool = True   # автоматически резать меш на выпуклые куски (CoACD/VHACD)
    max_convex_hulls: int = 5              # верхний предел числа кусков (точность vs. скорость)
    decomposition_threshold: float = 0.05   # допустимая ошибка приближения для CoACD

    def scale_xyz(self) -> Tuple[float, float, float]:
        if isinstance(self.scale, (int, float)):
            return (float(self.scale),) * 3
        return tuple(self.scale)  # type: ignore[return-value]


@dataclass
class ConveyorConfig:
    conveyers_configs: list[dict] = field(default_factory=lambda: [
        {
            "name": "main_conv", 
            "pos": [0.0, 0.0, 0.0],
            "length": 2.1,
            "width": 0.5,
            "belt_thickness": 0.08,
            "incline_deg": 0.0,
            "height": 0.2,
            "roller_radius": 0.02,  # обратите внимание: опечатка в "raduis" -> должно быть "radius"
            "enable_legs": True,
            "leg_radius": 0.02,     # и здесь тоже опечатка
            "leg_spacing": 1.0,
            "leg_inset": 0.03,
            "leg_margin": 0.15,
            "enable_rails": True,
            "rail_height": 0.05,
            "rail_thickness": 0.01,
            "enable_dividers": False,
            "divider_spacing": 0.7,
            "divider_height": 0.08,
            "divider_thickness": 0.01,
            "divider_loop": False,
            "divider_drop_height": 0.05,
            "divider_drop_duration": 0.3
        },
        {
            "name": "sorting_conv", 
            "pos": [2.35, -0.25, 0.0],
            "turn_deg": 90.0,
            "length": 0.5,
            "width": 0.5,
            "belt_thickness": 0.08,
            "incline_deg": 0.0,
            "height": 0.1,
            "roller_radius": 0.02,  # обратите внимание: опечатка в "raduis" -> должно быть "radius"
            "enable_legs": True,
            "leg_radius": 0.02,     # и здесь тоже опечатка
            "leg_spacing": 1.0,
            "leg_inset": 0.03,
            "leg_margin": 0.15,
            "enable_rails": True,
            "rail_height": 0.06,
            "rail_thickness": 0.01,
            "enable_dividers": True,
            "divider_spacing": 0.7,
            "divider_height": 0.08,
            "divider_thickness": 0.01,
            "divider_loop": True,
            "divider_drop_height": 0.05,
            "divider_drop_duration": 0.3
        }, 
        {
            "name": "left_way", 
            "pos": [2.35, 0.25, 0.0],
            "turn_deg": 90.0,
            "length": 0.5,
            "width": 0.5,
            "belt_thickness": 0.08,
            "incline_deg": 20.0,
            "height": 0.1,
            "roller_radius": 0.02,  # обратите внимание: опечатка в "raduis" -> должно быть "radius"
            "enable_legs": True,
            "leg_radius": 0.02,     # и здесь тоже опечатка
            "leg_spacing": 1.0,
            "leg_inset": 0.03,
            "leg_margin": 0.15,
            "enable_rails": True,
            "rail_height": 0.06,
            "rail_thickness": 0.01,
            "enable_dividers": True,
            "divider_spacing": 0.7,
            "divider_height": 0.08,
            "divider_thickness": 0.01,
            "divider_loop": True,
            "divider_drop_height": 0.05,
            "divider_drop_duration": 0.3
        }
    ])

    # # --- Геометрия конвейера ---
    # length: float = 3.0            # длина ленты, м
    # width: float = 0.5             # ширина ленты, м (дефолт 50 см)
    # belt_thickness: float = 0.01   # толщина ленты, м
    # incline_deg: float = 0.0       # угол наклона конвейера, градусы (0 = горизонтально)
    # height: float = 0.15           # высота верхней плоскости ленты над полом, м

    # # --- Ролики ---
    # roller_radius: float = 0.02    # радиус роликов на концах ленты, м

    # # --- Ножки (опорные стойки рамы) ---
    # enable_legs: bool = True
    # leg_radius: float = 0.02       # радиус ножки, м
    # leg_spacing: float = 1.0       # расстояние между парами ножек вдоль ленты, м
    # leg_inset: float = 0.03        # отступ ножки от края ленты внутрь, м
    # leg_margin: float = 0.15       # отступ первой/последней ножки от концов ленты, м

    # # --- Бортики (side rails) ---
    # enable_rails: bool = True
    # rail_height: float = 0.06      # высота бортика над лентой, м
    # rail_thickness: float = 0.01   # толщина бортика, м

    # # --- Разделители (flights/dividers) ---
    # enable_dividers: bool = True
    # divider_spacing: float = 0.7   # расстояние между разделителями, м
    # divider_height: float = 0.08   # высота разделителя над лентой, м
    # divider_thickness: float = 0.01
    # divider_loop: bool = True          # разделители возвращаются к началу после конца ленты
    # divider_drop_height: float = 0.01  # на сколько выше ленты разделитель появляется при возврате, м
    # divider_drop_duration: float = 0.001  # время плавного опускания на своё место, с

    debug_show_collision_geoms: float = False


    # --- Динамика ленты (вариант "прямое управление скоростью") ---
    belt_speed: float = 1.0
    belt_rotation_damping: float = 2.0
    belt_friction: Tuple[float, float, float] = (0.6, 0.05, 0.005)
    belt_drag_kp: float = 15.0   
    belt_hover_margin: float = 0.06
    freeze_rotation_on_belt: bool = True
    belt_rotation_damping: float = 0.02

    # --- Объекты на ленте (спавн для демонстрации сортировки) ---
    n_objects: int = 6
    object_size: float = 0.04      # половина стороны / радиус объекта, м (для примитивов)
    spawn_margin: float = 0.15     # отступ от начала ленты при спавне, м
    spawn_gap: float = 0.04        # минимальный зазор между соседними объектами при спавне, м
    object_angular_damping: float = 0.2  # общее демпфирование свободного сустава объектов

    # --- Стабильность солвера (важно для тяжёлых/крупных STL-объектов) ---
    solver_iterations: int = 50
    contact_solref: Tuple[float, float] = (0.02, 2.0)      # было (0.02, 1.0)
    contact_solimp: Tuple[float, float, float] = (0.9, 0.99, 0.001)  # менее упругий

    # --- STL-модели объектов (опционально, вместо/вместе с примитивами) ---
    stl_objects: List[StlObjectSpec] = field(default_factory=list)
    object_container: tuple[float, float, float] = (-10.0,-10.0, -10.0 )
    spawn_tilt_deg: float = 0.0    # случайный наклон при спавне, град.
    spawn_seed: int = 42           # семя случайности, для воспроизводимости

    # --- Симуляция ---
    timestep: float = 0.005
    gravity: Tuple[float, float, float] = (0.0, 0.0, -9.81)

    # --- Камера для рендера/детекции ---
    cam_distance: float = 1.4