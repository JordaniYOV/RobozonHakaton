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
    max_convex_hulls: int = 16              # верхний предел числа кусков (точность vs. скорость)
    decomposition_threshold: float = 0.05   # допустимая ошибка приближения для CoACD

    def scale_xyz(self) -> Tuple[float, float, float]:
        if isinstance(self.scale, (int, float)):
            return (float(self.scale),) * 3
        return tuple(self.scale)  # type: ignore[return-value]


@dataclass
class ConveyorConfig:
    # --- Геометрия конвейера ---
    length: float = 3.0            # длина ленты, м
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
    rail_height: float = 0.06      # высота бортика над лентой, м
    rail_thickness: float = 0.01   # толщина бортика, м

    # --- Разделители (flights/dividers) ---
    enable_dividers: bool = True
    divider_spacing: float = 0.7   # расстояние между разделителями, м
    divider_height: float = 0.08   # высота разделителя над лентой, м
    divider_thickness: float = 0.01

    # --- Динамика ленты (вариант "прямое управление скоростью") ---
    belt_speed: float = 1                       # м/с
    # трение (скольжение, кручение, качение) - повышенные torsional/rolling
    # компоненты нужны, чтобы объекты не раскручивались и не катились сами по себе
    belt_friction: Tuple[float, float, float] = (1.5, 0.08, 0.02)
 
    # объекты толкаются к скорости ленты СИЛОЙ (не прямой перезаписью qvel) -
    # так контактный солвер не видит скачков скорости и объекты не подпрыгивают
    belt_drag_kp: float = 5.0          # 1/с - скорость схождения линейной скорости к скорости ленты
    freeze_rotation_on_belt: bool = True     # гасить вращение объектов в контакте с лентой
    belt_rotation_damping: float = 0.02      # Н*м*с - вязкое демпфирование вращения (не мгновенный сброс)

    # --- Объекты на ленте (спавн для демонстрации сортировки) ---
    n_objects: int = 6
    object_size: float = 0.04      # половина стороны / радиус объекта, м (для примитивов)
    spawn_margin: float = 0.15     # отступ от начала ленты при спавне, м
    spawn_gap: float = 0.04        # минимальный зазор между соседними объектами при спавне, м
    object_angular_damping: float = 0.2  # общее демпфирование свободного сустава объектов

    # --- Стабильность солвера (важно для тяжёлых/крупных STL-объектов) ---
    solver_iterations: int = 50
    contact_solref: Tuple[float, float] = (0.01, 1.0)   # (time constant, damping ratio)
    contact_solimp: Tuple[float, float, float] = (0.95, 0.99, 0.001)

    # --- STL-модели объектов (опционально, вместо/вместе с примитивами) ---
    stl_objects: List[StlObjectSpec] = field(default_factory=list)
    object_container: tuple[float, float, float] = (-10.0,-10.0, -10.0 )

    # --- Лотки сортировки в конце ленты ---
    bin_width: float = 0.3
    bin_depth: float = 0.3
    bin_wall_height: float = 0.1

    # --- Симуляция ---
    timestep: float = 0.01
    gravity: Tuple[float, float, float] = (0.0, 0.0, -9.81)

    # --- Камера для рендера/детекции ---
    cam_distance: float = 1.4