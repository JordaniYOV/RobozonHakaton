"""
pipeline/conveyor_builder.py

Универсальный строитель конвейерных лент MuJoCo (MJCF) произвольной длины,
ширины и угла наклона, с роликами, ножками, бортиками, разделителями
(flights) и лотками сортировки. Поддерживает объекты как из примитивов,
так и из произвольных STL-моделей.

Физика ленты реализована по "варианту 1" (см. main.py):
лента - это статичная геометрия, а движение объектов эмулируется прямым
заданием скорости в контроллере во время симуляции. Разделители - это
независимые mocap-тела, которые двигаются вдоль конвейера и зацикливаются
в конце ленты, как настоящие "flights" на реальном сортировочном конвейере.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from config.conveyor_conf import ConveyorConfig, StlObjectSpec
from pipeline.mesh_tools import analyze_mesh, decompose_mesh


@dataclass
class DividerSpec:
    name: str
    u0: float  # начальная позиция вдоль ленты в локальных координатах, м


class ConveyorBuilder:
    """
    Строит MJCF-сцену конвейера по ConveyorConfig.

    Локальная система координат конвейера:
        u - вдоль направления движения ленты (0 = начало, length = конец)
        v - поперёк ленты (ширина), 0 = центр
        w - высота над плоскостью пола конвейера (0 = пол под конвейером)

    Всё, что относится к конвейеру (ролики, лента, ножки, бортики,
    разделители), размещается через local_to_world(), поэтому угол наклона
    (incline_deg) достаточно поменять в конфиге - вся геометрия и физика
    пересчитаются автоматически.
    """

    def __init__(self, cfg: ConveyorConfig, origin: Tuple[float, float, float] = (0.0, 0.0, 0.0)):
        self.cfg = cfg
        self.origin = np.array(origin, dtype=float)
        self._theta = math.radians(cfg.incline_deg)

        self.dividers: List[DividerSpec] = self._make_divider_specs()
        self._objects_meta: List[dict] = []
        self._stl_objects: List[StlObjectSpec] = list(cfg.stl_objects)
        self._collision_parts: dict[str, List[str]] = {}  # spec.name -> [пути к выпуклым кускам]

    # ------------------------------------------------------------------ #
    # публичный API для динамического добавления STL-моделей
    # ------------------------------------------------------------------ #
    def add_stl_model(
        self,
        path: str,
        scale=1.0,
        mass: float | None = None,
        rgba: Tuple[float, float, float, float] = (0.75, 0.75, 0.78, 1.0),
        name: str = "",
        dims_mm: Tuple[float, float, float] | None = None,
        is_round_hint: bool | None = None,
        material: str = "plastic",
        density: float | None = None,
    ) -> StlObjectSpec:
        """
        Добавляет объект на ленту из STL-файла. Вызывать до build_xml().

        Ничего, кроме path, указывать не обязательно - габариты, масса и
        "округлость" формы определяются автоматически из самого меша при
        сборке сцены (см. mesh_tools.analyze_mesh). material/density влияют
        только на оценку массы, если mass не задан явно.
        """
        if not os.path.isfile(path):
            raise FileNotFoundError(f"STL-файл не найден: {path}")
        spec = StlObjectSpec(path=path, scale=scale, mass=mass, rgba=rgba,
                              name=name or f"stl_{len(self._stl_objects)}",
                              dims_mm=dims_mm, is_round_hint=is_round_hint,
                              material=material, density=density)
        self._stl_objects.append(spec)
        return spec

    # ------------------------------------------------------------------ #
    # геометрия / трансформации
    # ------------------------------------------------------------------ #
    def local_to_world(self, u: float, v: float, w: float) -> np.ndarray:
        """Переводит локальные координаты конвейера (u, v, w) в мировые (x, y, z)."""
        c, s = math.cos(self._theta), math.sin(self._theta)
        x = u * c + w * s
        y = v
        z = -u * s + w * c
        return self.origin + np.array([x, y, z])

    @property
    def belt_direction(self) -> np.ndarray:
        """Единичный вектор направления движения ленты в мировых координатах."""
        c, s = math.cos(self._theta), math.sin(self._theta)
        d = np.array([c, 0.0, -s])
        return d / np.linalg.norm(d)

    @property
    def belt_top_z_local(self) -> float:
        """Локальная высота верхней плоскости ленты (координата w)."""
        return self.cfg.height + self.cfg.belt_thickness / 2.0

    def _make_divider_specs(self) -> List[DividerSpec]:
        if not self.cfg.enable_dividers:
            return []
        specs = []
        margin = self.cfg.roller_radius + 0.02
        u = self.cfg.divider_spacing
        idx = 0
        while u < self.cfg.length - margin:
            specs.append(DividerSpec(name=f"divider_{idx}", u0=u))
            u += self.cfg.divider_spacing
            idx += 1
        return specs

    def _leg_positions(self) -> List[float]:
        """u-координаты пар ножек вдоль ленты."""
        cfg = self.cfg
        if not cfg.enable_legs:
            return []
        u_positions = [cfg.leg_margin]
        u = cfg.leg_margin + cfg.leg_spacing
        while u < cfg.length - cfg.leg_margin:
            u_positions.append(u)
            u += cfg.leg_spacing
        if u_positions[-1] < cfg.length - cfg.leg_margin - 1e-6:
            u_positions.append(cfg.length - cfg.leg_margin)
        return u_positions

    # ------------------------------------------------------------------ #
    # MJCF генерация
    # ------------------------------------------------------------------ #
    def _prepare_stl_specs(self) -> None:
        """
        Дозаполняет dims_mm/mass/is_round_hint у STL-объектов, для которых они
        не заданы явно, вызывая mesh_tools.analyze_mesh(). Это и даёт эффект
        "просто загрузил модельку" - габариты и масса берутся из самого файла.
        """
        for spec in self._stl_objects:
            if spec.dims_mm is not None and spec.mass is not None:
                if spec.is_round_hint is None:
                    spec.is_round_hint = False  # некритичная эвристика - дефолт без анализа меша
                continue  # габариты и масса заданы явно - автоопределение не нужно
            try:
                props = analyze_mesh(spec.path, spec.scale_xyz(), material=spec.material, density=spec.density)
            except RuntimeError as exc:
                raise RuntimeError(
                    f"Не удалось автоматически определить свойства '{spec.name}' ({spec.path}): {exc}"
                ) from exc

            if spec.dims_mm is None:
                spec.dims_mm = props["dims_mm"]
            if spec.mass is None:
                spec.mass = props["mass_kg"]
            if spec.is_round_hint is None:
                spec.is_round_hint = props["is_round_hint"]

            if not props["is_watertight"]:
                import warnings
                warnings.warn(
                    f"Меш '{spec.name}' ({spec.path}) не watertight - объём/масса "
                    f"оценены по выпуклой оболочке (может быть завышено). Для точности "
                    f"почини меш или укажи mass вручную."
                )

    def _prepare_collision_meshes(self) -> None:
        """
        Для каждого STL-объекта с use_convex_decomposition=True режет меш на
        выпуклые куски (кэшируется на диске) - это и есть точная автоматическая
        коллизия: загрузил файл, дальше всё происходит само.
        """
        for spec in self._stl_objects:
            if not spec.use_convex_decomposition or spec.name in self._collision_parts:
                continue
            try:
                parts = decompose_mesh(
                    spec.path,
                    max_convex_hulls=spec.max_convex_hulls,
                    threshold=spec.decomposition_threshold,
                )
                self._collision_parts[spec.name] = parts
            except RuntimeError as exc:
                import warnings
                warnings.warn(
                    f"{exc}\nОбъект '{spec.name}' временно переключён на обычный "
                    f"convex hull (spec.use_convex_decomposition=False)."
                )
                spec.use_convex_decomposition = False

    def build_xml(self, frame_xml) -> list[str]:
        self._prepare_stl_specs()
        self._prepare_collision_meshes()
        parts = [
            self._header(),
            self._assets(),
            "<worldbody>",
            self._lights_and_floor(),
            # self._camera(),
            self._legs(),
            self._rollers(),
            self._belt(),
            self._side_rails(),
            self._dividers_xml(),
            self._bins(),
            # self._objects(),
            self._stl_bodies(),
            frame_xml["frame_body"],
            frame_xml["cameras"], 
            "</worldbody>",
            self._actuators(),
            "</mujoco>",
        ]
        return "\n".join(parts)
    
    def _header(self) -> str:
        cfg = self.cfg
        return f"""<mujoco model="sorting_conveyor">
  <compiler angle="degree" autolimits="true"/>
  <visual>
    <global offwidth="1280" offheight="960"/>
  </visual>
  <option timestep="{cfg.timestep}" gravity="{cfg.gravity[0]} {cfg.gravity[1]} {cfg.gravity[2]}"
           iterations="{cfg.solver_iterations}"/>
  <default>
    <geom solref="{cfg.contact_solref[0]} {cfg.contact_solref[1]}"
          solimp="{cfg.contact_solimp[0]} {cfg.contact_solimp[1]} {cfg.contact_solimp[2]}"
          condim="6"/>
  </default>"""

    def _assets(self) -> str:
        mesh_lines = ""
        for spec in self._stl_objects:
            sx, sy, sz = spec.scale_xyz()
            scale_str = f"{sx} {sy} {sz}"
            # визуальный меш - оригинальная геометрия, полная детализация, без коллизии
            mesh_lines += f'\n    <mesh name="{spec.name}_visual" file="{spec.path}" scale="{scale_str}"/>'
            # коллизионные куски - выпуклая декомпозиция (или тот же файл, если декомпозиция выключена)
            parts_for_spec = self._collision_parts.get(spec.name, [spec.path])
            for i, part_path in enumerate(parts_for_spec):
                mesh_lines += (f'\n    <mesh name="{spec.name}_col{i}" file="{part_path}" '
                               f'scale="{scale_str}"/>')
        return f"""
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.65 0.75 0.9" rgb2="1 1 1" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.2 0.2 0.2" rgb2="0.3 0.3 0.3" width="300" height="300"/>
    <material name="floor_mat" texture="grid" texrepeat="6 6" reflectance="0.05"/>
    <material name="belt_mat" rgba="0.08 0.08 0.08 1"/>
    <material name="roller_mat" rgba="0.55 0.55 0.58 1"/>
    <material name="leg_mat" rgba="0.35 0.35 0.38 1"/>
    <material name="rail_mat" rgba="0.75 0.78 0.8 0.85"/>
    <material name="divider_mat" rgba="0.85 0.65 0.1 1"/>
    <material name="bin_a_mat" rgba="0.2 0.7 0.3 0.5"/>
    <material name="bin_b_mat" rgba="0.7 0.2 0.2 0.5"/>{mesh_lines}
  </asset>"""

    def _lights_and_floor(self) -> str:
        return """
    <light name="top_light" pos="0 0 3" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <light name="side_light" pos="2 -2 2" dir="-1 1 -1" diffuse="0.4 0.4 0.4"/>
    <geom name="floor" type="plane" size="5 5 0.1" material="floor_mat" pos="0 0 0"/>"""

    def _camera(self) -> str:
        cfg = self.cfg
        mid = self.local_to_world(cfg.length / 2, 0, self.belt_top_z_local)
        return f"""
    <camera name="conveyor_cam" pos="{mid[0]:.4f} {mid[1] - cfg.cam_distance * 2:.4f} {mid[2] + 1.4:.4f}"
            xyaxes="1 0 0 0 0.45 0.9"/>"""

    def _legs(self) -> str:
        """
        Опорные ножки: вертикальные цилиндры от пола (z=0) до нижней части
        рамы конвейера в данной точке ленты. Крепятся СНАРУЖИ бортиков
        (за пределами ширины ленты), а не внутри неё - иначе они физически
        пересекаются с объектами в крайних рядах спавна: объект оказывается
        внутри ножки, солвер выталкивает его с огромной силой -> объекты
        "отскакивают" уже на первом шаге симуляции.

        Используем geom с fromto - MuJoCo сам считает длину и ориентацию
        по двум мировым точкам, поэтому ножки остаются честно вертикальными
        даже на наклонном конвейере.
        """
        cfg = self.cfg
        if not cfg.enable_legs:
            return ""
        parts = []
        v_edge = cfg.width / 2 + cfg.rail_thickness + cfg.leg_inset
        for i, u in enumerate(self._leg_positions()):
            for side, v in (("l", v_edge), ("r", -v_edge)):
                top = self.local_to_world(u, v, cfg.height)
                bottom = np.array([top[0], top[1], 0.0])
                parts.append(f"""
    <body name="leg_{i}_{side}" pos="0 0 0">
        <geom type="cylinder" fromto="{bottom[0]:.4f} {bottom[1]:.4f} {bottom[2]:.4f}
                                        {top[0]:.4f} {top[1]:.4f} {top[2]:.4f}"
            size="{cfg.leg_radius:.4f}" material="leg_mat"/>
    </body>""")
        return "".join(parts)
    
    def _rollers(self) -> str:
        cfg = self.cfg
        z = self.belt_top_z_local
        p_start = self.local_to_world(0.0, 0.0, z)
        p_end = self.local_to_world(cfg.length, 0.0, z)
        r = cfg.roller_radius
        parts = []
        for name, p in (("roller_start", p_start), ("roller_end", p_end)):
            parts.append(f"""
    <body name="{name}" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}">
      <joint name="{name}_hinge" type="hinge" axis="0 1 0" damping="0.02"/>
      <geom type="cylinder" size="{r:.4f} {cfg.width / 2:.4f}" euler="90 0 0"
            material="roller_mat" mass="0.5"/>
    </body>""")
        return "".join(parts)

    def _belt(self) -> str:
        cfg = self.cfg
        center = self.local_to_world(cfg.length / 2, 0.0, self.belt_top_z_local)
        return f"""
    <body name="belt" pos="{center[0]:.4f} {center[1]:.4f} {center[2]:.4f}" euler="0 {cfg.incline_deg} 0">
      <geom name="belt_geom" type="box"
            size="{cfg.length / 2:.4f} {cfg.width / 2:.4f} {cfg.belt_thickness / 2:.4f}"
            friction="{cfg.belt_friction[0]} {cfg.belt_friction[1]} {cfg.belt_friction[2]}"
            material="belt_mat"/>
    </body>"""

    def _side_rails(self) -> str:
        """Бортики по краям ленты на всю длину - не дают объектам упасть вбок."""
        cfg = self.cfg
        if not cfg.enable_rails:
            return ""
        parts = []
        for side, sign in (("left", 1.0), ("right", -1.0)):
            v = sign * (cfg.width / 2 + cfg.rail_thickness / 2)
            w = self.belt_top_z_local + cfg.rail_height / 2
            center = self.local_to_world(cfg.length / 2, v, w)
            parts.append(f"""
    <body name="rail_{side}" pos="{center[0]:.4f} {center[1]:.4f} {center[2]:.4f}" euler="0 {cfg.incline_deg} 0">
      <geom type="box" size="{cfg.length / 2:.4f} {cfg.rail_thickness / 2:.4f} {cfg.rail_height / 2:.4f}"
            material="rail_mat"/>
    </body>""")
        return "".join(parts)

    def _dividers_xml(self) -> str:
        """
        Разделители - mocap-тела (обязательно прямые дети worldbody).
        Их позиция задаётся программно из main.py через data.mocap_pos,
        поэтому здесь только начальная расстановка с шагом divider_spacing.
        """
        cfg = self.cfg
        z = self.belt_top_z_local + cfg.divider_height / 2
        parts = []
        for d in self.dividers:
            p = self.local_to_world(d.u0, 0.0, z)
            parts.append(f"""
    <body name="{d.name}" mocap="true" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" euler="0 {cfg.incline_deg} 0">
      <geom type="box" size="{cfg.divider_thickness / 2:.4f} {cfg.width / 2:.4f} {cfg.divider_height / 2:.4f}"
            material="divider_mat"/>
    </body>""")
        return "".join(parts)

    def _bins(self) -> str:
        """Два лотка сортировки по бокам в конце ленты (статичные стенки)."""
        cfg = self.cfg
        h = cfg.bin_wall_height
        end_u = cfg.length + cfg.bin_depth / 2 + 0.1
        left = self.local_to_world(end_u, cfg.width / 2 + cfg.bin_width / 2 + 0.05, 0.0)
        right = self.local_to_world(end_u, -(cfg.width / 2 + cfg.bin_width / 2 + 0.05), 0.0)
        parts = []
        for name, p, mat in (("bin_a", left, "bin_a_mat"), ("bin_b", right, "bin_b_mat")):
            parts.append(f"""
    <body name="{name}" pos="{p[0]:.4f} {p[1]:.4f} {h / 2:.4f}">
      <geom type="box" size="{cfg.bin_depth / 2:.4f} {cfg.bin_width / 2:.4f} {h / 2:.4f}" material="{mat}"/>
    </body>""")
        return "".join(parts)

    def _objects(self) -> str:
        """Спавнит объекты-примитивы разной формы/цвета у начала ленты."""
        cfg = self.cfg
        shapes = ["box", "cylinder", "sphere"]
        colors = [(0.85, 0.2, 0.2, 1.0), (0.2, 0.5, 0.85, 1.0), (0.25, 0.8, 0.35, 1.0)]
        z = self.belt_top_z_local + cfg.object_size + 0.01
        parts = []
        for i in range(cfg.n_objects):
            u = cfg.spawn_margin + (i // 3) * (2 * cfg.object_size + 0.06)
            v = ((i % 3) - 1) * (cfg.width / 2 - cfg.object_size - 0.02)
            p = self.local_to_world(u, v, z)
            shape = shapes[i % len(shapes)]
            rgba = colors[i % len(colors)]
            s = cfg.object_size
            rgba_str = f"{rgba[0]} {rgba[1]} {rgba[2]} {rgba[3]}"
            if shape == "box":
                geom = f'<geom type="box" size="{s} {s} {s}" rgba="{rgba_str}" mass="0.1"/>'
            elif shape == "cylinder":
                geom = f'<geom type="cylinder" size="{s} {s}" rgba="{rgba_str}" mass="0.1"/>'
            else:
                geom = f'<geom type="sphere" size="{s}" rgba="{rgba_str}" mass="0.1"/>'

            self._objects_meta.append({"name": f"obj_{i}", "class": shape})
            parts.append(f"""
    <body name="obj_{i}" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}">
      <joint type="free" damping="{cfg.object_angular_damping}"/>
      {geom}
    </body>""")
        return "".join(parts)

    @staticmethod
    def _box_diag_inertia(mass: float, dims_m: Tuple[float, float, float]) -> Tuple[float, float, float]:
        """Инерция сплошного бокса с габаритами dims_m (Lx, Ly, Lz), как безопасное приближение."""
        lx, ly, lz = dims_m
        ixx = mass * (ly ** 2 + lz ** 2) / 12.0
        iyy = mass * (lx ** 2 + lz ** 2) / 12.0
        izz = mass * (lx ** 2 + ly ** 2) / 12.0
        return ixx, iyy, izz

    def _stl_bodies(self) -> str:
        """
        Спавнит объекты из STL-моделей (mesh-геометрия) следом за примитивами.

        Два источника нестабильности (NaN/Inf в QACC), которых здесь избегаем:
          1. Перехлёст при спавне - курсор `u_cursor` продвигается по реальной
             длине КАЖДОГО объекта (dims_mm), а не по фиксированной сетке
             примитивов, поэтому крупный меш не влезает в соседа/бортик/лоток.
          2. Плохая инерция от неманифолдного меша - если dims_mm заданы, задаём
             <inertial> явно (приближение сплошным боксом) вместо того, чтобы
             доверять автоматическому расчёту MuJoCo по convex hull меша.
        """
        cfg = self.cfg
        if not self._stl_objects:
            return ""

        # курсор продолжает сетку после последнего примитива, чтобы не пересечься с ней
        n_primitive_rows = (cfg.n_objects + 2) // 3
        u_cursor = cfg.spawn_margin + n_primitive_rows * (2 * cfg.object_size + 0.06) + cfg.spawn_gap

        parts = []
        for spec in self._stl_objects:
            if spec.dims_mm is not None:
                length_m, width_m, height_m = (d / 1000.0 for d in spec.dims_mm)
            else:
                # нет реальных габаритов - используем размер примитива как консервативную оценку
                length_m = width_m = height_m = cfg.object_size * 2

            extra_gap = cfg.spawn_gap * (1.3 if spec.is_round_hint else 1.0)

            u = u_cursor + length_m / 2
            half = length_m / 2
            # не даём объекту заспавниться поверх разделителя - сдвигаем за него
            for d in self.dividers:
                if abs(d.u0 - u) < half + cfg.divider_thickness + extra_gap:
                    u = d.u0 + half + cfg.divider_thickness + extra_gap
            u_cursor = u + half + extra_gap

            # объект центрируется по ширине ленты - безопасно для любых габаритов до ширины ленты
            v = 0.0
            z = self.belt_top_z_local + height_m / 2 + 0.01

            p = cfg.object_container
            rgba_str = f"{spec.rgba[0]} {spec.rgba[1]} {spec.rgba[2]} {spec.rgba[3]}"
            self._objects_meta.append({"name": spec.name, "class": "stl"})

            if spec.dims_mm is not None:
                ixx, iyy, izz = self._box_diag_inertia(spec.mass, (length_m, width_m, height_m))
                inertial = (f'<inertial pos="0 0 0" mass="{spec.mass}" '
                            f'diaginertia="{ixx:.8f} {iyy:.8f} {izz:.8f}"/>')
            else:
                inertial = ""

            # видимый geom - полная детализация исходного меша, коллизия выключена (contype/conaffinity=0)
            visual_geom = (f'<geom type="mesh" mesh="{spec.name}_visual" rgba="{rgba_str}" '
                            f'contype="0" conaffinity="0"')
            if spec.dims_mm is None:
                visual_geom += f' mass="{spec.mass}"'
            visual_geom += "/>"

            # коллизионные geom'ы - выпуклые куски декомпозиции, невидимые (alpha=0), но физически активные
            n_parts = len(self._collision_parts.get(spec.name, [spec.path]))
            collision_mass_attr = "" if spec.dims_mm is not None else f' mass="{max(spec.mass / n_parts, 1e-4)}"'
            collision_geoms = "\n      ".join(
                f'<geom type="mesh" mesh="{spec.name}_col{i}" rgba="0 0 0 0"{collision_mass_attr}/>'
                for i in range(n_parts)
            )

            parts.append(f"""
    <body name="{spec.name}" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}">
      <joint type="free" damping="{cfg.object_angular_damping}"/>
      {inertial}
      {visual_geom}
      {collision_geoms}
    </body>""")

        if u_cursor > cfg.length - cfg.roller_radius:
            import warnings
            warnings.warn(
                f"STL-объекты (общая длина спавн-зоны {u_cursor:.2f} м) не помещаются "
                f"до конца ленты ({cfg.length} м). Увеличь cfg.length или уменьши "
                f"количество/размер объектов, иначе они заспавнятся за роликом."
            )

        return "".join(parts)

    def _actuators(self) -> str:
        return """
  <actuator>
    <velocity name="roller_start_act" joint="roller_start_hinge" kv="20" ctrlrange="-50 50"/>
    <velocity name="roller_end_act" joint="roller_end_hinge" kv="20" ctrlrange="-50 50"/>
  </actuator>"""

    # ------------------------------------------------------------------ #
    # для контроллеров в main.py
    # ------------------------------------------------------------------ #
    @property
    def objects_meta(self) -> List[dict]:
        return list(self._objects_meta)