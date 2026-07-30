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
        self._stl_objects: List[StlObjectSpec] = []
        self.origin = np.array(origin, dtype=float)
        self._theta = math.radians(cfg.incline_deg)

        self.dividers: List[DividerSpec] = self._make_divider_specs()
        self._objects_meta: List[dict] = []

    # ------------------------------------------------------------------ #
    # публичный API для динамического добавления STL-моделей
    # ------------------------------------------------------------------ #
    def add_stl_model(
        self,
        path: str,
        coll_size: Tuple[float, float], 
        scale: Tuple[float, float, float] = (0.001, 0.001, 0.001),
        mass: float = 0.1,
        rgba: Tuple[float, float, float, float] = (0.75, 0.75, 0.78, 1.0),
        name: str = "",
        collision_form: str = "", 
        dims_mm: Tuple[float, float, float] = (100.0, 100.0, 100.0), 
    ) -> StlObjectSpec:
        """
        Добавляет объект на ленту, заданный STL-файлом, вместо примитивной формы.
        Вызывать до build_xml(). Путь должен существовать на диске.
        """
        if not os.path.isfile(path):
            raise FileNotFoundError(f"STL-файл не найден: {path}")
        
        # coll_size = tuple(x * y for x, y in zip(scale, dims_mm))
        
        spec = StlObjectSpec(path=path, mass=mass, rgba=rgba,
                              name=name or f"stl_{len(self._stl_objects)}", 
                              collision_form=collision_form, coll_size=coll_size, scale=scale)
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
    def build_xml(self) -> str:
        parts = [
            self._header(),
            self._assets(),
            "<worldbody>",
            self._lights_and_floor(),
            self._camera(),
            self._legs(),
            self._rollers(),
            self._belt(),
            self._side_rails(),
            self._dividers_xml(),
            self._bins(),
            # self._objects(),
            self._stl_bodies(),
            "</worldbody>",
            self._actuators(),
            "</mujoco>",
        ]
        return "\n".join(parts)

    def _header(self) -> str:
        cfg = self.cfg
        return f"""<mujoco model="sorting_conveyor">
  <compiler angle="degree" autolimits="true"/>
  <option timestep="{cfg.timestep}" gravity="{cfg.gravity[0]} {cfg.gravity[1]} {cfg.gravity[2]}"/>
  <default>
    <geom solref="0.02 1" solimp="0.9 0.95 0.001 0.5 2"/>
  </default>"""

    def _assets(self) -> str:
        mesh_lines = "".join(
            f'\n    <mesh name="{spec.name}_mesh" file="{spec.path}" '
            f'scale="{spec.scale[0]} {spec.scale[1]} {spec.scale[2]}"/>'
            for spec in self._stl_objects
        )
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
        рамы конвейера в данной точке ленты. Используем geom с fromto -
        MuJoCo сам считает длину и ориентацию по двум мировым точкам.
        """
        cfg = self.cfg
        if not cfg.enable_legs:
            return ""
        parts = []
        v_edge = cfg.width / 2 - cfg.leg_inset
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

    def _stl_bodies(self) -> str:
        """Спавнит объекты из STL-моделей (mesh-геометрия) следом за примитивами."""
        cfg = self.cfg
        if not self._stl_objects:
            return ""
        z = self.belt_top_z_local + 0.05
        step = 0.7
        start_block = (cfg.n_objects + 2) // 3  # продолжаем сетку спавна после примитивов
        parts = []
        for i, spec in enumerate(self._stl_objects):
            p = cfg.reservoir_pos
            rgba_str = f"{spec.rgba[0]} {spec.rgba[1]} {spec.rgba[2]} {spec.rgba[3]}"
            coll_size = f"{spec.coll_size[0]} {spec.coll_size[1]}"
            self._objects_meta.append({"name": spec.name, "class": "stl"})
            print(spec)
            parts.append(f"""
    <body name="{spec.name}" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}">
      <joint type="free" damping="{cfg.object_angular_damping}"/>
   
      <geom type="mesh" mesh="{spec.name}_mesh" rgba="{rgba_str}" mass="{spec.mass}"/>
    </body>""")
            print(parts)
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