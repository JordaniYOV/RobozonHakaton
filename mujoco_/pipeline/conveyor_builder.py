"""
pipeline/conveyor_builder.py

Универсальный строитель конвейерных лент MuJoCo (MJCF). Строит НЕСКОЛЬКО
независимых конвейеров из cfg.conveyers_configs (список словарей) - каждый
со своими длиной/шириной/углом наклона/положением в мире.

--- Поворот конвейера влево/вправо (turn_deg) ---
Добавлено новое необязательное поле конфига КАЖДОГО конвейера: "turn_deg".
incline_deg - это наклон вверх/вниз (вращение вокруг горизонтальной оси Y).
turn_deg - это поворот влево/вправо (вращение вокруг ВЕРТИКАЛЬНОЙ оси Z) -
конвейер остаётся прямым, но целиком разворачивается в горизонтальной
плоскости на нужный угол. Оба поля можно комбинировать (наклонный конвейер,
дополнительно развёрнутый в сторону). Не указан - по умолчанию 0 (прямо
вперёд), полностью обратная совместимость со старыми конфигами.

Пример: конвейер, который выходит из conv_main и поворачивает на 90° влево:

    conveyers_configs = [
        {"name": "conv_main", "pos": (0.0, 0.0, 0.0), "incline_deg": 0.0,
         "turn_deg": 0.0, "length": 3.0, ...},
        {"name": "conv_turn", "pos": (3.0, 0.0, 0.0), "incline_deg": 0.0,
         "turn_deg": 90.0, "length": 2.0, ...},
    ]

"pos" второго конвейера - это точка СТЫКА (где заканчивается первый и
начинается второй) в мировых координатах; сам поворот применяется уже
ПОСЛЕ размещения в этой точке, поэтому второй конвейер разворачивается
вокруг своего собственного начала (u=0), а не вокруг мировго origin.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
import random
from typing import Dict, List, Optional, Tuple

import numpy as np

from config.conveyor_conf import ConveyorConfig, StlObjectSpec
from pipeline.mesh_tools import analyze_mesh, decompose_mesh


@dataclass
class DividerSpec:
    name: str        # уникальное имя тела разделителя (уже с префиксом конвейера)
    u0: float         # начальная позиция вдоль ЭТОГО конвейера, м
    conv_name: str    # к какому конвейеру относится


class ConveyorBuilder:
    """
    Строит MJCF-сцену из ОДНОГО ИЛИ НЕСКОЛЬКИХ конвейеров по ConveyorConfig.
    """

    def __init__(self, cfg: ConveyorConfig, origin: Tuple[float, float, float] = (0.0, 0.0, 0.0)):
        self.cfg = cfg
        self.conveyers_configs = cfg.conveyers_configs
        self.origin = np.array(origin, dtype=float)

        self._theta = math.radians(self.conveyers_configs[0].get("incline_deg", 0.0))
        # yaw ("поворот влево/вправо") конвейера [0] по умолчанию - для
        # обратной совместимости с belt_direction/local_to_world без conv=
        self._theta_yaw = math.radians(self.conveyers_configs[0].get("turn_deg", 0.0))

        self._conv_names: List[str] = [
            conv.get("name", f"conv_{i}") for i, conv in enumerate(self.conveyers_configs)
        ]
        if len(set(self._conv_names)) != len(self._conv_names):
            raise ValueError(
                f"Имена конвейеров должны быть уникальны (conv['name']), получено: {self._conv_names}"
            )

        self.dividers: List[DividerSpec] = self._make_divider_specs()
        self._objects_meta: List[dict] = []
        self._stl_objects: List[StlObjectSpec] = list(cfg.stl_objects)
        self._collision_parts: dict[str, List[str]] = {}
        self.conv_by_name: Dict[str, dict] = dict(zip(self._conv_names, self.conveyers_configs))
        self._rng = random.Random(cfg.spawn_seed)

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
        if not os.path.isfile(path):
            raise FileNotFoundError(f"STL-файл не найден: {path}")
        spec = StlObjectSpec(path=path, scale=scale, mass=mass, rgba=rgba,
                              name=name or f"stl_{len(self._stl_objects)}",
                              dims_mm=dims_mm, is_round_hint=is_round_hint,
                              material=material, density=density)
        self._stl_objects.append(spec)
        return spec

    def _random_tilt_euler(self) -> str:
        d = self.cfg.spawn_tilt_deg
        if d <= 0:
            return "0 0 0"
        rx = self._rng.uniform(-d, d)
        ry = self._rng.uniform(-d, d)
        rz = self._rng.uniform(0, 360)
        return f"{rx:.2f} {ry:.2f} {rz:.2f}"

    def _origin_pitch_yaw(self, conv: Optional[dict]) -> Tuple[np.ndarray, float, float]:
        """
        Возвращает (origin, theta_pitch, theta_yaw) для данного конвейера.
        theta_pitch - наклон вверх/вниз (incline_deg, вращение вокруг Y).
        theta_yaw   - поворот влево/вправо (turn_deg, вращение вокруг
                      вертикальной оси Z) - конвейер разворачивается в
                      горизонтальной плоскости, оставаясь прямым.
        conv=None -> преобразование "по умолчанию" (conveyers_configs[0]).
        """
        if conv is None:
            return self.origin, self._theta, self._theta_yaw
        pos = conv.get("pos", (0.0, 0.0, 0.0))
        origin = self.origin + np.array(pos, dtype=float)
        theta_pitch = math.radians(conv.get("incline_deg", 0.0))
        theta_yaw = math.radians(conv.get("turn_deg", 0.0))
        return origin, theta_pitch, theta_yaw

    def local_to_world(self, u: float, v: float, w: float, conv: Optional[dict] = None) -> np.ndarray:
        """
        Переводит локальные координаты (u, v, w) КОНКРЕТНОГО конвейера в
        мировые (x, y, z). Сначала применяется наклон (pitch, вокруг Y -
        u/w вращаются, v не трогается), затем поворот (yaw, вокруг Z -
        получившиеся x/y вращаются, высота не трогается). Порядок совпадает
        с порядком, в котором MuJoCo применяет euler="0 incline_deg turn_deg"
        (интринсик X,Y,Z по умолчанию) к самим телам ленты/бортиков/
        разделителей - поэтому позиции тел и их ориентация всегда согласованы.
        """
        origin, theta_p, theta_y = self._origin_pitch_yaw(conv)
        cp, sp = math.cos(theta_p), math.sin(theta_p)
        x1 = u * cp + w * sp
        y1 = v
        z1 = -u * sp + w * cp
        cy, sy = math.cos(theta_y), math.sin(theta_y)
        x2 = x1 * cy - y1 * sy
        y2 = x1 * sy + y1 * cy
        return origin + np.array([x2, y2, z1])

    def world_to_local(self, world_pos, conv: Optional[dict] = None) -> np.ndarray:
        """Обратное преобразование: сначала отменяем yaw, потом pitch."""
        origin, theta_p, theta_y = self._origin_pitch_yaw(conv)
        p = np.asarray(world_pos, dtype=float) - origin
        cy, sy = math.cos(theta_y), math.sin(theta_y)
        x1 = p[0] * cy + p[1] * sy
        y1 = -p[0] * sy + p[1] * cy
        z1 = p[2]
        cp, sp = math.cos(theta_p), math.sin(theta_p)
        u = x1 * cp - z1 * sp
        v = y1
        w = x1 * sp + z1 * cp
        return np.array([u, v, w])

    @property
    def belt_direction(self) -> np.ndarray:
        """Единичный вектор направления движения конвейера [0] (pitch + yaw)."""
        cp, sp = math.cos(self._theta), math.sin(self._theta)
        x1, y1, z1 = cp, 0.0, -sp  # направление вдоль +u после наклона
        cy, sy = math.cos(self._theta_yaw), math.sin(self._theta_yaw)
        d = np.array([x1 * cy - y1 * sy, x1 * sy + y1 * cy, z1])
        return d / np.linalg.norm(d)

    def belt_top_z_local(self, cfg: dict) -> float:
        return cfg["height"] + cfg["belt_thickness"] / 2.0

    def _make_divider_specs(self) -> List[DividerSpec]:
        specs: List[DividerSpec] = []
        for conv, conv_name in zip(self.conveyers_configs, self._conv_names):
            if not conv.get("enable_dividers", False):
                continue
            margin = conv["roller_radius"] + 0.02
            u = conv["divider_spacing"]
            idx = 0
            while u < conv["length"] - margin:
                specs.append(DividerSpec(name=f"{conv_name}_divider_{idx}", u0=u, conv_name=conv_name))
                u += conv["divider_spacing"]
                idx += 1
        return specs

    def dividers_for(self, conv_name: str) -> List[DividerSpec]:
        return [d for d in self.dividers if d.conv_name == conv_name]

    def _leg_positions(self, cfg: dict) -> List[float]:
        if not cfg.get("enable_legs", False):
            return []
        u_positions = [cfg["leg_margin"]]
        u = cfg["leg_margin"] + cfg["leg_spacing"]
        while u < cfg["length"] - cfg["leg_margin"]:
            u_positions.append(u)
            u += cfg["leg_spacing"]
        if u_positions[-1] < cfg["length"] - cfg["leg_margin"] - 1e-6:
            u_positions.append(cfg["length"] - cfg["leg_margin"])
        return u_positions

    def _prepare_stl_specs(self) -> None:
        for spec in self._stl_objects:
            if spec.dims_mm is not None and spec.mass is not None:
                if spec.is_round_hint is None:
                    spec.is_round_hint = False
                continue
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

    def build_xml(self, frame_xml) -> str:
        self._prepare_stl_specs()
        self._prepare_collision_meshes()
        parts = [
            self._header(),
            self._assets(),
            "<worldbody>",
            self._lights_and_floor(),
            self.crate_conveyers(),
            self._sorting_bins(self.conveyers_configs[0], self.conveyers_configs[0]["name"]),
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
          friction="{cfg.belt_friction[0]} {cfg.belt_friction[1]} {cfg.belt_friction[2]}"
          condim="6"/>
  </default>"""

    def _assets(self) -> str:
        mesh_lines = ""
        for spec in self._stl_objects:
            sx, sy, sz = spec.scale_xyz()
            scale_str = f"{sx} {sy} {sz}"
            mesh_lines += f'\n    <mesh name="{spec.name}_visual" file="{spec.path}" scale="{scale_str}"/>'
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
    <geom name="floor" type="plane" size="5 3 0.1" material="floor_mat" pos="0 0 0"/>"""

    def _legs(self, conv: dict, conv_name: str) -> str:
        if not conv.get("enable_legs", False):
            return ""
        parts = []
        v_edge = conv["width"] / 2 + conv["rail_thickness"] + conv["leg_inset"]
        for i, u in enumerate(self._leg_positions(conv)):
            for side, v in (("l", v_edge), ("r", -v_edge)):
                top = self.local_to_world(u, v, conv["height"], conv=conv)
                bottom = np.array([top[0], top[1], 0.0])
                parts.append(f"""
    <body name="{conv_name}_leg_{i}_{side}" pos="0 0 0">
        <geom type="cylinder" fromto="{bottom[0]:.4f} {bottom[1]:.4f} {bottom[2]:.4f}
                                        {top[0]:.4f} {top[1]:.4f} {top[2]:.4f}"
            size="{conv["leg_radius"]:.4f}" material="leg_mat"/>
    </body>""")
        return "".join(parts)

    def _rollers(self, conv: dict, conv_name: str) -> str:
        """
        ПРАВКА (turn_deg): у тела ролика раньше вообще не было euler - ось
        шарнира "axis=0 1 0" всегда совпадала с мировой осью Y. Пока
        конвейер не был повёрнут (turn_deg=0) это было правильно "случайно"
        (наклон - вращение вокруг Y, оси не портит). Как только конвейер
        повёрнут по горизонтали (turn_deg != 0), реальная "ширина" ленты
        уже не совпадает с мировым Y - ролик крутился бы вокруг неправильной
        оси. Теперь тело ролика получает euler="0 0 turn_deg", ось шарнира
        (заданная в ЛОКАЛЬНЫХ координатах тела) поворачивается вместе с ним.
        """
        z = self.belt_top_z_local(conv)
        p_start = self.local_to_world(0.0, 0.0, z, conv=conv)
        p_end = self.local_to_world(conv["length"], 0.0, z, conv=conv)
        r = conv["roller_radius"]
        turn = conv.get("turn_deg", 0.0)
        parts = []
        for suffix, p in (("roller_start", p_start), ("roller_end", p_end)):
            name = f"{conv_name}_{suffix}"
            parts.append(f"""
    <body name="{name}" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" euler="0 0 {turn}">
      <joint name="{name}_hinge" type="hinge" axis="0 1 0" damping="0.02"/>
      <geom type="cylinder" size="{r:.4f} {conv["width"] / 2:.4f}" euler="90 0 0"
            material="roller_mat" mass="0.5"/>
    </body>""")
        return "".join(parts)

    def _belt(self, conv: dict, conv_name: str) -> str:
        center = self.local_to_world(conv["length"] / 2, 0.0, self.belt_top_z_local(conv), conv=conv)
        turn = conv.get("turn_deg", 0.0)
        return f"""
    <body name="{conv_name}_belt" pos="{center[0]:.4f} {center[1]:.4f} {center[2]:.4f}" euler="0 {conv["incline_deg"]} {turn}">
      <geom name="{conv_name}_belt_geom" type="box"
            size="{conv["length"] / 2:.4f} {conv["width"] / 2:.4f} {conv["belt_thickness"] / 2:.4f}"
            friction="{self.cfg.belt_friction[0]} {self.cfg.belt_friction[1]} {self.cfg.belt_friction[2]}"
            material="belt_mat"/>
    </body>"""

    def _side_rails(self, conv: dict, conv_name: str) -> str:
        """Бортики по краям ленты на всю длину + невидимая высокая стенка-ограничитель снаружи."""
        if not conv.get("enable_rails", False):
            return ""
        turn = conv.get("turn_deg", 0.0)
        parts = []
        for side, sign in (("left", 1.0), ("right", -1.0)):
            v = sign * (conv["width"] / 2 + conv["rail_thickness"] / 2)
            w = self.belt_top_z_local(conv) + conv["rail_height"] / 2
            center = self.local_to_world(conv["length"] / 2, v, w, conv=conv)
            parts.append(f"""
    <body name="{conv_name}_rail_{side}" pos="{center[0]:.4f} {center[1]:.4f} {center[2]:.4f}" euler="0 {conv["incline_deg"]} {turn}">
      <geom type="box" size="{conv["length"] / 2:.4f} {conv["rail_thickness"] / 2:.4f} {conv["rail_height"] / 2:.4f}"
            material="rail_mat"/>
    </body>""")
            if conv["name"] == "main_conv":
                wall_v = sign * (conv["width"] / 2 + conv["rail_thickness"] / 2)
                w_wall = self.belt_top_z_local(conv) + conv["rail_height"] / 2 + conv["rail_height"]
                center_wall = self.local_to_world(conv["length"] / 2, wall_v, w_wall, conv=conv)
                parts.append(f"""
        <body name="{conv_name}_rail_{side}_invisible" pos="{center_wall[0]:.4f} {center_wall[1]:.4f} {center_wall[2]:.4f}" euler="0 {conv["incline_deg"]} {turn}">
            <geom type="box" size="{conv["length"] / 2:.4f} {conv["rail_thickness"] / 2:.4f} {0.40:.4f}"
                rgba="0 0 0 0" contype="1" conaffinity="1" />
        </body>""")
        return "".join(parts)

    def _dividers_xml(self, conv: dict, conv_name: str) -> str:
        z = self.belt_top_z_local(conv) + conv["divider_height"] / 2
        turn = conv.get("turn_deg", 0.0)
        parts = []
        for d in self.dividers_for(conv_name):
            p = self.local_to_world(d.u0, 0.0, z, conv=conv)
            parts.append(f"""
    <body name="{d.name}" mocap="true" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" euler="0 {conv["incline_deg"]} {turn}">
      <geom type="box" size="{conv["divider_thickness"] / 2:.4f} {conv["width"] / 2:.4f} {conv["divider_height"] / 2:.4f}"
            material="belt_mat"/>
    </body>""")
        return "".join(parts)
    
    def _sorting_bins(self, conv: dict, conv_name: str) -> str:
        """
        Два лотка для сортировки: левый (круглые) и правый (не-круглые).
        Расположены в конце ленты, за точкой сброса.
        """
        sort_u = conv["length"] + 0.2 # точка сброса
        bin_z = 0.05                    # пол бина на высоте 5 см
        bin_w = 0.4                     # ширина бина
        bin_d = 0.6                     # глубина бина
        bin_h = 0.10                    # высота стенок
        wall_t = 0.01                   # толщина стенок

        parts = []
        for side, sign, label in (("left", 1.0, "round"), ("right", -1.0, "notround")):
            # Центр бина: смещён в сторону от конвейера
            v_offset = sign * (conv["width"] / 2 + bin_w / 2 + 0.15)
            center = self.local_to_world(sort_u, v_offset, bin_z, conv=conv)

            # Пол бина
            parts.append(f"""
    <body name="{conv_name}_bin_{label}" pos="{center[0]:.4f} {center[1]:.4f} {center[2]:.4f}" euler="0 {conv.get('incline_deg',0)} {conv.get('turn_deg',0)}">
      <geom type="box" size="{bin_d/2:.4f} {bin_w/2:.4f} {0.005:.4f}" rgba="0.2 0.2 0.25 1"/>
      <!-- Стенки бина -->
      <geom type="box" size="{bin_d/2:.4f} {wall_t/2:.4f} {bin_h/2:.4f}" pos="0 {bin_w/2+wall_t/2:.4f} {bin_h/2:.4f}" rgba="0.25 0.25 0.3 1"/>
      <geom type="box" size="{bin_d/2:.4f} {wall_t/2:.4f} {bin_h/2:.4f}" pos="0 {-bin_w/2-wall_t/2:.4f} {bin_h/2:.4f}" rgba="0.25 0.25 0.3 1"/>
      <geom type="box" size="{wall_t/2:.4f} {bin_w/2:.4f} {bin_h/2:.4f}" pos="{bin_d/2+wall_t/2:.4f} 0 {bin_h/2:.4f}" rgba="0.25 0.25 0.3 1"/>
      <geom type="box" size="{wall_t/2:.4f} {bin_w/2:.4f} {bin_h/2:.4f}" pos="{-bin_d/2-wall_t/2:.4f} 0 {bin_h/2:.4f}" rgba="0.25 0.25 0.3 1"/>
    </body>""")
        return "".join(parts)

    def crate_conveyers(self) -> str:
        all_conv: List[str] = []
        for conv, conv_name in zip(self.conveyers_configs, self._conv_names):
            conv_parts = [
                self._legs(conv, conv_name),
                self._rollers(conv, conv_name),
                self._belt(conv, conv_name),
                self._side_rails(conv, conv_name),
                self._dividers_xml(conv, conv_name),
            ]
            all_conv.append("\n".join(conv_parts))
        return "".join(all_conv)

    @staticmethod
    def _box_diag_inertia(mass: float, dims_m: Tuple[float, float, float]) -> Tuple[float, float, float]:
        lx, ly, lz = dims_m
        ixx = mass * (ly ** 2 + lz ** 2) / 12.0
        iyy = mass * (lx ** 2 + lz ** 2) / 12.0
        izz = mass * (lx ** 2 + ly ** 2) / 12.0
        return ixx, iyy, izz

    def _stl_bodies(self) -> str:
        cfg = self.cfg
        if not self._stl_objects:
            return ""
        main_conv = cfg.conveyers_configs[0]

        n_primitive_rows = (cfg.n_objects + 2) // 3
        u_cursor = getattr(self, "_primitive_end_u", cfg.spawn_margin) + cfg.spawn_gap

        parts = []
        for spec in self._stl_objects:
            if spec.dims_mm is not None:
                length_m, width_m, height_m = (d / 1000.0 for d in spec.dims_mm)
            else:
                length_m = width_m = height_m = cfg.object_size * 2

            extra_gap = cfg.spawn_gap * (1.3 if spec.is_round_hint else 1.0)

            u = u_cursor + length_m / 2
            half = length_m / 2
            for d in self.dividers_for(self._conv_names[0]):
                if abs(d.u0 - u) < half + main_conv["divider_thickness"] + extra_gap:
                    u = d.u0 + half + main_conv["divider_thickness"] + extra_gap
            u_cursor = u + half + extra_gap

            v = 0.0
            z = self.belt_top_z_local(main_conv) + height_m / 2 + 0.01

            p = cfg.object_container
            rgba_str = f"{spec.rgba[0]} {spec.rgba[1]} {spec.rgba[2]} {spec.rgba[3]}"
            self._objects_meta.append({"name": spec.name, "class": "stl"})

            if spec.dims_mm is not None:
                ixx, iyy, izz = self._box_diag_inertia(spec.mass, (length_m, width_m, height_m))
                inertial = (f'<inertial pos="0 0 0" mass="{spec.mass}" '
                            f'diaginertia="{ixx:.8f} {iyy:.8f} {izz:.8f}"/>')
            else:
                inertial = ""

            visual_rgba = (f"{spec.rgba[0]} {spec.rgba[1]} {spec.rgba[2]} 0.35"
                           if cfg.debug_show_collision_geoms else rgba_str)
            visual_geom = (f'<geom type="mesh" mesh="{spec.name}_visual" rgba="{visual_rgba}" '
                            f'contype="0" conaffinity="0"')
            if spec.dims_mm is None:
                visual_geom += f' mass="{spec.mass}"'
            visual_geom += "/>"

            n_parts = len(self._collision_parts.get(spec.name, [spec.path]))
            collision_mass_attr = "" if spec.dims_mm is not None else f' mass="{max(spec.mass / n_parts, 1e-4)}"'
            collision_rgba = "1 0 0 0.4" if cfg.debug_show_collision_geoms else "0 0 0 0"
            collision_geoms = "\n      ".join(
                f'<geom type="mesh" mesh="{spec.name}_col{i}" rgba="{collision_rgba}"{collision_mass_attr}/>'
                for i in range(n_parts)
            )

            parts.append(f"""
    <body name="{spec.name}" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" euler="{self._random_tilt_euler()}">
      <joint type="free" damping="{cfg.object_angular_damping}"/>
      {inertial}
      {visual_geom}
      {collision_geoms}
    </body>""")

        return "".join(parts)

    def _actuators(self) -> str:
        lines = ["\n  <actuator>"]
        for conv_name in self._conv_names:
            lines.append(f"""
    <velocity name="{conv_name}_roller_start_act" joint="{conv_name}_roller_start_hinge" kv="20" ctrlrange="-50 50"/>
    <velocity name="{conv_name}_roller_end_act" joint="{conv_name}_roller_end_hinge" kv="20" ctrlrange="-50 50"/>""")
        lines.append("\n  </actuator>")
        return "".join(lines)

    @property
    def objects_meta(self) -> List[dict]:
        return list(self._objects_meta)