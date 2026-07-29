"""
Генератор MJCF-XML для конвейера.

Архитектура:
  - Лента (belt) — box geom, рабочая поверхность. Объекты лежат на ней.
  - Ролики — цилиндры под лентой, вращаются (визуал), contype=0.
  - Рама, бортики, перегородки — статичные geoms.
"""
from typing import Dict, List
from config.conveyor_conf import ConveyorConfig


class ConveyorBuilder:
    """Строит XML-куски для одного конвейера."""

    def __init__(self, config: ConveyorConfig):
        self.cfg = config
        self.actuator_names: List[str] = []
        self.belt_geom_name: str = ""
        self.base_body_name: str = ""

    def build(self) -> Dict[str, str]:
        cfg = self.cfg
        self.actuator_names.clear()

        w = []   # worldbody
        a = []   # actuator

        self.base_body_name = f"{cfg.name}_base"
        pos = f"{cfg.position[0]} {cfg.position[1]} {cfg.position[2]}"
        euler = f"{cfg.euler[0]} {cfg.euler[1]} {cfg.euler[2]}"
        w.append(f'  <body name="{self.base_body_name}" pos="{pos}" euler="{euler}">')

        # --- РАМА ---
        self._build_frame(w)

        # --- ЛЕНТА (рабочая поверхность) ---
        self._build_belt(w)

        # --- РОЛИКИ (визуал под лентой) ---
        self._build_rollers(w, a)

        # --- БОРТИКИ ---
        if cfg.side_walls:
            self._build_side_walls(w)

        # --- ПЕРЕГОРОДКИ ---
        if cfg.dividers and cfg.divider_count > 0:
            self._build_dividers(w)

        w.append(f'  </body>')

        return {
            "worldbody": "\n".join(w),
            "actuator": "\n".join(a),
        }

    def _build_frame(self, w: List[str]):
        cfg = self.cfg
        ft = cfg.frame_thickness
        fh = cfg.frame_height
        L = cfg.length
        W = cfg.width
        r = cfg.roller_radius
        bt = cfg.belt_thickness

        # Боковые балки (вдоль X)
        side_y = W / 2 + ft / 2
        beam_sz = f"{L / 2} {ft / 2} {ft / 2}"
        w.append(f'    <geom type="box" size="{beam_sz}" pos="0  {side_y} {fh}" rgba="{self._rgba(cfg.frame_rgba)}"/>')
        w.append(f'    <geom type="box" size="{beam_sz}" pos="0 -{side_y} {fh}" rgba="{self._rgba(cfg.frame_rgba)}"/>')

        # Поперечные балки
        cross_sz = f"{ft / 2} {W / 2 + ft} {ft / 2}"
        end_x = L / 2 - ft
        w.append(f'    <geom type="box" size="{cross_sz}" pos="-{end_x} 0 {fh}" rgba="{self._rgba(cfg.frame_rgba)}"/>')
        w.append(f'    <geom type="box" size="{cross_sz}" pos=" {end_x} 0 {fh}" rgba="{self._rgba(cfg.frame_rgba)}"/>')

        # Ножки
        leg_h = fh - r - bt
        if leg_h > 0.05:
            lw = cfg.leg_width
            ls = f"{lw / 2} {lw / 2} {leg_h / 2}"
            lz = leg_h / 2
            lx = L / 2 - lw
            ly = W / 2 - lw
            w.append(f'    <geom type="box" size="{ls}" pos=" {lx}  {ly} {lz}" rgba="{self._rgba(cfg.frame_rgba)}"/>')
            w.append(f'    <geom type="box" size="{ls}" pos=" {lx} -{ly} {lz}" rgba="{self._rgba(cfg.frame_rgba)}"/>')
            w.append(f'    <geom type="box" size="{ls}" pos="-{lx}  {ly} {lz}" rgba="{self._rgba(cfg.frame_rgba)}"/>')
            w.append(f'    <geom type="box" size="{ls}" pos="-{lx} -{ly} {lz}" rgba="{self._rgba(cfg.frame_rgba)}"/>')
            if cfg.leg_count_x >= 3 and L > 2.0:
                mx = 0.0
                w.append(f'    <geom type="box" size="{ls}" pos=" {mx}  {ly} {lz}" rgba="{self._rgba(cfg.frame_rgba)}"/>')
                w.append(f'    <geom type="box" size="{ls}" pos=" {mx} -{ly} {lz}" rgba="{self._rgba(cfg.frame_rgba)}"/>')

    def _build_belt(self, w: List[str]):
        cfg = self.cfg
        L = cfg.length
        W = cfg.width
        fh = cfg.frame_height
        r = cfg.roller_radius
        bt = cfg.belt_thickness

        self.belt_geom_name = f"{cfg.name}_belt"
        belt_z = fh + r + bt / 2 + 0.002  # чуть выше роликов
        belt_sz = f"{L / 2} {W / 2} {bt / 2}"

        # solref/solimp для стабильных контактов
        solref = f"{cfg.solref[0]} {cfg.solref[1]}"
        solimp = f"{cfg.solimp[0]} {cfg.solimp[1]} {cfg.solimp[2]} {cfg.solimp[3]} {cfg.solimp[4]}"
        fric = f"{cfg.belt_friction[0]} {cfg.belt_friction[1]} {cfg.belt_friction[2]}"

        surfvel_attr = ""
        if cfg.use_surfacevel:
            # surfacevel в локальных координатах geom (вдоль X ленты)
            surfvel_attr = f' surfacevel="{cfg.belt_speed} 0 0"'

        w.append(
            f'    <geom name="{self.belt_geom_name}" type="box" size="{belt_sz}" '
            f'pos="0 0 {belt_z}" rgba="{self._rgba(cfg.belt_rgba)}" '
            f'friction="{fric}" solref="{solref}" solimp="{solimp}"'
            f'{surfvel_attr}/>'
        )

    def _build_rollers(self, w: List[str], a: List[str]):
        cfg = self.cfg
        n = cfg.roller_count
        L = cfg.length
        W = cfg.width
        r = cfg.roller_radius
        fh = cfg.frame_height

        roller_half_len = (W - 0.02) / 2
        spacing = L / n
        start_x = -L / 2 + spacing / 2

        for i in range(n):
            x = start_x + i * spacing
            rname = f"{cfg.name}_roller_{i}"
            jname = f"{rname}_joint"
            aname = f"{rname}_act"
            self.actuator_names.append(aname)

            # Ролик — визуал, contype=0 conaffinity=0, чтобы не мешать объектам
            w.append(f'    <body name="{rname}" pos="{x} 0 {fh}">')
            w.append(f'      <joint name="{jname}" type="hinge" axis="0 1 0" pos="0 0 0" damping="0.01"/>')
            w.append(
                f'      <geom type="cylinder" size="{r} {roller_half_len}" quat="0.7071 0.7071 0 0" '
                f'rgba="0.5 0.5 0.5 1" contype="0" conaffinity="0"/>'
            )
            w.append(f'    </body>')

            a.append(
                f'    <velocity name="{aname}" joint="{jname}" kv="100" '
                f'ctrlrange="{-abs(cfg.roller_speed)} {abs(cfg.roller_speed)}"/>'
            )

    def _build_side_walls(self, w: List[str]):
        cfg = self.cfg
        L = cfg.length
        W = cfg.width
        fh = cfg.frame_height
        r = cfg.roller_radius
        bt = cfg.belt_thickness
        h = cfg.side_wall_height
        t = cfg.side_wall_thickness

        wall_y = W / 2 + t / 2
        wall_sz = f"{L / 2} {t / 2} {h / 2}"
        wall_z = fh + r + bt + h / 2

        w.append(f'    <geom type="box" size="{wall_sz}" pos="0  {wall_y} {wall_z}" rgba="{self._rgba(cfg.wall_rgba)}"/>')
        w.append(f'    <geom type="box" size="{wall_sz}" pos="0 -{wall_y} {wall_z}" rgba="{self._rgba(cfg.wall_rgba)}"/>')

    def _build_dividers(self, w: List[str]):
        cfg = self.cfg
        L = cfg.length
        W = cfg.width
        fh = cfg.frame_height
        r = cfg.roller_radius
        bt = cfg.belt_thickness
        h = cfg.divider_height
        t = cfg.divider_thickness

        n = cfg.divider_count
        spacing = L / (n + 1)
        half_y = W / 2 - cfg.side_wall_thickness - 0.01 if cfg.side_walls else W / 2 - 0.01
        sz = f"{t / 2} {half_y} {h / 2}"
        z = fh + r + bt + h / 2

        for i in range(n):
            x = -L / 2 + spacing * (i + 1)
            w.append(f'    <geom type="box" size="{sz}" pos="{x} 0 {z}" rgba="{self._rgba(cfg.wall_rgba)}"/>')

    @staticmethod
    def _rgba(rgba) -> str:
        return f"{rgba[0]} {rgba[1]} {rgba[2]} {rgba[3]}"