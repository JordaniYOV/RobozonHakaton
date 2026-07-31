"""
Сканирующая рамка с камерами и лазерами для сбора датасета YOLO.

ВАЖНО: <camera> элементы вставляются в <worldbody>, НЕ в <sensor>!

Интеграция в main.py:
    from pipeline.scanning_frame import ScanningFrameBuilder, ScanningFrame

    frame = ScanningFrameBuilder(position=(0,0,1.0))
    parts = frame.build_xml()

    # В XML:
    <worldbody>
      ...
      {parts["frame_body"]}      # рамка + сайты
      {parts["cameras"]}         # <camera> элементы!
      ...
    </worldbody>

    # НЕ НУЖНО больше <sensor> для камер
"""
import numpy as np
import mujoco
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class FrameCameraConfig:
    name: str
    pos: Tuple[float, float, float]
    euler: Tuple[float, float, float]
    fovy: float = 60.0
    resolution: Tuple[int, int] = (640, 480)
    active: bool = True


@dataclass
class FrameLaserConfig:
    name: str
    origin: Tuple[float, float, float]
    end: Tuple[float, float, float]
    color: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.9)
    thickness: float = 3.0
    active: bool = True


class ScanningFrameBuilder:
    """Генератор XML для сканирующей рамки."""

    def __init__(
        self,
        position: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        width: float = 0.7,
        height: float = 0.8,
        depth: float = 0.7,
        tube_size: float = 0.02,
    ):
        self.position = position
        self.width = width
        self.height = height
        self.depth = depth
        self.tube = tube_size

        self.cameras: List[FrameCameraConfig] = [
            FrameCameraConfig(
                name="cam_front",
                pos=(position[0] + 0.5, position[1], position[2] + height * 0.6),
                euler=(0.0, -15.0, -90.0),
                fovy=55.0,
            ),
            FrameCameraConfig(
                name="cam_side",
                pos=(position[0], position[1] + 0.5, position[2] + height * 0.6),
                euler=(0.0, -15.0, 180.0),
                fovy=55.0,
            ),
            FrameCameraConfig(
                name="cam_top",
                pos=(position[0] + 0.3, position[1], position[2] + height + 0.2),
                euler=(-75.0, 0.0, -90.0),
                fovy=60.0,
            ),
        ]

        h_laser = position[2] + height * 0.45
        self.lasers: List[FrameLaserConfig] = [
            FrameLaserConfig(
                name="laser_horizontal",
                origin=(position[0] - width/2, position[1], h_laser),
                end=(position[0] + width/2, position[1], h_laser),
                color=(1.0, 0.05, 0.05, 0.95),
            ),
            FrameLaserConfig(
                name="laser_vertical",
                origin=(position[0], position[1] - depth/2, h_laser - 0.2),
                end=(position[0], position[1] - depth/2, h_laser + 0.2),
                color=(1.0, 0.05, 0.05, 0.95),
            ),
        ]

    def build_xml(self) -> Dict[str, str]:
        """Возвращает dict с XML-кусками."""
        return {
            "frame_body": self._frame_bodies(),   # рамка + сайты (в <worldbody>)
            "cameras": self._camera_xml(),         # <camera> элементы (в <worldbody>!)
        }

    def _frame_bodies(self) -> str:
        p = self.position
        w, h, d = self.width / 2, self.height, self.depth / 2
        t = self.tube
        rgba_frame = "0.35 0.35 0.38 1.0"

        lines = []
        lines.append(f'  <body name="scan_frame" pos="{p[0]} {p[1]} {p[2]}">')

        leg_h = h / 2
        leg_z = leg_h
        for lx, ly in [(-w, -d), (w, -d), (w, d), (-w, d)]:
            lines.append(f'    <geom type="cylinder" size="{t} {leg_h}" pos="{lx} {ly} {leg_z}" rgba="{rgba_frame}"/>')

        beam_len_w = f"{w} {t} {t}"
        beam_len_d = f"{t} {d} {t}"
        top_z = h
        lines.append(f'    <geom type="box" size="{beam_len_w}" pos="0 {-d} {top_z}" rgba="{rgba_frame}"/>')
        lines.append(f'    <geom type="box" size="{beam_len_w}" pos="0 {d} {top_z}" rgba="{rgba_frame}"/>')
        lines.append(f'    <geom type="box" size="{beam_len_d}" pos="{-w} 0 {top_z}" rgba="{rgba_frame}"/>')
        lines.append(f'    <geom type="box" size="{beam_len_d}" pos="{w} 0 {top_z}" rgba="{rgba_frame}"/>')

        for laser in self.lasers:
            o = laser.origin
            lines.append(f'    <site name="{laser.name}_start" pos="{o[0]} {o[1]} {o[2]}" size="0.005" rgba="1 0 0 0.5"/>')

        lines.append('  </body>')
        return "\n".join(lines)

    def _camera_xml(self) -> str:
        """<camera> элементы для вставки в <worldbody>."""
        lines = []
        for cam in self.cameras:
            if not cam.active:
                continue
            pos = f"{cam.pos[0]} {cam.pos[1]} {cam.pos[2]}"
            euler = f"{cam.euler[0]} {cam.euler[1]} {cam.euler[2]}"
            lines.append(f'    <camera name="{cam.name}" pos="{pos}" euler="{euler}" fovy="{cam.fovy}"/>')
        return "\n".join(lines)

    def add_camera(self, cfg: FrameCameraConfig):
        self.cameras.append(cfg)

    def add_laser(self, cfg: FrameLaserConfig):
        self.lasers.append(cfg)


class ScanningFrame:
    """Рантайм: рендерит камеры, рисует лазеры."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, builder: ScanningFrameBuilder):
        self.model = model
        self.data = data
        self.builder = builder
        self._renderers: Dict[str, Optional[mujoco.Renderer]] = {}
        self._warned = False

        self._cam_ids: Dict[str, int] = {}
        for cam in builder.cameras:
            cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam.name)
            if cid >= 0:
                self._cam_ids[cam.name] = cid
            else:
                print(f"[WARN] Камера '{cam.name}' не найдена в модели!")

    def _get_renderer(self, name: str, res: Tuple[int, int]) -> Optional[mujoco.Renderer]:
        if name in self._renderers:
            return self._renderers[name]
        try:
            w, h = res
            r = mujoco.Renderer(self.model, w, h)
            self._renderers[name] = r
            return r
        except ValueError as e:
            if not self._warned:
                print(f"[WARN] Renderer не создан: {e}")
                print("       Добавьте в XML: <visual><global offwidth=\"1280\" offheight=\"960\"/></visual>")
                self._warned = True
            self._renderers[name] = None
            return None

    def capture(self, cam_name: str, depth: bool = False) -> Optional[Dict]:
        if cam_name not in self._cam_ids:
            return None
        cam_cfg = next((c for c in self.builder.cameras if c.name == cam_name), None)
        if cam_cfg is None:
            return None
        renderer = self._get_renderer(cam_name, cam_cfg.resolution)
        if renderer is None:
            return None

        cam_id = self._cam_ids[cam_name]
        renderer.update_scene(self.data, camera=cam_id)

        rgb = renderer.render()
        result = {"rgb": rgb}
        if depth:
            renderer.enable_depth_rendering()
            result["depth"] = renderer.render()
            renderer.disable_depth_rendering()
        return result

    def capture_all(self, depth: bool = False) -> Dict[str, Dict]:
        result = {}
        for cam in self.builder.cameras:
            if cam.active:
                shot = self.capture(cam.name, depth=depth)
                if shot:
                    result[cam.name] = shot
        return result

    def draw_lasers(self, viewer):
        scn = getattr(viewer, "scn", None) or getattr(viewer, "user_scn", None)
        if scn is None:
            return

        for laser in self.builder.lasers:
            if not laser.active:
                continue

            o = np.array(laser.origin, dtype=np.float64)
            e = np.array(laser.end, dtype=np.float64)
            direction = e - o
            length = np.linalg.norm(direction)
            if length < 1e-8:
                continue
            direction = direction / length

            n_steps = max(2, int(length / 0.02))
            geomgroup = np.ones(6, dtype=np.uint8)
            prev_hit = None

            for i in range(n_steps):
                t = i / max(n_steps - 1, 1)
                p = o + t * (e - o)

                # Новый API mj_ray (MuJoCo 3.x)
                dist = mujoco.mj_ray(
                    self.model, self.data,
                    p,                          # pnt: np.ndarray float64 (3,)
                    direction,                  # vec: np.ndarray float64 (3,)
                    geomgroup,                  # geomgroup: np.ndarray uint8 (6,)
                    True,                       # flg_static: bool
                    -1,                         # bodyexclude: int
                    None,                       # geomid: None
                    None,                       # normal: None
                )

                if dist >= 0:
                    hit = p + direction * dist
                    if prev_hit is not None:
                        self._draw_line(scn, prev_hit, hit, laser.color, laser.thickness)
                    prev_hit = hit.copy()
                else:
                    prev_hit = None

    def _draw_line(self, scn, p1, p2, color, thickness):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        c = np.array(color, dtype=np.float32)
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LINE,
                            np.zeros(3), np.zeros(3), np.zeros(9), c)
        from_pt = np.array([p1[0], p1[1], p1[2]], dtype=np.float64)
        to_pt = np.array([p2[0], p2[1], p2[2]], dtype=np.float64)
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, thickness, from_pt, to_pt)
        scn.ngeom += 1

    def is_object_in_frame(self, body_name: str, tol: float = 0.25) -> bool:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            return False
        obj_pos = self.data.xpos[bid]
        frame_center = np.array([
            self.builder.position[0],
            self.builder.position[1],
            self.builder.position[2] + self.builder.height * 0.45,
        ])
        return float(np.linalg.norm(obj_pos - frame_center)) < tol