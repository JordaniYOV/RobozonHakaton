"""
Сканирующая рамка — ТОЛЬКО КАМЕРЫ (без лазеров).

Камеры расставлены так, чтобы при ЛЮБОМ положении объекта на конвейере
можно было определить его сечение через OpenCV.

Расположение:
  - cam_top:    строго сверху (z↓)     → контур сверху (круг/овал/прямоугольник)
  - cam_front:  спереди (x↑)           → профиль сбоку (высота × ширина)
  - cam_side:   сбоку (y↑)             → профиль сбоку (высота × глубина)
  - cam_angled: диагональ 45°           → объёмный вид для проверки перекоса

Интеграция в main.py:
    from pipeline.scanning_frame import ScanningFrameBuilder, ScanningFrame

    frame = ScanningFrameBuilder(position=(0, 0, 1.0))
    parts = frame.build_xml()

    # В XML <worldbody>:
    {parts["frame_body"]}
    {parts["cameras"]}

    # В цикле:
    if frame.is_object_in_frame("box_red"):
        shots = frame.capture_all()
        # shots["cam_top"]["rgb"]    → np.uint8(H, W, 3)
        # shots["cam_front"]["rgb"]  → np.uint8(H, W, 3)
"""
import numpy as np
import mujoco
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class FrameCameraConfig:
    """Камера внутри сканирующей рамки."""
    name: str
    pos: Tuple[float, float, float]       # позиция камеры в мире
    euler: Tuple[float, float, float]   # roll, pitch, yaw (градусы)
    fovy: float = 60.0
    resolution: Tuple[int, int] = (640, 480)
    active: bool = True


class ScanningFrameBuilder:
    """Генератор XML для рамки с 4 камерами."""

    def __init__(
        self,
        position: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        width: float = 0.7,      # ширина рамки (м)
        height: float = 0.8,     # высота рамки (м)
        depth: float = 0.7,      # глубина рамки (м)
        tube_size: float = 0.02,   # толщина труб
    ):
        self.position = position
        self.width = width
        self.height = height
        self.depth = depth
        self.tube = tube_size

        cx, cy, cz = position

        # === 4 КАМЕРЫ для покрытия любого положения объекта ===
        self.cameras: List[FrameCameraConfig] = [
            # 1. СВЕРХУ — главная камера для определения круглости
            FrameCameraConfig(
                name="cam_top",
                pos=(cx, cy, cz + height + 0.2),   # чуть выше рамки
                euler=(0.0, 0.0, 0.0),                  # строго вниз
                fovy=60.0,
                resolution=(640, 640),
            ),

            # 2. СПЕРЕДИ — профиль (высота × ширина)
            FrameCameraConfig(
                name="cam_front",
                pos=(cx + 1.05, cy, 0.45),         # спереди, на уровне объекта
                euler=(90.0, 90.0, 0.0),                 # чуть сверху вниз
                fovy=45.0,
                resolution=(640, 640),
            ),

            # 3. СБОКУ — профиль (высота × глубина), ортогонально front
            FrameCameraConfig(
                name="cam_side",
                pos=(cx, cy + 0.75, 0.45),        # сбоку
                euler=(-90.0, 0.0, 180.0),                # чуть сверху вниз
                fovy=60.0,
                resolution=(640, 640),
            ),

            # 4. ДИАГОНАЛЬ — под 45° для объёмного вида (проверка перекоса)
            FrameCameraConfig(
                name="cam_angled",
                pos=(cx + 0.35, cy - 0.35, 0.55), # диагонально
                euler=(45.0, 45.0, 35.0),                # на объект под углом
                fovy=50.0,
                resolution=(640, 640),
            ),
        ]

    def build_xml(self) -> Dict[str, str]:
        """Возвращает XML-куски для вставки в MJCF."""
        return {
            "frame_body": self._frame_bodies(),
            "cameras": self._camera_xml(),
        }

    def _frame_bodies(self) -> str:
        """Рамка из труб."""
        p = self.position
        w, h, d = self.width / 2, self.height, self.depth / 2
        t = self.tube
        # rgba = "0.35 0.35 0.38 1.0"
        rgba = "0 0 0 0"

        lines = []
        lines.append(f'  <body name="scan_frame" pos="{p[0]} {p[1]} {p[2]}">')

        # 4 стойки
        leg_h = h / 2
        for lx, ly in [(-w, -d), (w, -d), (w, d), (-w, d)]:
            lines.append(f'    <geom type="cylinder" size="{t} {leg_h}" pos="{lx} {ly} {leg_h}" rgba="{rgba}"/>')

        # Верхние перекладины
        top_z = h
        lines.append(f'    <geom type="box" size="{w} {t} {t}" pos="0 {-d} {top_z}" rgba="{rgba}"/>')
        lines.append(f'    <geom type="box" size="{w} {t} {t}" pos="0 {d} {top_z}" rgba="{rgba}"/>')
        lines.append(f'    <geom type="box" size="{t} {d} {t}" pos="{-w} 0 {top_z}" rgba="{rgba}"/>')
        lines.append(f'    <geom type="box" size="{t} {d} {t}" pos="{w} 0 {top_z}" rgba="{rgba}"/>')

        lines.append(f'    <geom type="box" size="0.01 0.25 0.25" pos="1.6 0.0 0.5" rgba="{rgba}"/>')

        lines.append('  </body>')
        return "\n".join(lines)

    def _camera_xml(self) -> str:
        """<camera> элементы для <worldbody>."""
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


class ScanningFrame:
    """Рантайм: рендерит камеры, проверяет зону объекта."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, builder: ScanningFrameBuilder):
        self.model = model
        self.data = data
        self.builder = builder
        self._renderers: Dict[str, Optional[mujoco.Renderer]] = {}
        self._warned = False

        # Проверяем камеры в модели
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

    # ------------------------------------------------------------------ #
    #  Камеры
    # ------------------------------------------------------------------ #
    def capture(self, cam_name: str, depth: bool = False) -> Optional[Dict]:
        """
        Делает снимок с камеры.
        Возвращает {"rgb": np.uint8(H,W,3)} или None.
        """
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
        """Снимает со всех активных камер."""
        result = {}
        for cam in self.builder.cameras:
            if cam.active:
                shot = self.capture(cam.name, depth=depth)
                if shot:
                    result[cam.name] = shot
        return result

    # ------------------------------------------------------------------ #
    #  Утилиты
    # ------------------------------------------------------------------ #
    def is_object_in_frame(self, body_name: str, tol: float = 0.30) -> bool:
        """
        Проверяет, находится ли центр тела в зоне рамки.
        tol=0.30 м (по умолчанию) — зона чуть больше рамки.
        """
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

    def get_object_bbox_3d(self, body_name: str) -> Optional[Tuple[float, float, float]]:
        """
        Возвращает примерные габариты объекта (dx, dy, dz) в метрах.
        Берёт из первого geom тела.
        """
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            return None

        g_start = self.model.body_geomadr[bid]
        g_num = self.model.body_geomnum[bid]
        if g_num == 0:
            return None

        # Берём максимальный размер среди всех geom тела
        max_size = 0.0
        for i in range(g_num):
            size = self.model.geom_size[g_start + i]
            max_size = max(max_size, float(np.max(size)))

        # Для box: size = half-size, для sphere: size = radius
        gtype = self.model.geom_type[g_start]
        if gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
            return (max_size * 2, max_size * 2, max_size * 2)
        elif gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
            return (max_size * 2, max_size * 2, max_size * 4)
        else:
            return (max_size * 2, max_size * 2, max_size * 2)

    def get_camera_intrinsics(self, cam_name: str):
        """
        Возвращает фокусное расстояние (fx, fy) и центр (cx, cy) для OpenCV.
        """
        cam_cfg = next((c for c in self.builder.cameras if c.name == cam_name), None)
        if cam_cfg is None:
            return None

        w, h = cam_cfg.resolution
        fovy = cam_cfg.fovy
        fy = h / (2.0 * np.tan(np.radians(fovy) / 2.0))
        fx = fy  # квадратные пиксели
        cx, cy = w / 2.0, h / 2.0

        return {
            "fx": fx, "fy": fy,
            "cx": cx, "cy": cy,
            "width": w, "height": h,
            "fovy": fovy,
        }