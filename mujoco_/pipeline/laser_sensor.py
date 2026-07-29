"""
Лазерный датчик (ray-casting) для MuJoCo.

Использует mj_ray и рисует луч в окне viewer.
Добавьте в XML site-ы для позиционирования:
    <site name="laser_1" pos="0 0 1" euler="0 0 0" size="0.01"/>
"""
import numpy as np
import mujoco


class LaserSensor:
    """
    Лазерный датчик на базе mj_ray.

    Parameters
    ----------
    model, data : объекты MuJoCo
    site_name : str
        Имя <site> в XML.
    max_range : float
        Максимальная дистанция луча (м).
    color_hit : tuple
        Цвет при обнаружении (RGBA).
    color_miss : tuple
        Цвет при отсутствии объекта.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        site_name: str,
        max_range: float = 3.0,
        color_hit=(1.0, 0.0, 0.0, 1.0),
        color_miss=(0.0, 1.0, 0.0, 0.4),
    ):
        self.model = model
        self.data = data
        self.max_range = max_range
        self.color_hit = np.array(color_hit, dtype=np.float32)
        self.color_miss = np.array(color_miss, dtype=np.float32)

        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if self.site_id < 0:
            raise ValueError(f"Site '{site_name}' не найден в модели!")

        self.hit_dist = max_range
        self.hit_pos = np.zeros(3)

    def read(self) -> float:
        """Выпускает луч и возвращает расстояние до ближайшего geom."""
        p = self.data.site_xpos[self.site_id]
        mat = self.data.site_xmat[self.site_id].reshape(3, 3)
        direction = mat @ np.array([1.0, 0.0, 0.0])

        geomgroup = np.ones(6, dtype=np.uint8)
        bodyexclude = np.array([], dtype=np.int32)
        hit = np.zeros(3)

        dist = mujoco.mj_ray(
            self.model, self.data, p, direction,
            geomgroup, bodyexclude, 1, -1, hit,
        )

        if dist >= 0:
            self.hit_dist = float(dist)
            self.hit_pos[:] = hit
        else:
            self.hit_dist = self.max_range
            self.hit_pos[:] = p + direction * self.max_range

        return self.hit_dist

    def draw(self, viewer):
        """Рисует луч в окне viewer. Вызывайте ПОСЛЕ viewer.sync()."""
        scn = getattr(viewer, "scn", None) or getattr(viewer, "user_scn", None)
        if scn is None or scn.ngeom >= scn.maxgeom:
            return

        p_start = self.data.site_xpos[self.site_id]
        p_end = self.hit_pos
        color = self.color_hit if self.hit_dist < self.max_range else self.color_miss

        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            g, mujoco.mjtGeom.mjGEOM_LINE,
            np.zeros(3), np.zeros(3), np.zeros(9), color,
        )
        mujoco.mjv_makeConnector(
            g, mujoco.mjtGeom.mjGEOM_LINE, 3.0,
            p_start[0], p_start[1], p_start[2],
            p_end[0], p_end[1], p_end[2],
        )
        scn.ngeom += 1