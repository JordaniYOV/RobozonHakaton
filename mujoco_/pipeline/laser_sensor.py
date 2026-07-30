"""
Симуляция лазерного (фотоэлектрического) датчика на конвейере.

Работает через raycasting (mujoco.mj_ray): луч летит от эмиттера к
приёмнику поперёк ленты. Если по пути луч встречает геометрию раньше,
чем долетает до приёмника — значит объект перекрыл луч, ровно как
на настоящем optical/through-beam датчике на конвейерной линии.
"""
from dataclasses import dataclass
from typing import Optional, Set

import numpy as np
import mujoco


@dataclass
class LaserEvent:
    time: float
    body_name: str
    geom_id: int
    hit_point: np.ndarray


class LaserSensor:
    def __init__(self, model, cfg, belt_geom_id: Optional[int] = None,
                 ignore_geom_ids: Optional[Set[int]] = None):
        self.model = model
        self.cfg = cfg

        half_beam = cfg.belt_width / 2 + cfg.laser_margin
        self.emitter = np.array([cfg.laser_x, -half_beam, cfg.laser_z], dtype=np.float64)
        self.receiver = np.array([cfg.laser_x, half_beam, cfg.laser_z], dtype=np.float64)

        beam_vec = self.receiver - self.emitter
        self.beam_length = float(np.linalg.norm(beam_vec))
        self.beam_dir = beam_vec / self.beam_length

        # геометрию самой ленты/рамы игнорируем — нас интересуют только объекты
        self.ignore_geom_ids: Set[int] = set(ignore_geom_ids or [])
        if belt_geom_id is not None:
            self.ignore_geom_ids.add(belt_geom_id)

        self._prev_broken = False

    def check(self, data, sim_time: float) -> Optional[LaserEvent]:
        """Возвращает LaserEvent только в момент, когда луч только что
        перекрылся (событие фронта — как настоящий датчик, не спамит
        каждый физический шаг). Если луч уже был перекрыт — вернёт None,
        пока объект не проедет и датчик не освободится."""
        geomid = np.zeros(1, dtype=np.int32)
        dist = mujoco.mj_ray(
            self.model, data,
            self.emitter, self.beam_dir,
            None,   # geomgroup — учитывать все группы
            1,      # flg_static — включать статическую геометрию
            -1,     # bodyexclude — никого не исключаем
            geomid,
        )

        broken = (
            dist >= 0
            and dist < self.beam_length - 1e-4
            and int(geomid[0]) not in self.ignore_geom_ids
        )

        event = None
        if broken and not self._prev_broken:
            gid = int(geomid[0])
            body_id = self.model.geom_bodyid[gid]
            body_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id)
            hit_point = self.emitter + self.beam_dir * dist
            event = LaserEvent(sim_time, body_name or f"geom_{gid}", gid, hit_point)

        self._prev_broken = broken
        return event

    @property
    def is_broken(self) -> bool:
        return self._prev_broken