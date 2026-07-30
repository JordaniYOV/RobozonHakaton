"""
Динамический спавнер объектов на конвейер.

Объекты создаются в XML в точке-резервуаре (под полом),
а затем телепортируются на начало ленты с заданным интервалом.
"""
import numpy as np
import mujoco


class ObjectSpawner:
    """Телепортирует объекты на конвейер с интервалом."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        object_names: list,
        spawn_pos: tuple,
        interval: float = 2.5,
    ):
        self.model = model
        self.data = data
        self.object_names = object_names
        self.spawn_pos = np.array(spawn_pos, dtype=float)
        self.interval = interval

        self._next_idx = 0
        self._last_spawn_time = -interval

        self._body_ids = []
        self._qpos_adrs = []
        self._dof_adrs = []

        for name in object_names:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid < 0:
                raise ValueError(f"Body '{name}' не найден в модели!")

            jnt_adr = model.body_jntadr[bid]
            if jnt_adr < 0:
                raise ValueError(f"Body '{name}' не имеет joint (нужен freejoint)!")

            jnt_type = model.jnt_type[jnt_adr]
            if jnt_type != mujoco.mjtJoint.mjJNT_FREE:
                raise ValueError(f"Body '{name}' joint не freejoint (тип={jnt_type})!")

            self._body_ids.append(bid)
            self._qpos_adrs.append(model.jnt_qposadr[jnt_adr])
            self._dof_adrs.append(model.jnt_dofadr[jnt_adr])

    def step(self, sim_time: float):
        """
        Вызывать каждый кадр ПЕРЕД mj_step().
        Возвращает имя заспавненного объекта или None.
        """
        if self._next_idx >= len(self.object_names):
            return None

        if sim_time - self._last_spawn_time >= self.interval:
            name = self.object_names[self._next_idx]
            qadr = self._qpos_adrs[self._next_idx]
            dadr = self._dof_adrs[self._next_idx]

            # Позиция (3 скаляра)
            self.data.qpos[qadr:qadr + 3] = self.spawn_pos
            # Кватернион ориентации: w=1, x=y=z=0 (нет поворота)
            self.data.qpos[qadr + 3:qadr + 7] = [1.0, 0.0, 0.0, 0.0]

            # Обнуляем линейную и угловую скорость (6 DOF)
            self.data.qvel[dadr:dadr + 6] = 0.0

            self._last_spawn_time = sim_time
            self._next_idx += 1
            return name

        return None

    def reset(self):
        """Сброс — можно начать спавн заново."""
        self._next_idx = 0
        self._last_spawn_time = -self.interval