"""
pipeline/sort_controller.py

Сортировка объектов: круглые сечения — влево, остальные — вправо.
ИСПРАВЛЕНИЕ: вместо сил — телепортация qpos в бин.
"""
import numpy as np
import mujoco


class SortController:
    def __init__(
        self,
        model: mujoco.MjModel,
        builder,
        sort_u: float = 2.2,
    ):
        self.model = model
        self.builder = builder
        self.sort_u = sort_u

        self.object_body_ids = [
            b for b in range(model.nbody)
            if model.body_jntadr[b] >= 0
            and model.jnt_type[model.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE
        ]

        # body_id -> qpos_adr, dof_adr
        self._qpos_adrs = {}
        self._dof_adrs = {}
        for b in self.object_body_ids:
            jnt_adr = model.body_jntadr[b]
            self._qpos_adrs[b] = model.jnt_qposadr[jnt_adr]
            self._dof_adrs[b] = model.jnt_dofadr[jnt_adr]

        self._name_to_id: dict[str, int] = {}
        for b in self.object_body_ids:
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)
            if name:
                self._name_to_id[name] = b

        self.verdicts: dict[int, bool] = {}   # body_id -> is_round
        self._sorted: set[int] = set()        # уже отсортированные

        # Позиции бинов в мировых координатах
        # Левый бин (круглые): v = +1.5 м от центра ленты
        # Правый бин (не-круглые): v = -1.5 м
        self.bin_left = self.builder.local_to_world(sort_u, 0.5, 0.5)
        self.bin_right = self.builder.local_to_world(sort_u, -0.5, 0.5)

    def record_verdict(self, body_name: str, is_round: bool):
        """Запомнить вердикт детектора."""
        bid = self._name_to_id.get(body_name)
        if bid is not None:
            self.verdicts[bid] = is_round

    def step(self, data: mujoco.MjData):
        """Телепортирует объект в бин, когда он доезжает до sort_u."""
        for body_id in self.object_body_ids:
            if body_id in self._sorted:
                continue

            pos = data.xpos[body_id]
            u, v, w = self.builder.world_to_local(pos)

            # Объект доехал до точки сброса
            if u >= self.sort_u:
                is_round = self.verdicts.get(body_id, False)
                target = self.bin_left if is_round else self.bin_right

                qadr = self._qpos_adrs[body_id]
                dadr = self._dof_adrs[body_id]

                # Телепортируем в бин
                data.qpos[qadr:qadr + 3] = target
                # Обнуляем ориентацию (лежит плашмя)
                data.qpos[qadr + 3:qadr + 7] = [1.0, 0.0, 0.0, 0.0]
                # Обнуляем скорость
                data.qvel[dadr:dadr + 6] = 0.0

                self._sorted.add(body_id)
                label = "LEFT/round" if is_round else "RIGHT/not round"
                print(f"[SORT] Объект {body_id} телепортирован -> {label}")