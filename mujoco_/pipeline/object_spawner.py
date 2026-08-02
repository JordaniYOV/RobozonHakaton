"""
Динамический спавнер объектов на конвейер.
ИСПРАВЛЕНИЕ: высота спавна теперь считается через geom_aabb (истинное дно),
а не geom_rbound. Это исключает спавн внутри ленты.
"""
import numpy as np
import mujoco


class ObjectSpawner:
    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        object_names: list,
        belt_top_z: float,
        spawn_xy: tuple = (0.35, 0.0),
        drop_height: float = 0.05,
        interval: float = 0.7,
    ):
        self.model = model
        self.data = data
        self.object_names = object_names
        self.belt_top_z = belt_top_z
        self.spawn_xy = np.array(spawn_xy, dtype=float)
        self.drop_height = drop_height
        self.interval = interval

        self._next_idx = 0
        self._last_spawn_time = -interval

        self._body_ids = []
        self._qpos_adrs = []
        self._dof_adrs = []
        self._bottom_offsets = []   # ИСПРАВЛЕНИЕ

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

            # ИСПРАВЛЕНИЕ: вычисляем истинное смещение от origin до дна через AABB
                        # ИСПРАВЛЕНИЕ: только коллизионные геомы
            adr = model.body_geomadr[bid]
            num = model.body_geomnum[bid]
            lowest_z = float('inf')
            has_col = False
            if num > 0:
                for i in range(num):
                    g = adr + i
                    if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
                        continue
                    has_col = True
                    min_z = model.geom_aabb[g][2]
                    geom_pos_z = model.geom_pos[g][2]
                    bz = geom_pos_z + min_z
                    if bz < lowest_z:
                        lowest_z = bz
            bottom_offset = max(-lowest_z, 0.0) if has_col and lowest_z != float('inf') else 0.05
            self._bottom_offsets.append(bottom_offset)

    def step(self, sim_time: float):
        if self._next_idx >= len(self.object_names):
            return None

        if sim_time - self._last_spawn_time >= self.interval:
            name = self.object_names[self._next_idx]
            qadr = self._qpos_adrs[self._next_idx]
            dadr = self._dof_adrs[self._next_idx]
            bottom_offset = self._bottom_offsets[self._next_idx]

            # ИСПРАВЛЕНИЕ: z = поверхность ленты + смещение до дна + небольшое падение
            z = self.belt_top_z + bottom_offset + self.drop_height

            self.data.qpos[qadr:qadr + 3] = [self.spawn_xy[0], self.spawn_xy[1], z]
            self.data.qpos[qadr + 3:qadr + 7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qvel[dadr:dadr + 6] = 0.0

            print(f"[SPAWN] {name}  z={z:.4f}  bottom_offset={bottom_offset:.4f}")

            self._last_spawn_time = sim_time
            self._next_idx += 1
            return name

        return None

    def reset(self):
        self._next_idx = 0
        self._last_spawn_time = -self.interval