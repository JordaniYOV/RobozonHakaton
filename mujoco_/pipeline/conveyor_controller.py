"""
Силовой контроллер конвейера.

Если MuJoCo не поддерживает surfacevel (или для дополнительной стабильности),
прикладывает к объектам на ленте силу, удерживающую скорость ≈ belt_speed.
"""
import numpy as np
import mujoco


class ConveyorController:
    """
    Прикладывает силу к объектам на ленте конвейера.
    Вызывать step() каждый кадр ПЕРЕД mj_step().
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        belt_geom_name: str,
        object_body_names: list,
        belt_speed_local: float,
        belt_euler: tuple,
        gain: float = 80.0,
        damping: float = 20.0,
    ):
        self.model = model
        self.data = data
        self.gain = gain
        self.damping = damping
        self.belt_speed_local = belt_speed_local

        self.belt_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, belt_geom_name)
        if self.belt_geom_id < 0:
            raise ValueError(f"Belt geom '{belt_geom_name}' not found")

        # Собираем ID объектов
        self.obj_body_ids = []
        self.obj_geom_ids = set()
        self.body_to_geom = {}

        for name in object_body_names:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid < 0:
                print(f"[WARN] Object body '{name}' not found")
                continue
            self.obj_body_ids.append(bid)
            g_start = model.body_geomadr[bid]
            g_num = model.body_geomnum[bid]
            gids = [g_start + j for j in range(g_num)]
            self.obj_geom_ids.update(gids)
            self.body_to_geom[bid] = gids

        # Rotation matrix из euler (градусы)
        roll, pitch, yaw = np.radians(belt_euler)
        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)

        self.belt_dir = np.array([
            cy * cp,
            sy * cp,
            -sp,
        ])
        self.belt_perp = np.array([
            cy * sp * sr - sy * cr,
            sy * sp * sr + cy * cr,
            cp * sr,
        ])

    def step(self):
        """Обнуляет xfrc_applied и прикладывает силы к объектам на ленте."""
        self.data.xfrc_applied[:] = 0.0

        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = con.geom1, con.geom2

            obj_body_id = None
            if g1 == self.belt_geom_id and g2 in self.obj_geom_ids:
                for bid, gids in self.body_to_geom.items():
                    if g2 in gids:
                        obj_body_id = bid
                        break
            elif g2 == self.belt_geom_id and g1 in self.obj_geom_ids:
                for bid, gids in self.body_to_geom.items():
                    if g1 in gids:
                        obj_body_id = bid
                        break

            if obj_body_id is None:
                continue

            v_obj = self._get_linvel(obj_body_id)
            if v_obj is None:
                continue

            v_along = float(np.dot(v_obj, self.belt_dir))
            v_perp = float(np.dot(v_obj, self.belt_perp))

            f_along = self.gain * (self.belt_speed_local - v_along) * self.belt_dir
            f_perp = -self.damping * v_perp * self.belt_perp
            force = f_along + f_perp

            self.data.xfrc_applied[obj_body_id, :3] += force

    def _get_linvel(self, body_id: int):
        jntadr = self.model.body_jntadr[body_id]
        if jntadr >= 0 and self.model.jnt_type[jntadr] == mujoco.mjtJoint.mjJNT_FREE:
            dofadr = self.model.jnt_dofadr[jntadr]
            return np.array(self.data.qvel[dofadr:dofadr + 3])
        return None