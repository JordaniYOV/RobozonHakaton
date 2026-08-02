"""
main.py

Точка входа: собирает конвейер через ConveyorBuilder и запускает физическую
симуляцию MuJoCo.

Движение реализовано по "варианту 1" (стабильный вариант для хакатона):
  - лента ("belt_geom") - статичная геометрия, ничего физически не крутится;
  - BeltController на каждом шаге симуляции находит объекты, касающиеся ленты,
    задаёт им линейную скорость вдоль направления ленты и гасит угловую
    скорость (freeze_rotation_on_belt), чтобы объекты не раскручивались
    от случайных ударов при спавне/столкновениях с разделителями;
  - DividerController двигает разделители (mocap-тела) вдоль конвейера
    с той же скоростью и зацикливает их в конце ленты, как flights на
    настоящем сортировочном конвейере.

--- ПРАВКА ФИЗИКИ ---
Раньше объекты при спавне "вылетали"/"застревали"/"отскакивали". Причины
и правки:
  1. BeltController.step() определял "объект на ленте" по слишком узкому и
     физически неверному окну высоты (ожидаемая высота считалась как
     belt_top + geom_rbound, что для не-сферических объектов почти никогда
     не совпадает с их реальной высотой покоя) -> объект реально лежал на
     ленте, но не толкался вперёд ("застревал"). Окно исправлено на широкое
     и завязанное на реальный габарит тела, а не на одну гипотезу об
     ориентации.
  2. Контактный солвер (config/conveyor_conf.py: contact_solref/solimp) был
     слишком жёстким - контакт при ударе (например, тяжёлого объекта,
     упавшего с большой высоты) мог давать нефизично большую силу за один
     шаг -> объект "простреливал"/отскакивал/улетал. Параметры смягчены.
  3. main.py раньше ронял объекты со спавнера с высоты 0.4 м без учёта
     расположения разделителей - теперь спавн идёт через новый
     pipeline/object_spawner.ObjectSpawner: маленькая высота падения и
     интервал спавна, синхронизированный с divider_spacing (по объекту на
     ячейку между разделителями, то есть через каждые 70 см).

Запуск:
    python main.py                                   # интерактивный 3D-вьюер
    python main.py --mode video                       # рендер в conveyor.mp4 (headless)
    python main.py --length 4 --incline 12             # другой конвейер без правки кода
    python main.py --stl parts/gear.stl parts/box.stl  # добавить свои STL-модели
"""
from __future__ import annotations

import os
import yaml

import argparse
import time

import mujoco
import numpy as np

from config.conveyor_conf import ConveyorConfig
from pipeline.conveyor_builder import ConveyorBuilder
from pipeline.object_spawner import ObjectSpawner
from pipeline.scanning_frame import ScanningFrameBuilder, ScanningFrame
from pipeline.shape_detector import ShapeDetector, ShapeVerdict
from pipeline.sort_controller import SortController

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(BASE_DIR, "mujoco_/config")

def load_configs():
    # with open(os.path.join(CONFIG_DIR, "scene_config.yaml"), "r", encoding="utf-8") as f:
    #     scene_cfg = yaml.safe_load(f)
    with open(os.path.join(CONFIG_DIR, "objects_config.yaml"), "r", encoding="utf-8") as f:
        objects_cfg = yaml.safe_load(f)["objects"]
    return objects_cfg

class BeltController:
    def __init__(self, model: mujoco.MjModel, builder: ConveyorBuilder,
                 drag_kp: float = 15.0, freeze_rotation: bool = True, rotation_damping: float = 0.02,
                 hover_margin: float = 0.06):
        self.model = model
        self.builder = builder
        self.cfg = builder.cfg
        self.main_conv = self.cfg.conveyers_configs
        self.belt_dir = builder.belt_direction
        self.belt_speed = builder.cfg.belt_speed

        self.object_body_ids = [
            b for b in range(model.nbody)
            if model.body_jntadr[b] >= 0
            and model.jnt_type[model.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE
        ]
        self._on_belt_frames = {b: 0 for b in self.object_body_ids}

    def step(self, data: mujoco.MjData) -> None:
        belt_top_w = self.builder.belt_top_z_local(self.main_conv[0])

        for body_id in self.object_body_ids:
            pos = data.xpos[body_id]
            u, v, w = self.builder.world_to_local(pos)

            on_belt = (
                0.0 <= u <= self.main_conv[0]["length"]
                and abs(v) <= self.main_conv[0]["width"] / 2 + self.main_conv[0]["rail_thickness"] + 0.15
                and belt_top_w - 0.05 <= w <= belt_top_w + 0.50
            )

            if not on_belt:
                self._on_belt_frames[body_id] = 0
                continue

            dof_adr = self.model.body_dofadr[body_id]
            self._on_belt_frames[body_id] += 1

            omega = data.qvel[dof_adr + 3:dof_adr + 6]
            omega_norm = float(np.linalg.norm(omega))

            # АДАПТИВНЫЙ SETTLING:
            # Если объект уже лежит (мало вращается) — не ждём 30 шагов
            is_settled = self._on_belt_frames[body_id] >= 30 or omega_norm < 0.3

            if not is_settled:
                # Ещё падает/кувыркается — только слабо гасим вращение
                data.qvel[dof_adr + 3:dof_adr + 6] *= 0.90
                continue

            # LOCKED: объект лежит — едем
            data.qvel[dof_adr:dof_adr + 3] = self.belt_speed * self.belt_dir
            data.qvel[dof_adr + 3:dof_adr + 6] = 0.0
 
class DividerController:
    """
    Двигает mocap-разделители вдоль ленты и (по умолчанию) зацикливает их.
    """
 
    def __init__(self, model: mujoco.MjModel, builder: ConveyorBuilder):
        self.builder = builder
        self.cfg = builder.cfg
 
        self.state = []  # список словарей {mocap_id, u, phase, timer, conv, margin}
        for d in builder.dividers:
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, d.name)
            mocap_id = model.body_mocapid[body_id]
            conv = builder.conv_by_name[d.conv_name]  # СОБСТВЕННЫЙ конфиг конвейера этого разделителя
            margin = conv["roller_radius"] + 0.02
            self.state.append({
                "mocap_id": mocap_id,
                "u": d.u0,
                "phase": "moving",
                "timer": 0.0,
                "conv": conv,          # СВОЙ конфиг конвейера, а не main_conv[0]
                "margin": margin,
            })
 
    def _set_pos(self, data: mujoco.MjData, mocap_id: int, u: float, conv: dict, height_offset: float = 0.0) -> None:
        z_local = self.builder.belt_top_z_local(conv) + conv["divider_height"] / 2 + height_offset
        data.mocap_pos[mocap_id] = self.builder.local_to_world(u, 0.0, z_local, conv=conv)
 
    def step(self, data: mujoco.MjData, dt: float) -> None:
        for st in self.state:
            if st["phase"] == "retired":
                continue
 
            conv = st["conv"]
            length = conv["length"]
 
            if st["phase"] == "moving":
                st["u"] += self.cfg.belt_speed * dt
                if st["u"] > length - st["margin"]:
                    if not conv["divider_loop"]:
                        data.mocap_pos[st["mocap_id"]] = np.array([0.0, 0.0, -1.0])  # спрятать под пол
                        st["phase"] = "retired"
                        continue
                    # начинаем новый круг: появляемся НАД лентой у начала
                    # ЭТОГО конвейера, а не телепортируемся вбок сквозь то,
                    # что там может стоять
                    st["u"] = st["margin"]
                    st["phase"] = "descending"
                    st["timer"] = 0.0
                    self._set_pos(data, st["mocap_id"], st["u"], conv, height_offset=conv["divider_drop_height"])
                    continue
 
                self._set_pos(data, st["mocap_id"], st["u"], conv)
 
            elif st["phase"] == "descending":
                st["timer"] += dt
                frac = min(st["timer"] / conv["divider_drop_duration"], 1.0)
                height_offset = conv["divider_drop_height"] * (1.0 - frac)  # линейно опускается до 0
                self._set_pos(data, st["mocap_id"], st["u"], conv, height_offset=height_offset)
                if frac >= 1.0:
                    st["phase"] = "moving"

def build_model(objects_cfg, cfg: ConveyorConfig):
    builder = ConveyorBuilder(cfg)
    frame_builder = ScanningFrameBuilder(position=(1.0, 0.0, 0.0), width=0.7, height=0.8, depth=0.7, tube_size=0.02)
    active_objects = [o for o in objects_cfg if o.get("enabled", True)]
    for i, obj_cfg in enumerate(active_objects) or []:
        builder.add_stl_model(path=obj_cfg["mesh_path"], 
                              scale=obj_cfg["mesh_scale"], 
                              mass=obj_cfg["mass_kg"], 
                              rgba=obj_cfg["color_rgba"], 
                              name=obj_cfg["name"],  
                              dims_mm=obj_cfg["dims_mm"], 
        )

    frame_xml = frame_builder.build_xml()

    xml = builder.build_xml(frame_xml)

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    return model, data, builder, frame_builder


def run(objects_cfg, cfg: ConveyorConfig, mode: str = "viewer", duration: float = 30.0,
        video_path: str = "conveyor.mp4"):
    model, data, builder, frame_builder = build_model(objects_cfg=objects_cfg, cfg=cfg)

    belt_ctrl = BeltController(model, builder,
                                drag_kp=cfg.belt_drag_kp,
                                freeze_rotation=cfg.freeze_rotation_on_belt,
                                rotation_damping=cfg.belt_rotation_damping,
                                hover_margin=cfg.belt_hover_margin)
    div_ctrl = DividerController(model, builder)

    objects_names = [o["name"] for o in objects_cfg]

    if mode == "viewer":
        _run_interactive(model, data, belt_ctrl, div_ctrl, duration, objects_names, frame_builder, builder)
    elif mode == "video":
        _run_offscreen(model, data, belt_ctrl, div_ctrl, duration, video_path, objects_names, builder)
    else:
        raise ValueError(f"Неизвестный режим: {mode}")


def _run_interactive(model, data, belt_ctrl, div_ctrl, duration, objects_names, frame_builder, builder):
    import mujoco.viewer

    main_conv = belt_ctrl.main_conv[0]
    belt_top_z = builder.belt_top_z_local(main_conv)
    spawn_xy = (main_conv["divider_spacing"] / 2.0, 0.0)
    spawn_interval = main_conv["divider_spacing"] / max(belt_ctrl.belt_speed, 1e-6)

    spawner = ObjectSpawner(
        model, data, object_names=objects_names,
        belt_top_z=belt_top_z,
        spawn_xy=spawn_xy,
        drop_height=0.02,
        interval=spawn_interval,
    )

    frame = ScanningFrame(model, data, frame_builder)
    detector = ShapeDetector(model, data, frame, debug=True)
    
    # Точка сброса: за рамкой (рамка на u≈1.0, сброс на u≈2.2)
    sort_u = main_conv["length"] - 0.5
    sort_ctrl = SortController(model, builder, sort_u=2.2)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        # Захват фона (пустая лента)
        detector.capture_background("cam_top")
        detector.capture_background("cam_front")
        detector.capture_background("cam_side")

        while viewer.is_running():
            step_start = time.time()
           
            mujoco.mj_step(model, data)
            belt_ctrl.step(data)
            div_ctrl.step(data, model.opt.timestep)
           
            spawned = spawner.step(data.time)
            if spawned:
                print(f"[{data.time:.2f}s] Spawn: {spawned}")

            # Детекция формы для ВСЕХ объектов под рамкой
            for name in objects_names:
                if frame.is_object_in_frame(name):
                    v = detector.has_round_cross_section(name)
                    if v:
                        sort_ctrl.record_verdict(name, v.is_round)
            
            # Сортировка (толчок в сторону)
            sort_ctrl.step(data)

            viewer.sync()

            elapsed = time.time() - step_start
            sleep_time = model.opt.timestep - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)


def _run_offscreen(model, data, belt_ctrl, div_ctrl, duration, video_path, objects_names, builder):
    try:
        import imageio
    except ImportError as exc:
        raise SystemExit(
            "Для режима --mode video нужен imageio: pip install imageio imageio-ffmpeg"
        ) from exc

    # ПРАВКА: раньше в offscreen-режиме спавнер вообще не вызывался, поэтому
    # объекты в видео не появлялись. Теперь используется тот же ObjectSpawner,
    # что и в интерактивном режиме, с теми же параметрами (см. _run_interactive).
    main_conv = belt_ctrl.main_conv[0]
    belt_top_z = builder.belt_top_z_local(main_conv)
    spawn_xy = (main_conv["divider_spacing"] / 2.0, 0.0)
    spawn_interval = main_conv["divider_spacing"] / max(belt_ctrl.belt_speed, 1e-6)

    spawner = ObjectSpawner(
        model, data, object_names=objects_names,
        belt_top_z=belt_top_z,
        spawn_xy=spawn_xy,
        drop_height=0.05,
        interval=spawn_interval,
    )

    renderer = mujoco.Renderer(model, height=480, width=640)
    fps = 30
    n_steps = int(duration / model.opt.timestep)
    frame_every = max(1, int(round(1.0 / (fps * model.opt.timestep))))

    with imageio.get_writer(video_path, fps=fps) as writer:
        for step in range(n_steps):
            mujoco.mj_step(model, data)
            belt_ctrl.step(data)
            div_ctrl.step(data, model.opt.timestep)
            spawner.step(data.time)

            if step % frame_every == 0:
                renderer.update_scene(data, camera="conveyor_cam")
                writer.append_data(renderer.render())

    print(f"Видео сохранено: {video_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Симуляция сортировочного конвейера в MuJoCo")
    p.add_argument("--mode", choices=["viewer", "video"], default="viewer",
                    help="viewer - интерактивное окно, video - рендер в mp4 (headless)")
    p.add_argument("--duration", type=float, default=30.0, help="Длительность симуляции, сек")
    p.add_argument("--video-path", type=str, default="conveyor.mp4")

    # быстрые переопределения конфига конвейера без правки config/conveyor_conf.py
    p.add_argument("--length", type=float, default=None, help="Длина ленты, м")
    p.add_argument("--width", type=float, default=None, help="Ширина ленты, м")
    p.add_argument("--incline", type=float, default=None, help="Угол наклона, градусы")
    p.add_argument("--speed", type=float, default=None, help="Скорость ленты, м/с")
    p.add_argument("--spacing", type=float, default=None, help="Расстояние между разделителями, м")
    p.add_argument("--n-objects", type=int, default=None, help="Количество объектов-примитивов")
    p.add_argument("--no-legs", action="store_true", help="Не строить ножки")
    p.add_argument("--no-rails", action="store_true", help="Не строить бортики")
    p.add_argument("--stl", action="append", default=[],
                    help="Путь к .stl файлу объекта; можно указывать флаг несколько раз")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = ConveyorConfig()

    if args.length is not None:
        cfg.conveyers_configs[0]["length"] = args.length
    if args.width is not None:
        cfg.conveyers_configs[0]["width"] = args.width
    if args.incline is not None:
        cfg.conveyers_configs[0]["incline_deg"] = args.incline
    if args.speed is not None:
        cfg.belt_speed = args.speed
    if args.spacing is not None:
        cfg.conveyers_configs[0]["divider_spacing"] = args.spacing
    if args.n_objects is not None:
        cfg.n_objects = args.n_objects
    if args.no_legs:
        cfg.conveyers_configs[0]["enable_legs"] = False
    if args.no_rails:
        cfg.conveyers_configs[0]["enable_rails"] = False

    objects_cfg = load_configs()

    run(objects_cfg=objects_cfg, cfg=cfg, mode=args.mode, duration=args.duration, video_path=args.video_path)


if __name__ == "__main__":
    main()