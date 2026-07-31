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

Запуск:
    python main.py                                   # интерактивный 3D-вьюер
    python main.py --mode video                       # рендер в conveyor.mp4 (headless)
    python main.py --length 4 --incline 12             # другой конвейер без правки кода
    python main.py --stl parts/gear.stl --stl parts/box.stl  # добавить свои STL-модели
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

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(BASE_DIR, "mujoco_/config")

def load_configs():
    # with open(os.path.join(CONFIG_DIR, "scene_config.yaml"), "r", encoding="utf-8") as f:
    #     scene_cfg = yaml.safe_load(f)
    with open(os.path.join(CONFIG_DIR, "objects_config.yaml"), "r", encoding="utf-8") as f:
        objects_cfg = yaml.safe_load(f)["objects"]
    return objects_cfg

class BeltController:
    """
    Эмулирует физику ленты: любое тело, касающееся geom'а ленты, толкается
    к скорости ленты СИЛОЙ (через data.xfrc_applied), а не прямой перезаписью
    qvel. Это принципиально важно: если задавать скорость напрямую (как было
    в первой версии), объект каждый шаг получает мгновенный скачок скорости -
    для контактного солвера это выглядит как микро-удар, и он отвечает
    отскоком; в контакте это накапливается и превращается в заметные прыжки.
    Приложенная сила даёт то же самое поведение (объект едет со скоростью
    ленты), но гладко, без скачков, поэтому объект просто едет по ленте.
 
    Аналогично вращение не обнуляется мгновенно, а гасится вязким
    демпфирующим моментом (belt_rotation_damping) - по той же причине.
    """
 
    def __init__(self, model: mujoco.MjModel, belt_direction: np.ndarray, belt_speed: float,
                 drag_kp: float = 15.0, freeze_rotation: bool = True, rotation_damping: float = 0.02):
        self.model = model
        self.belt_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "belt_geom")
        self.belt_dir = belt_direction
        self.belt_speed = belt_speed
        self.drag_kp = drag_kp
        self.freeze_rotation = freeze_rotation
        self.rotation_damping = rotation_damping
 
    def step(self, data: mujoco.MjData) -> None:
        # сбрасываем силы с прошлого шага - иначе они будут действовать вечно
        # на тела, которые уже покинули ленту
        data.xfrc_applied[:, :] = 0.0
 
        for i in range(data.ncon):
            c = data.contact[i]
            if c.geom1 != self.belt_geom_id and c.geom2 != self.belt_geom_id:
                continue
 
            other_geom = c.geom2 if c.geom1 == self.belt_geom_id else c.geom1
            body_id = self.model.geom_bodyid[other_geom]
 
            jnt_adr = self.model.body_jntadr[body_id]
            if jnt_adr < 0:
                continue  # статичное тело (пол, лоток и т.п.) - пропускаем
            if self.model.jnt_type[jnt_adr] != mujoco.mjtJoint.mjJNT_FREE:
                continue  # двигаем только свободные тела (объекты на ленте)
 
            dof_adr = self.model.body_dofadr[body_id]
            mass = self.model.body_mass[body_id]
 
            v = data.qvel[dof_adr:dof_adr + 3]
            v_along_belt = float(np.dot(v, self.belt_dir))
            accel = self.drag_kp * (self.belt_speed - v_along_belt)
            data.xfrc_applied[body_id, 0:3] += mass * accel * self.belt_dir
 
            if self.freeze_rotation:
                omega = data.qvel[dof_adr + 3:dof_adr + 6]
                data.xfrc_applied[body_id, 3:6] += -self.rotation_damping * omega


class DividerController:
    """
    Двигает mocap-разделители вдоль ленты и зацикливает их в конце -
    имитация непрерывной ленты с флайтами без необходимости считать
    физику реальной резинотканевой ленты.
    """

    def __init__(self, model: mujoco.MjModel, builder: ConveyorBuilder):
        self.builder = builder
        self.cfg = builder.cfg
        self.margin = builder.cfg.roller_radius + 0.02
        self.state = []  # список [mocap_id, текущая u]
        for d in builder.dividers:
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, d.name)
            mocap_id = model.body_mocapid[body_id]
            self.state.append([mocap_id, d.u0])

    def step(self, data: mujoco.MjData, dt: float) -> None:
        length = self.cfg.length
        z_local = self.builder.belt_top_z_local + self.cfg.divider_height / 2
        for entry in self.state:
            mocap_id, u = entry
            u += self.cfg.belt_speed * dt
            if u > length - self.margin:
                u = self.margin  # разделитель "доехал" до конца - возвращаем в начало
            entry[1] = u
            data.mocap_pos[mocap_id] = self.builder.local_to_world(u, 0.0, z_local)


def build_model(objects_cfg, cfg: ConveyorConfig):
    builder = ConveyorBuilder(cfg)
    frame_builder = ScanningFrameBuilder(position=(3.0, 0.0, 0.0), width=0.7, height=0.8, depth=0.7, tube_size=0.02)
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

    belt_ctrl = BeltController(model, builder.belt_direction, cfg.belt_speed,
                                drag_kp=cfg.belt_drag_kp,
                                freeze_rotation=cfg.freeze_rotation_on_belt,
                                rotation_damping=cfg.belt_rotation_damping)
    div_ctrl = DividerController(model, builder)

    # постоянное вращение роликов - чисто визуальный эффект, синхронный со скоростью ленты
    omega = cfg.belt_speed / cfg.roller_radius
    if model.nu > 0:
        data.ctrl[:] = omega

    objects_names=[o["name"] for o in objects_cfg]

    if mode == "viewer":
        _run_interactive(model, data, belt_ctrl, div_ctrl, duration, objects_names, frame_builder)
    elif mode == "video":
        _run_offscreen(model, data, belt_ctrl, div_ctrl, duration, video_path)
    else:
        raise ValueError(f"Неизвестный режим: {mode}")


def _run_interactive(model, data, belt_ctrl, div_ctrl, duration, objects_names, frame_builder):
    import mujoco.viewer
    
    spawner = ObjectSpawner(
        model, data, object_names=objects_names, 
        spawn_pos=(0.2, 0.0, 0.8), 
        interval=1.2,
    )

    frame = ScanningFrame(model, data, frame_builder)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            
            spawned = spawner.step(data.time)
            if spawned:
                print(f"[{data.time:.2f}s] Spawn: {spawned}")

            mujoco.mj_step(model, data)
            belt_ctrl.step(data)
            div_ctrl.step(data, model.opt.timestep)

            frame.draw_lasers(viewer)

            viewer.sync()

            elapsed = time.time() - step_start
            sleep_time = model.opt.timestep - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)


def _run_offscreen(model, data, belt_ctrl, div_ctrl, duration, video_path):
    try:
        import imageio
    except ImportError as exc:
        raise SystemExit(
            "Для режима --mode video нужен imageio: pip install imageio imageio-ffmpeg"
        ) from exc

    renderer = mujoco.Renderer(model, height=480, width=640)
    fps = 30
    n_steps = int(duration / model.opt.timestep)
    frame_every = max(1, int(round(1.0 / (fps * model.opt.timestep))))

    with imageio.get_writer(video_path, fps=fps) as writer:
        for step in range(n_steps):
            mujoco.mj_step(model, data)
            belt_ctrl.step(data)
            div_ctrl.step(data, model.opt.timestep)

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
        cfg.length = args.length
    if args.width is not None:
        cfg.width = args.width
    if args.incline is not None:
        cfg.incline_deg = args.incline
    if args.speed is not None:
        cfg.belt_speed = args.speed
    if args.spacing is not None:
        cfg.divider_spacing = args.spacing
    if args.n_objects is not None:
        cfg.n_objects = args.n_objects
    if args.no_legs:
        cfg.enable_legs = False
    if args.no_rails:
        cfg.enable_rails = False

    objects_cfg = load_configs()

    run(objects_cfg=objects_cfg, cfg=cfg, mode=args.mode, duration=args.duration, video_path=args.video_path)


if __name__ == "__main__":
    main()