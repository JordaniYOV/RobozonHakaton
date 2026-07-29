"""
Главная точка входа пайплайна.

Вся настройка сцены, физики, товаров и камер — в config/*.yaml. Чтобы
добавить/убрать товар, поменять размер ленты, подвинуть камеру — правьте
конфиги, а не этот файл.

ЗАПУСК:
    pip install pybullet pyyaml numpy imageio

    python main.py                  # интерактивный GUI
    python main.py --headless       # без окна, один прогон + снимок с камер-2
    python main.py --shots N        # сколько снимков с камер сделать (headless)
"""

import os
import argparse
import time
import yaml
import pybullet as p

from pipeline import scene_builder, object_manager, cameras, physics_utils, belt_motion

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(BASE_DIR, "pybullet_/config")


def load_configs():
    with open(os.path.join(CONFIG_DIR, "scene_config.yaml"), "r", encoding="utf-8") as f:
        scene_cfg = yaml.safe_load(f)
    with open(os.path.join(CONFIG_DIR, "objects_config.yaml"), "r", encoding="utf-8") as f:
        objects_cfg = yaml.safe_load(f)["objects"]
    return scene_cfg, objects_cfg


def build_full_scene(scene_cfg, objects_cfg):
    physics_utils.setup_world(scene_cfg["physics"])

    conveyors, gate_wall, frame, divider_ids = scene_builder.build_static_scene(scene_cfg)
    main_bounds = conveyors["main"]["bounds"]

    print("Основной конвейер создан.")
    print(f"  Вход (y_start):  {main_bounds['y_start']:.2f} м")
    print(f"  Выход (y_end):   {main_bounds['y_end']:.2f} м")
    print(f"  Верх ленты (z):  {main_bounds['z_top']:.3f} м")

    print(f"Рамка и стена созданы {gate_wall, frame}")

    print("Размещение товаров...")
    placed, body_ids = object_manager.load_objects_batch(
        objects_cfg, main_bounds, scene_cfg["physics"], scene_cfg["placement"], BASE_DIR
    )

    return conveyors, placed, body_ids, divider_ids


def run_camera_shots(scene_cfg, conveyors, placed, out_dir=None, n_settle_steps=240):
    """Даёт объектам устаканиться физикой, затем снимает камерами-2 сцену целиком."""
    for _ in range(n_settle_steps):
        p.stepSimulation()

    cam_set_cfg = scene_cfg["detection_gate"]["camera_set"]
    if not cam_set_cfg.get("enabled"):
        print("camera_set отключён в конфиге (enabled: false).")
        return

    main_bounds = conveyors["main"]["bounds"]

    for item in placed:
        cameras.capture_camera_set(
            cam_set_cfg, main_bounds,
            target_body_id=item["body_id"],
            out_dir=out_dir,
            tag=item["name"],
        )
        print(f"  Снято: {item['name']}")


def run_gui(scene_cfg, objects_cfg):
    p.connect(p.GUI)
    p.resetDebugVisualizerCamera(
        cameraDistance=8, cameraYaw=45, cameraPitch=-35, cameraTargetPosition=[0, 0, 0.6]
    )
    conveyors, placed, body_ids, divider_ids = build_full_scene(scene_cfg, objects_cfg)
    run_camera_shots(scene_cfg, conveyors, placed)
    print("GUI запущен. Красный контур — границы рабочей зоны, синие линии — оси.")
    print(f"Размещено объектов: {len(placed)}")
    bounds = conveyors["main"]["bounds"]
    speed = scene_cfg["belt_speed_mps"]
    loop = scene_cfg["loop_belt"]
    fixed_time = scene_cfg["physics"]["fixed_time_step"]
    try:
        while True:
            p.stepSimulation()
            belt_motion.move_objects_along_belt(bounds=bounds, body_ids=body_ids, speed_mps=speed, dt=fixed_time, loop=loop)
            belt_motion.move_objects_along_belt(bounds=bounds, body_ids=divider_ids, speed_mps=speed, dt=fixed_time, loop=loop, force=True)

            time.sleep(fixed_time)
    except KeyboardInterrupt:
        pass
    finally:
        p.disconnect()


def run_headless(scene_cfg, objects_cfg, n_shots):
    p.connect(p.DIRECT)
    conveyors, placed = build_full_scene(scene_cfg, objects_cfg)

    out_dir = os.path.join(BASE_DIR, "camera_shots")
    print("Стабилизация физики и съёмка камерами...")
    run_camera_shots(scene_cfg, conveyors, placed, out_dir)
    print(f"Снимки сохранены в {out_dir}/")

    p.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--shots", type=int, default=1)
    args = parser.parse_args()

    scene_cfg, objects_cfg = load_configs()

    if args.headless:
        run_headless(scene_cfg, objects_cfg, args.shots)
    else:
        run_gui(scene_cfg, objects_cfg)