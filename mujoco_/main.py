"""
main.py — сборка сцены с конвейерами, объектами, лазерами и запуск симуляции.

Структура:
    main.py
    config/conveyor_conf.py
    pipeline/conveyor_builder.py
    pipeline/conveyor_controller.py
    pipeline/laser_sensor.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mujoco
import mujoco.viewer
import numpy as np

from config.conveyor_conf import ConveyorConfig
from pipeline.conveyor_builder import ConveyorBuilder
from pipeline.conveyor_controller import ConveyorController
from pipeline.laser_sensor import LaserSensor


def create_scene_xml(use_surfacevel: bool = True) -> tuple:
    """Собирает MJCF XML. Возвращает (xml_string, builders, object_names)."""

    # === КОНФИГИ ===
    conv1 = ConveyorConfig(
        name="main_line",
        length=5.0,
        width=1.0,
        belt_speed=1.0,
        roller_count=20,
        roller_speed=12.0,
        frame_height=0.7,
        position=(0.0, 0.0, 1.0),
        euler=(0.0, 0.0, 0.0),
        side_walls=True,
        dividers=True,
        divider_count=4,
        use_surfacevel=use_surfacevel,
        controller_gain=80.0 if not use_surfacevel else 20.0,
    )

    conv2 = ConveyorConfig(
        name="sort_line",
        length=2.5,
        width=0.6,
        belt_speed=-0.8,
        roller_count=12,
        roller_speed=10.0,
        frame_height=0.6,
        position=(5.5, 0.0, 0.8),
        euler=(0.0, 0.0, 90.0),
        side_walls=True,
        dividers=False,
        use_surfacevel=use_surfacevel,
        controller_gain=80.0 if not use_surfacevel else 20.0,
    )

    builders = [ConveyorBuilder(conv1), ConveyorBuilder(conv2)]
    worldbody_parts = []
    actuator_parts = []
    belt_names = []

    for b in builders:
        parts = b.build()
        worldbody_parts.append(parts["worldbody"])
        actuator_parts.append(parts["actuator"])
        belt_names.append(b.belt_geom_name)

    # === ОБЪЕКТЫ ===
    object_names = ["box_red", "box_green", "sphere_blue", "cyl_yellow"]
    objects_xml = """
    <body name="box_red" pos="-2.0  0.15 1.45">
      <freejoint/>
      <geom type="box" size="0.08 0.08 0.08" mass="0.2" rgba="0.9 0.15 0.15 1" friction="0.8 0.005 0.0001"/>
    </body>
    <body name="box_green" pos="-2.0 -0.10 1.45">
      <freejoint/>
      <geom type="box" size="0.07 0.07 0.07" mass="0.15" rgba="0.15 0.85 0.15 1" friction="0.8 0.005 0.0001"/>
    </body>
    <body name="sphere_blue" pos="-2.0  0.30 1.40">
      <freejoint/>
      <geom type="sphere" size="0.07" mass="0.18" rgba="0.15 0.25 0.9 1" friction="0.8 0.005 0.0001"/>
    </body>
    <body name="cyl_yellow" pos="-2.0 -0.25 1.42">
      <freejoint/>
      <geom type="cylinder" size="0.06 0.10" mass="0.22" rgba="0.9 0.8 0.1 1" quat="0.7071 0 0.7071 0" friction="0.8 0.005 0.0001"/>
    </body>
    """

    # === ЛАЗЕРНЫЕ САЙТЫ ===
    # laser_sites = """
    # <site name="laser_main" pos="1.5 0 1.55" euler="0 -90 0" size="0.01" rgba="1 0 0 0.5"/>
    # <site name="laser_sort" pos="5.5 0 1.35" euler="0 -90 90" size="0.01" rgba="1 0 0 0.5"/>
    # """

    xml = f"""<mujoco model="sorting_scene">
  <compiler angle="degree" coordinate="local" autolimits="true"/>

  <option timestep="0.001" gravity="0 0 -9.81" iterations="100" solver="Newton" integrator="implicitfast">
    <flag warmstart="enable" multiccd="enable"/>
  </option>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.6 0.8 1.0" rgb2="0.2 0.4 0.8" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1=".2 .3 .4" rgb2=".1 .2 .3" width="512" height="512"/>
    <material name="grid_mat" texture="grid" texrepeat="8 8" reflectance="0.1"/>
  </asset>

  <worldbody>
    <light pos="0 0 6" dir="0 0 -1" diffuse="0.8 0.8 0.8" specular="0.3 0.3 0.3"/>
    <light pos="3 3 4" dir="-1 -1 -1" diffuse="0.4 0.4 0.4"/>

    <geom name="floor" type="plane" size="15 15 0.1" material="grid_mat"/>

{chr(10).join(worldbody_parts)}

{objects_xml}

 
  </worldbody>

  <actuator>
{chr(10).join(actuator_parts)}
  </actuator>
</mujoco>"""

    return xml, builders, object_names, belt_names


def init_rollers(model, data, builders):
    for b in builders:
        cfg = b.cfg
        for aname in b.actuator_names:
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
            if aid >= 0:
                data.ctrl[aid] = cfg.roller_speed


def try_compile(xml: str):
    """Пытается скомпилировать XML. Возвращает model или None."""
    try:
        return mujoco.MjModel.from_xml_string(xml)
    except ValueError as e:
        err = str(e).lower()
        if "surfacevel" in err or "unknown" in err or "bad format" in err:
            return None
        raise


def main():
    print("=== Сборка сцены ===")

    # Пробуем с surfacevel
    xml, builders, obj_names, belt_names = create_scene_xml(use_surfacevel=True)
    model = try_compile(xml)

    if model is None:
        print("⚠️  surfacevel не поддерживается (нужен MuJoCo 3.11+).")
        print("   Пересобираем без surfacevel, используем ConveyorController...")
        xml, builders, obj_names, belt_names = create_scene_xml(use_surfacevel=False)
        model = mujoco.MjModel.from_xml_string(xml)
        use_surfacevel = False
    else:
        print("✅ surfacevel поддерживается!")
        use_surfacevel = True

    data = mujoco.MjData(model)
    init_rollers(model, data, builders)

    # Сохраняем XML для отладки
    with open("scene_debug.xml", "w") as f:
        f.write(xml)

    # === КОНТРОЛЛЕРЫ КОНВЕЙЕРА ===
    controllers = []
    for b in builders:
        cfg = b.cfg
        # Если surfacevel работает — используем лёгкий контроллер для стабилизации
        # Если нет — используем сильный контроллер как основной движок
        gain = 15.0 if use_surfacevel else cfg.controller_gain
        ctrl = ConveyorController(
            model, data,
            belt_geom_name=b.belt_geom_name,
            object_body_names=obj_names,
            belt_speed_local=cfg.belt_speed,
            belt_euler=cfg.euler,
            gain=gain,
            damping=cfg.controller_damping,
        )
        controllers.append(ctrl)

    # # === ЛАЗЕРЫ ===
    # lasers = [
    #     LaserSensor(model, data, "laser_main", max_range=2.0,
    #                 color_hit=(1.0, 0.0, 0.0, 1.0), color_miss=(0.0, 1.0, 0.0, 0.3)),
    #     LaserSensor(model, data, "laser_sort", max_range=1.5,
    #                 color_hit=(1.0, 0.5, 0.0, 1.0), color_miss=(0.0, 0.5, 1.0, 0.3)),
    # ]

    print("=== Запуск симуляции ===")
    print("Управление: ЛКМ — вращение, СКМ — сдвиг, колёсико — zoom")
    print(f"Конвейеров: {len(builders)} | Объектов: {len(obj_names)}")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            # 1. Силы конвейера
            for c in controllers:
                c.step()

            # 2. Физический шаг
            mujoco.mj_step(model, data)

            # 3. Лазеры
            # for laser in lasers:
            #     dist = laser.read()
            #     # Можно добавить логику сортировки по расстоянию
            #     laser.draw(viewer)

            # 4. Синхронизация визуализации
            viewer.sync()


if __name__ == "__main__":
    main()