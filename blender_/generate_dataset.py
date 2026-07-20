import blenderproc as bproc
import numpy as np
import os
import glob
import random
import argparse
import json

# ----------------------------------------------------------------------------
# НАСТРОЙКИ — поправьте под себя
# ----------------------------------------------------------------------------

MODELS_DIR = "blender_/models"              # папка с вашими 11 STL/OBJ моделями
OUTPUT_DIR = "blender_/dataset"             # куда сложить итоговый датасет
FRAMES_PER_MODEL = 2           # кадров на один объект (11 * 130 ~ 1400)
VAL_SPLIT = 0.15                   # доля кадров в val
IMG_RES = 640                      # разрешение рендера (квадратное, под YOLO)
CAMERA_HEIGHT_RANGE = (0.8, 1)   # метры над "лентой", случайный разброс
LIGHT_ENERGY_RANGE = (100, 300)   # случайная яркость освещения
CONVEYOR_SIZE = 0.25          # размер плоскости-фона в метрах

# Простые случайные цвета "ленты" — замените на HDRI/текстуры для реализма,
# если после первых тестов датасета точности не хватит
CONVEYOR_COLORS = [
    (0.15, 0.15, 0.15, 1.0),   # тёмно-серый (типичная лента)
    (0.3, 0.3, 0.32, 1.0),
    (0.05, 0.05, 0.05, 1.0),
    (0.2, 0.18, 0.15, 1.0),
]

# ----------------------------------------------------------------------------

CAMERA_CONFIGS = {
    "top":   {"location": (0, 0, 0.5),    "look_at": (0, 0, 0), "jitter_pos": 0.01, "jitter_deg": 3},
    "front": {"location": (0, -0.4, 0.3), "look_at": (0, 0, 0.05), "jitter_pos": 0.01, "jitter_deg": 3},
    "side":  {"location": (0.4, 0, 0.15), "look_at": (0, 0, 0.05), "jitter_pos": 0.01, "jitter_deg": 3},
}

def get_fixed_camera_pose(cfg):
    loc = np.array(cfg["location"]) + np.random.uniform(-cfg["jitter_pos"], cfg["jitter_pos"], 3)
    poi = np.array(cfg["look_at"])
    jitter_rad = np.radians(cfg["jitter_deg"])
    rotation = bproc.camera.rotation_from_forward_vec(
        poi - loc, inplane_rot=random.uniform(-jitter_rad, jitter_rad)
    )
    return bproc.math.build_transformation_mat(loc, rotation)

def build_scene_static():
    """Создаёт то, что не меняется между кадрами: плоскость-конвейер, камеру."""
    bproc.init()

    # Плоскость под объектом — имитация ленты конвейера
    conveyor = bproc.object.create_primitive("PLANE", scale=[CONVEYOR_SIZE] * 3)
    conveyor.set_cp("category_id", 0)  # фон не размечаем как объект
    mat = bproc.material.create("conveyor_mat")
    conveyor.replace_materials(mat)

    # Камера смотрит строго вниз (имитация камеры над конвейером)
    bproc.camera.set_resolution(IMG_RES, IMG_RES)

    return conveyor, mat

def add_walls():
    walls = []
    positions = [(0.25, 0, 0.1), (-0.25, 0, 0.1), (0, 0.25, 0.1), (0, -0.25, 0.1)]
    rotations = [(0, np.pi/2, 0)] * 2 + [(np.pi/2, 0, 0)] * 2
    for pos, rot in zip(positions, rotations):
        wall = bproc.object.create_primitive("PLANE", scale=[0.2, 0.2, 0.2])
        wall.set_location(pos)
        wall.set_rotation_euler(rot)
        wall.enable_rigidbody(active=False, collision_shape="MESH")
        wall.hide(True)  # не должна попадать в рендер, только физика
        walls.append(wall)
    return walls

# def randomize_camera():
#     """Камера сверху, с небольшим случайным смещением и поворотом для разнообразия ракурсов."""
#     h = random.uniform(*CAMERA_HEIGHT_RANGE)
#     x = random.uniform(-0.05, 0.05)
#     y = random.uniform(-0.05, 0.05)
#     location = np.array([x, y, h])

#     # Смотрим почти строго вниз, с небольшим случайным углом (имитация того,
#     # что камера на реальном стенде может быть не идеально выровнена)
#     tilt_x = np.radians(random.uniform(-8, 8))
#     tilt_y = np.radians(random.uniform(-8, 8))

#     poi = np.array([x, y, 0])  # точка на ленте, куда смотрит камера
#     rotation = bproc.camera.rotation_from_forward_vec(
#         poi - location, inplane_rot=random.uniform(-np.pi, np.pi)
#     )
#     # добавляем небольшой наклон
#     rotation[0] += tilt_x
#     rotation[1] += tilt_y

#     cam2world = bproc.math.build_transformation_mat(location, rotation)
#     bproc.camera.add_camera_pose(cam2world)


def randomize_light():
    light = bproc.types.Light()
    light.set_type("POINT")
    light.set_location([
        random.uniform(-0.3, 0.3),
        random.uniform(-0.3, 0.3),
        random.uniform(0.8, 1.5),
    ])
    light.set_energy(random.uniform(*LIGHT_ENERGY_RANGE))
    return light


def randomize_conveyor_material(mat):
    color = random.choice(CONVEYOR_COLORS)
    mat.set_principled_shader_value("Base Color", color)
    mat.set_principled_shader_value("Roughness", random.uniform(0.3, 0.9))


def save_rgb(img_path, rgb):
    import imageio
    rgb = np.clip(rgb, 0, 1) if rgb.max() <= 1.5 else np.clip(rgb / 255.0, 0, 1)
    rgb_uint8 = (rgb * 255).astype(np.uint8)
    imageio.imwrite(img_path, rgb_uint8)

def load_model(path):
    """Загружает одну модель и присваивает ей category_id=1 (единственный класс 'object')."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".stl":
        objs = bproc.loader.load_obj(path) if False else bproc.loader.load_obj(path)
    else:
        objs = bproc.loader.load_obj(path)

    obj = objs[0] if isinstance(objs, list) else objs
    obj.set_cp("category_id", 1)

    # Масштаб: если модели в мм, а сцена в метрах — переводим (STL/OBJ из
    # Компаса чаще всего в мм). Проверьте реальный размер вашей модели и
    # поправьте коэффициент при необходимости.
    obj.set_scale([0.001, 0.001, 0.001])
    mat = bproc.material.create(f"mat_{os.path.basename(path)}")
    mat.set_principled_shader_value(
        "Base Color",
        (random.uniform(0.1, 0.9), random.uniform(0.1, 0.9), random.uniform(0.1, 0.9), 1.0)
    )
    mat.set_principled_shader_value("Roughness", random.uniform(0.2, 0.8))
    obj.replace_materials(mat)
    return obj


def randomize_pose(obj):
    """Случайная позиция на 'ленте' + случайный поворот по всем осям."""
    obj.set_location([
        random.uniform(-0.1, 0.1),
        random.uniform(-0.1, 0.1),
        0.15
    ])
    obj.set_rotation_euler([
        random.uniform(0, 2 * np.pi),
        random.uniform(0, 2 * np.pi),
        random.uniform(0, 2 * np.pi),
    ])

    # bbox = obj.get_bound_box()  # 8 точек угла bbox в мировых координатах
    # min_z = min(corner[2] for corner in bbox)

    # # Сдвигаем объект так, чтобы его нижняя точка легла чуть выше ленты
    # loc = obj.get_location()
    # loc[2] = loc[2] - min_z + random.uniform(0.001, 0.01)
    # obj.set_location(loc)

def compute_bbox_from_segmap(segmap, category_id=1):
    """Из instance segmentation карты вычисляет bbox в пикселях (xyxy)."""
    mask = segmap == category_id
    if not mask.any():
        return None
    ys, xs = np.where(mask)
    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()
    return x1, y1, x2, y2


def bbox_to_yolo_line(bbox, img_w, img_h, class_id=0):
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2 / img_w
    cy = (y1 + y2) / 2 / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    return f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def main():
    random.seed(42)
    np.random.seed(42)

    model_paths = sorted(
        glob.glob(os.path.join(MODELS_DIR, "*.obj"))
        + glob.glob(os.path.join(MODELS_DIR, "*.stl"))
    )
    if not model_paths:
        raise RuntimeError(f"Не найдено моделей в {MODELS_DIR} (.obj/.stl)")

    print(f"Найдено моделей: {len(model_paths)}")

    for split in ["train", "val"]:
        os.makedirs(os.path.join(OUTPUT_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, "labels", split), exist_ok=True)

    conveyor, mat = build_scene_static()
    add_walls()
    frame_counter = 0

    for model_path in model_paths:
        model_name = os.path.splitext(os.path.basename(model_path))[0]
        print(f"--- Модель: {model_name} ---")

        for i in range(FRAMES_PER_MODEL):
            obj = load_model(model_path)
            randomize_pose(obj)

            for cam_name, cfg in CAMERA_CONFIGS.items():
                bproc.utility.reset_keyframes()
                cam2world = get_fixed_camera_pose(cfg)
                bproc.camera.add_camera_pose(cam2world)

                randomize_conveyor_material(mat)
                light = randomize_light()
            

                conveyor.enable_rigidbody(active=False, collision_shape="MESH")  # статичный пол
                obj.enable_rigidbody(active=True, collision_shape="CONVEX_HULL")
                bproc.object.simulate_physics_and_fix_final_poses(
                    min_simulation_time=1.0,
                    max_simulation_time=3.0,
                    check_object_interval=0.5,
                )


                bproc.renderer.enable_segmentation_output(
                    map_by=["category_id"], default_values={"category_id": 0}
                )
                bproc.renderer.set_max_amount_of_samples(32)  # меньше = быстрее рендер

                data = bproc.renderer.render()

                rgb = data["colors"][0]
                segmap = data["category_id_segmaps"][0]

                bbox = compute_bbox_from_segmap(segmap, category_id=1)

                split = "val" if random.random() < VAL_SPLIT else "train"
                fname = f"{model_name}_{i:04d}_{cam_name}"

                img_path = os.path.join(OUTPUT_DIR, "images", split, fname + ".png")
                label_path = os.path.join(OUTPUT_DIR, "labels", split, fname + ".txt")

                # У write_image может не быть прямого аналога в вашей версии
                # BlenderProc — тогда используйте imageio/cv2 напрямую (см. README)
                # import imageio
                save_rgb(img_path, rgb)

                if bbox is not None:
                    line = bbox_to_yolo_line(bbox, IMG_RES, IMG_RES, class_id=0)
                    with open(label_path, "w") as f:
                        f.write(line + "\n")
                else:
                    # объект не попал в кадр (например, вылетел за границу) —
                    # пустой label-файл, YOLO трактует это как "фон"
                    open(label_path, "w").close()

            # удаляем объект и свет перед следующей итерацией
            obj.delete()
            light.delete()

            frame_counter += 1
            if frame_counter % 20 == 0:
                print(f"  рендер {frame_counter} кадров...")

    # data.yaml для обучения YOLOv8
    yaml_content = f"""path: {os.path.abspath(OUTPUT_DIR)}
train: images/train
val: images/val
names:
  0: object
"""
    with open(os.path.join(OUTPUT_DIR, "data.yaml"), "w") as f:
        f.write(yaml_content)

    print(f"Готово. Всего кадров: {frame_counter}")
    print(f"data.yaml сохранён в {OUTPUT_DIR}/data.yaml")


if __name__ == "__main__":
    main()