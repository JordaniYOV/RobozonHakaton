import blenderproc as bproc
import numpy as np
import os
import glob
import random
import shutil
import tempfile
import bpy
from mathutils import Vector

# # --- Colab paths ---
# BASE_DIR = "/content/drive/MyDrive/blenderproc_yolo"
# MODELS_DIR = os.path.join(BASE_DIR, "models")
# OUTPUT_DIR = os.path.join(BASE_DIR, "output")
# HDRI_DIR = os.path.join(BASE_DIR, "hdri")
# DISTRACTORS_DIR = os.path.join(BASE_DIR, "distractors")

# os.makedirs(OUTPUT_DIR, exist_ok=True)
# os.makedirs(HDRI_DIR, exist_ok=True)
# os.makedirs(DISTRACTORS_DIR, exist_ok=True)

# # ----------------------------------------------------------------------------
# # НАСТРОЙКИ
# # ----------------------------------------------------------------------------
# prefs = bpy.context.preferences.addons['cycles'].preferences
# prefs.refresh_devices()
# bproc.renderer.set_render_devices(
#     use_only_cpu=False,
#     desired_gpu_device_type="CUDA",
#     desired_gpu_ids=[0]
# )
# # Если хотите ещё быстрее и меньше шума при 32 семплах:
# bproc.renderer.set_noise_threshold(0.01)


MODELS_DIR = "blender_/models"
OUTPUT_DIR = "blender_/dataset"
HDRI_DIR = "blender_/hdri"
DISTRACTORS_DIR = "blender_/distractor"
FRAMES_PER_MODEL = 1
VAL_SPLIT = 0.15
IMG_RES = 640
LIGHT_ENERGY_BASE = 5

TABLE_WIDTH = 0.50
TABLE_LENGTH = 4.20
TABLE_HEIGHT = 0.02

BOX_WIDTH = 0.50
BOX_LENGTH = 0.70
BOX_HEIGHT = 1.00
BOX_WALL_THICKNESS = 0.02

BORDER_HEIGHT = 0.05
BORDER_THICKNESS = 0.005

# Разнообразные цвета стола (не только серый)
TABLE_COLORS = [
    (0.25, 0.22, 0.18, 1.0),   # темное дерево
    (0.45, 0.40, 0.35, 1.0),   # светлое дерево
    (0.55, 0.55, 0.55, 1.0),   # серый металл
    (0.15, 0.15, 0.15, 1.0),   # черный матовый
    (0.70, 0.65, 0.55, 1.0),   # бежевый
    (0.35, 0.30, 0.25, 1.0),   # орех
    (0.60, 0.55, 0.50, 1.0),   # клен
    (0.20, 0.25, 0.30, 1.0),   # темно-синий
]

RUBBER_COLORS = [
    (0.08, 0.08, 0.08, 1.0),
    (0.12, 0.12, 0.12, 1.0),
    (0.06, 0.06, 0.06, 1.0),
    (0.10, 0.10, 0.10, 1.0),
    (0.09, 0.09, 0.10, 1.0),
    (0.11, 0.10, 0.09, 1.0),
]

# ----------------------------------------------------------------------------
# ОЧИСТКА КЭША
# ----------------------------------------------------------------------------

def clear_blenderproc_cache():
    temp_dir = tempfile.gettempdir()
    for bp_temp in glob.glob(os.path.join(temp_dir, "blender_proc_*")):
        try:
            shutil.rmtree(bp_temp)
            print(f"  Очищен кэш: {os.path.basename(bp_temp)}")
        except:
            pass

# ----------------------------------------------------------------------------
# КОНФИГУРАЦИЯ КАМЕР
# ----------------------------------------------------------------------------

CAMERA_CONFIGS = {
    "top": {
        "location": (0, 0, 0.7),
        "look_at": (0, 0, 0),
        "jitter_pos": 0.02,
        "jitter_deg": 2.0,
        "placed": "top",
        "fov": 60
    },
    "front": {
        "location": (0, -1.45, 0.389),
        "look_at": (0, 0, 0),
        "jitter_pos": 0.02,
        "jitter_deg": 2.0,
        "placed": "front",
        "fov": 30
    },
    "side_left": {
        "location": (0.389, 0.700, 0.389),
        "look_at": (0, 0, 0),
        "jitter_pos": 0.02,
        "jitter_deg": 2.0,
        "placed": "side_left",
        "fov": 60
    },
    "side_right": {
        "location": (-0.389, -0.700, 0.389),
        "look_at": (0, 0, 0),
        "jitter_pos": 0.02,
        "jitter_deg": 2.0,
        "placed": "side_right",
        "fov": 60
    },
}


def get_fixed_camera_pose(cfg):
    loc = np.array(cfg["location"]) + np.random.uniform(
        -cfg["jitter_pos"], cfg["jitter_pos"], 3
    )

    if cfg["placed"] == "top":
        forward = np.array([0.0, 0.0, -1.0])
        jitter_rad = np.radians(cfg["jitter_deg"])
        bproc.camera.set_intrinsics_from_blender_params(
            lens=np.radians(cfg["fov"]),
            lens_unit="FOV"
        )
        rotation = bproc.camera.rotation_from_forward_vec(
            forward,
            inplane_rot=random.uniform(-jitter_rad, jitter_rad)
        )
    else:
        poi = np.array(cfg["look_at"]) + np.random.uniform(
            -cfg["jitter_pos"] * 0.5, cfg["jitter_pos"] * 0.5, 3
        )
        jitter_rad = np.radians(cfg["jitter_deg"])
        bproc.camera.set_intrinsics_from_blender_params(
            lens=np.radians(cfg["fov"]),
            lens_unit="FOV"
        )
        rotation = bproc.camera.rotation_from_forward_vec(
            poi - loc,
            inplane_rot=random.uniform(-jitter_rad, jitter_rad)
        )

    return bproc.math.build_transformation_mat(loc, rotation)


# ----------------------------------------------------------------------------
# МАТЕРИАЛЫ
# ----------------------------------------------------------------------------

def create_and_assign_material(obj, color, roughness=0.9, metallic=0.0):
    mat = bproc.material.create(f"mat_{obj.get_name()}_{random.randint(0, 999999)}")
    mat.set_principled_shader_value("Base Color", color)
    mat.set_principled_shader_value("Roughness", roughness)
    mat.set_principled_shader_value("Metallic", metallic)
    obj.replace_materials(mat)
    return mat


def create_rubber_material(obj):
    color = random.choice(RUBBER_COLORS)
    return create_and_assign_material(obj, color, roughness=random.uniform(0.85, 0.98), metallic=0.0)

def add_procedural_noise_texture(mat, obj):
    nodes = mat.blender_obj.node_tree.nodes
    links = mat.blender_obj.node_tree.links
    
    noise = nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = random.uniform(5, 50)
    
    principled = nodes.get('Principled BSDF')
    links.new(noise.outputs['Fac'], principled.inputs['Roughness'])

def create_object_material(obj):
    # Более темные цвета для объектов
    color = (random.uniform(0.05, 0.9), random.uniform(0.05, 0.9), random.uniform(0.05, 0.9), 1.0)
    # Меньше specular
    mat = bproc.material.create(f"mat_{obj.get_name()}_{random.randint(0, 999999)}")
    mat.set_principled_shader_value("Base Color", color)
    mat.set_principled_shader_value("Roughness", random.uniform(0.05, 0.95))
    metallic = random.uniform(0.0, 1.0) if random.random() < 0.4 else 0.0
    mat.set_principled_shader_value("Metallic", metallic)

    if random.random() < 0.5:
        add_procedural_noise_texture(mat, obj)

    obj.replace_materials(mat)
    return mat


def create_table_material(obj):
    color = random.choice(TABLE_COLORS)
    rough = random.uniform(0.5, 0.95)
    metal = random.uniform(0.0, 0.2)
    return create_and_assign_material(obj, color, roughness=rough, metallic=metal)

def create_frame_material(frames: list):
    color = random.choice(RUBBER_COLORS)
    rough = random.uniform(0.8, 0.95)
    metal = random.uniform(37, 50)
    frames_mat = []
    for f in frames:
        frames_mat.append(create_and_assign_material(f, color, roughness=rough, metallic=metal))
    return frames_mat

# ----------------------------------------------------------------------------
# НЕВИДИМОСТЬ
# ----------------------------------------------------------------------------

def make_invisible(obj):
    blender_obj = obj.blender_obj
    blender_obj.hide_render = True
    blender_obj.visible_camera = False
    blender_obj.visible_diffuse = False
    blender_obj.visible_glossy = False
    blender_obj.visible_transmission = False
    blender_obj.visible_volume_scatter = False
    blender_obj.visible_shadow = False

    if hasattr(blender_obj, 'cycles_visibility'):
        blender_obj.cycles_visibility.camera = False
        blender_obj.cycles_visibility.diffuse = False
        blender_obj.cycles_visibility.glossy = False
        blender_obj.cycles_visibility.transmission = False
        blender_obj.cycles_visibility.scatter = False
        blender_obj.cycles_visibility.shadow = False


# ----------------------------------------------------------------------------
# СЦЕНА
# ----------------------------------------------------------------------------

def build_invisible_box():
    walls = []
    hw = BOX_WIDTH / 2
    hl = BOX_LENGTH / 2
    hh = BOX_HEIGHT / 2
    t = BOX_WALL_THICKNESS / 2

    # ПОЛ (видимый) — разнообразная текстура
    floor = bproc.object.create_primitive("CUBE")
    floor.set_scale([hw, TABLE_LENGTH / 2, TABLE_HEIGHT / 2])
    floor.set_location([0, 0, -TABLE_HEIGHT / 2])
    floor.set_cp("category_id", 0)
    floor.enable_rigidbody(active=False, collision_shape="BOX")
    create_table_material(floor)
    walls.append(floor)

    # ПОТОЛОК (невидимый)
    ceiling = bproc.object.create_primitive("CUBE")
    ceiling.set_scale([hw, hl, t])
    ceiling.set_location([0, 0, BOX_HEIGHT])
    ceiling.set_cp("category_id", 0)
    ceiling.enable_rigidbody(active=False, collision_shape="BOX")
    make_invisible(ceiling)
    walls.append(ceiling)

    # ЗАДНЯЯ стена
    back_wall = bproc.object.create_primitive("CUBE")
    back_wall.set_scale([hw, t, hh])
    back_wall.set_location([0, hl, hh])
    back_wall.set_cp("category_id", 0)
    back_wall.enable_rigidbody(active=False, collision_shape="BOX")
    make_invisible(back_wall)
    walls.append(back_wall)

    # ПЕРЕДНЯЯ стена
    front_wall = bproc.object.create_primitive("CUBE")
    front_wall.set_scale([hw, t, hh])
    front_wall.set_location([0, -hl, hh])
    front_wall.set_cp("category_id", 0)
    front_wall.enable_rigidbody(active=False, collision_shape="BOX")
    make_invisible(front_wall)
    walls.append(front_wall)

    # ЛЕВАЯ стена
    left_wall = bproc.object.create_primitive("CUBE")
    left_wall.set_scale([t, hl, hh])
    left_wall.set_location([-hw, 0, hh])
    left_wall.set_cp("category_id", 0)
    left_wall.enable_rigidbody(active=False, collision_shape="BOX")
    make_invisible(left_wall)
    walls.append(left_wall)

    # ПРАВАЯ стена
    right_wall = bproc.object.create_primitive("CUBE")
    right_wall.set_scale([t, hl, hh])
    right_wall.set_location([hw, 0, hh])
    right_wall.set_cp("category_id", 0)
    right_wall.enable_rigidbody(active=False, collision_shape="BOX")
    make_invisible(right_wall)
    walls.append(right_wall)

    return walls

def create_laser(loc: list[float], rotation: list[float]):
    laser = bproc.types.Light()
    laser.set_type("AREA")
    laser.set_energy(150)              # сильно меньше 200 — подберите экспериментально
    laser.set_color([1.0, 0.05, 0.05])

    light_data = bpy.data.lights[laser.blender_obj.data.name]
    light_data.shape = 'RECTANGLE'
    light_data.size = 0.7             # длина полосы вдоль объекта
    light_data.size_y = 0.001          # узкая ширина — тонкая линия
    light_data.spread = np.radians(0.01) # ограничивает угол излучения (Blender 2.9+),
                                        # делает свет более направленным, а не всесторонним

    laser.set_location(loc)
    laser.set_rotation_euler(rotation)


def build_visible_borders():
    borders = []
    hw = TABLE_WIDTH / 2
    hl = 0.35
    bt = BORDER_THICKNESS / 2
    bh = BORDER_HEIGHT / 2

    mbl = TABLE_LENGTH / 2
    mbh = BORDER_HEIGHT / 1.9

    borders_spec = [
        ([hw, bt, bh], [0, -hl, bh]), 
        ([hw, bt, bh], [0, hl, bh]),
        ([hw, bt, bh], [0, 0.7, bh]), 
        ([hw, bt, bh], [0, 1.4, bh]), 
        ([hw, bt, bh], [0, 2.1, bh]),
        ([bt, mbl, mbh], [-hw, 0, mbh]), 
        ([bt, mbl, mbh], [hw, 0, mbh])
    ]
    for scale, location in borders_spec: 
        border = bproc.object.create_primitive("CUBE")
        border.set_scale(scale)
        border.set_location(location)
        border.set_cp("category_id", 0)
        border.enable_rigidbody(active=False, collision_shape="BOX")
        create_rubber_material(border)
        borders.append(border)

    return borders


def set_hdri_background():
    """Устанавливает случайный HDRi фон или темный градиент."""
    hdri_files = glob.glob(os.path.join(HDRI_DIR, "*.hdr")) + glob.glob(os.path.join(HDRI_DIR, "*.exr"))

    print(f"Найдено HDRi: {len(hdri_files)}")
    if hdri_files:
        print(f"HDRi файлы: {hdri_files}")

    if hdri_files:
        hdri_path = random.choice(hdri_files)
        abs_path = os.path.abspath(hdri_path)
        print(f"Выбран HDRi: {os.path.basename(hdri_path)}")
        print(f"Абсолютный путь: {abs_path}")
        print(f"Файл существует: {os.path.exists(abs_path)}")

        try:
            # Проверяем, что файл читается
            with open(abs_path, 'rb') as f:
                header = f.read(10)
                print(f"Заголовок файла: {header}")

            # Загружаем через BlenderProc
            bproc.world.set_world_background_hdr_img(abs_path)
            bpy.data.worlds["World"].node_tree.nodes["Environment Texture"].texture_mapping.rotation[2] = random.uniform(0, 2*np.pi)
            # и случайную яркость окружения
            bproc.world.set_world_background_hdr_img(abs_path, strength=random.uniform(0.5, 1.5))
            print(f"  ✓ HDRi фон успешно установлен: {os.path.basename(hdri_path)}")
            return True
        except Exception as e:
            import traceback
            print(f"  ✗ Не удалось загрузить HDRi: {e}")
            traceback.print_exc()
    else:
        print("  ! Нет HDRi файлов в папке, используем fallback фон")

    # Fallback: случайный темный фон
    # bg_color = np.random.uniform([0.02, 0.02, 0.02], [0.20, 0.20, 0.20])
    # bproc.world.set_world_background_color(bg_color)
    # print(f"  Сплошной фон: {bg_color}")
    return False

def create_frame():
    
    posts = [
        # 2 стойки (высота 0.5 м, толщина 6 см)
        ([-0.70, 0, 0], [0.02, 0.34, 0.72]),
        ([ 0.70, 0, 0], [0.02, 0.34, 0.72]),
        # верхняя и нижняя перекладина\
        ([0, 0, 0.70], [0.70, 0.34, 0.02]),
        ([0, 0, -0.70], [0.70, 0.34, 0.02])
    ]
    frames = []
    for pos, scale in posts:
        frames.append(bproc.object.create_primitive('CUBE', scale=scale, location=pos))

    create_frame_material(frames)

def build_scene_static():
    bproc.init()

    print("=== Инициализация сцены ===")

    try:
        bpy.context.scene.view_settings.view_transform = "Standard"
        print("  ✓ view_transform установлен")
    except Exception as e:
        print(f"  ✗ Не удалось задать view_transform: {e}")

    # Проверка папки HDRI
    if os.path.exists(HDRI_DIR):
        print(f"  Папка HDRI существует: {HDRI_DIR}")
        hdri_count = len(glob.glob(os.path.join(HDRI_DIR, "*.hdr")))
        print(f"  HDRi файлов в папке: {hdri_count}")
    else:
        print(f"  ! Папка HDRI не найдена: {HDRI_DIR}")
        print(f"  Создаю папку...")
        os.makedirs(HDRI_DIR, exist_ok=True)

    box_walls = build_invisible_box()
    visible_borders = build_visible_borders()
    create_frame()
    bproc.camera.set_resolution(IMG_RES, IMG_RES)
    return box_walls, visible_borders


# ----------------------------------------------------------------------------
# СВЕТ — случайный и вариативный
# ----------------------------------------------------------------------------

def randomize_light():
    lights = []

    # Главный свет (AREA) — случайное положение и цвет
    main_light = bproc.types.Light()
    main_light.set_type("AREA")
    main_light.set_location([
        random.uniform(-0.5, 0.5),
        random.uniform(-0.5, 0.5),
        random.uniform(3.0, 5.0)
    ])
    main_light.set_rotation_euler([
        random.uniform(-0.2, 0.2),
        random.uniform(-0.2, 0.2),
        random.uniform(-0.1, 0.1)
    ])
    main_light.set_energy(random.uniform(LIGHT_ENERGY_BASE * 0.5, LIGHT_ENERGY_BASE * 1.0))
    # Случайный цвет света (теплый/холодный)
    temp = random.uniform(0.9, 1.0)
    main_light.set_color([temp, temp * random.uniform(0.95, 1.0), temp * random.uniform(0.9, 1.0)])
    lights.append(main_light)

    # Fill light 1
    fill_light = bproc.types.Light()
    fill_light.set_type("AREA")
    fill_light.set_location([
        -0.1, 0, 0.70
])
    fill_light.set_rotation_euler([
        0, 0, 0
    ])
    fill_light.set_energy(random.uniform(LIGHT_ENERGY_BASE * 0.3, LIGHT_ENERGY_BASE * 0.7))
    lights.append(fill_light)

    # Fill light 2
    fill_light2 = bproc.types.Light()
    fill_light2.set_type("AREA")
    fill_light2.set_location([
        0.1, 0, 0.7
    ])
    fill_light2.set_rotation_euler([
        0, 0, 0
    ])
    fill_light2.set_energy(random.uniform(LIGHT_ENERGY_BASE * 0.3, LIGHT_ENERGY_BASE * 0.7))
    lights.append(fill_light2)

    # Fill light 2
    fill_light3 = bproc.types.Light()
    fill_light3.set_type("AREA")
    fill_light3.set_location([
        0.35, 0, 0.35
    ])
    fill_light3.set_rotation_euler([
        0, 0, 0
    ])
    fill_light3.set_energy(random.uniform(LIGHT_ENERGY_BASE * 0.3, LIGHT_ENERGY_BASE * 0.7))
    lights.append(fill_light3)
    
    # Fill light 2
    fill_light4 = bproc.types.Light()
    fill_light4.set_type("AREA")
    fill_light4.set_location([
        -0.35, 0, 0.35
    ])
    fill_light4.set_rotation_euler([
        0, 0, 0
    ])
    fill_light4.set_energy(random.uniform(LIGHT_ENERGY_BASE * 0.3, LIGHT_ENERGY_BASE * 0.7))
    lights.append(fill_light4)
    return lights


def get_background_info():
    """Получает информацию о текущем фоне."""
    try:
        # BlenderProc не имеет прямого API для получения фона, но мы можем вывести из настроек
        return "Фон: настроен в set_hdri_background()"
    except Exception as e:
        return f"Ошибка получения информации о фоне: {e}"

# ----------------------------------------------------------------------------
# ПОСТОБРАБОТКА — имитация реальной камеры
# ----------------------------------------------------------------------------

def apply_postprocessing(rgb):
    """Применяет шум, размытие, изменение яркости/контраста."""
    # Гауссов шум
    if random.random() < 0.6:
        noise = np.random.normal(0, random.uniform(0.01, 0.04), rgb.shape)
        rgb = np.clip(rgb + noise, 0, 1)

    # Случайная яркость/контраст
    brightness = random.uniform(0.85, 1.15)
    contrast = random.uniform(0.9, 1.1)
    rgb = np.clip((rgb - 0.5) * contrast + 0.5 + (brightness - 1) * 0.1, 0, 1)

    # Случайное размытие (мягкое)
    if random.random() < 0.3:
        from scipy.ndimage import gaussian_filter
        sigma = random.uniform(0.3, 0.8)
        for c in range(3):
            rgb[:,:,c] = gaussian_filter(rgb[:,:,c], sigma=sigma)

    # Хроматические аберрации (легкие)
    if random.random() < 0.2:
        shift = random.randint(1, 2)
        rgb[:,:,0] = np.roll(rgb[:,:,0], shift, axis=1)
        rgb[:,:,2] = np.roll(rgb[:,:,2], -shift, axis=1)

    # Vignette (затемнение по краям)
    if random.random() < 0.4:
        h, w = rgb.shape[:2]
        y, x = np.ogrid[:h, :w]
        center_y, center_x = h/2, w/2
        dist = np.sqrt((x - center_x)**2 + (y - center_y)**2)
        max_dist = np.sqrt(center_x**2 + center_y**2)
        vignette = 1 - (dist / max_dist) * random.uniform(0.1, 0.3)
        rgb = rgb * vignette[:,:,np.newaxis]

    return np.clip(rgb, 0, 1)


# ----------------------------------------------------------------------------
# СОХРАНЕНИЕ
# ----------------------------------------------------------------------------

def save_rgb(img_path, rgb):
    import imageio.v2 as imageio

    # rgb уже float 0-1 после обработки
    rgb = np.clip(rgb, 0, 0.9)

    # Конвертируем 0-1 в 0-255 uint8
    rgb_uint8 = (rgb * 255).astype(np.uint8)

    # Сохраняем с альфа-каналом (поддержка прозрачности)
    if rgb.shape[2] == 4:  # RGBA
        imageio.imwrite(img_path, rgb_uint8, pnginfo=None, compress_level=6)
    else:
        imageio.imwrite(img_path, rgb_uint8)


# ----------------------------------------------------------------------------
# МОДЕЛЬ
# ----------------------------------------------------------------------------

def load_model(path):
    objs = bproc.loader.load_obj(path)
    obj = objs[0] if isinstance(objs, list) else objs
    obj.set_cp("category_id", 1)
    obj.set_scale([0.001, 0.001, 0.001])
    create_object_material(obj)
    return obj


def randomize_pose(obj):
    margin = 0.05
    obj.set_location([
        random.uniform(-TABLE_WIDTH / 2 + margin, TABLE_WIDTH / 2 - margin),
        random.uniform(-0.70 / 2 + margin, 0.70 / 2 - margin),
        random.uniform(0.03, 0.10)  # разная высота падения
    ])
    obj.set_rotation_euler([
        random.uniform(0, 2 * np.pi),
        random.uniform(0, 2 * np.pi),
        random.uniform(0, 2 * np.pi),
    ])


# ----------------------------------------------------------------------------
# BBOX
# ----------------------------------------------------------------------------

def compute_bbox_from_segmap(segmap, category_id=1):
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

# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------

def get_camera_intrinsics():
    """Вручную из bpy, если BlenderProc не выдал."""
    cam = bpy.data.objects['Camera']  # имя вашей камеры
    cam_data = cam.data
    
    scene = bpy.context.scene
    W = scene.render.resolution_x
    H = scene.render.resolution_y
    
    # Фокусное расстояние в пикселях
    focal_px = cam_data.lens * W / cam_data.sensor_width
    
    K = np.array([
        [focal_px, 0,        W / 2],
        [0,        focal_px, H / 2],
        [0,        0,        1    ]
    ], dtype=np.float32)
    
    return K

def main():
    print("Очистка кэша BlenderProc...")
    clear_blenderproc_cache()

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

    box_walls, visible_borders = build_scene_static()
    frame_counter = 0

    # create_laser(loc=[-0.500, 0.750, -0.350], rotation=[0.05, 0.05, 0.15])
    # create_laser(loc=[0.500, 0.750, 0.350], rotation=[-0.05, -0.05, 0.15])
    create_laser(loc=[0, -0.70, 0.70], rotation=[-(np.radians(15)), 0, 0])
  

    for model_path in model_paths:
        model_name = os.path.splitext(os.path.basename(model_path))[0]
        print(f"--- Модель: {model_name} ---")

        for i in range(FRAMES_PER_MODEL):
            set_hdri_background()
            obj = load_model(model_path)
            randomize_pose(obj)
            for cam_name, cfg in CAMERA_CONFIGS.items():
                bproc.utility.reset_keyframes()
                cam2world = get_fixed_camera_pose(cfg)
                bproc.camera.add_camera_pose(cam2world)

                # ФИЗИКА
                obj.enable_rigidbody(active=True, collision_shape="CONVEX_HULL")

                bproc.object.simulate_physics_and_fix_final_poses(
                    min_simulation_time=2.0,
                    max_simulation_time=3.0,
                    check_object_interval=0.5,
                )

                # Проверяем позицию после физики
                loc = obj.get_location()
                print(f"  После физики: {model_name} loc={loc}")

                print(f"  Фон: HDRi установлен в set_hdri_background()")

                if loc[2] < 0 or abs(loc[0]) > TABLE_WIDTH/2 or abs(loc[1]) > TABLE_LENGTH/2:
                    print(f"  !!! Объект вылетел/провалился, исправляю")
                    obj.set_location([
                        random.uniform(-0.05, 0.05),
                        random.uniform(-0.05, 0.05),
                        0.02
                    ])
                    obj.set_rotation_euler([0, 0, random.uniform(0, 2*np.pi)])

                light = randomize_light()

                bproc.renderer.enable_segmentation_output(
                    map_by=["category_id"], default_values={"category_id": 0}
                )
                bproc.renderer.set_max_amount_of_samples(random.randint(16, 64))

                bpy.context.scene.render.engine = 'CYCLES'

                cycles = bpy.context.scene.cycles
                cycles.samples = 64
                cycles.use_denoising = True
                cycles.device = 'CPU'
                bpy.context.scene.cycles.film_exposure = 0.8

                bpy.context.scene.view_settings.view_transform = 'Filmic'
                bpy.context.scene.view_settings.look = 'High Contrast'


                data = bproc.renderer.render()

                rgb = data["colors"][0]
                segmap = data["category_id_segmaps"][0]

                # Проверка значений
                print(f"  RGB dtype={rgb.dtype}, min={rgb.min()}, max={rgb.max()}, mean={rgb.mean():.1f}")

                # BlenderProc возвращает uint8 (0-255) - конвертируем в float (0-1)
                rgb = rgb.astype(float) / 255.0

                # Ограничиваем до 0.9 (чтобы не было полных белых)
                rgb = np.clip(rgb, 0, 0.9)

                print(f"  RGB после обрезки: min={rgb.min():.3f}, max={rgb.max():.3f}")

                # Постобработка!
                rgb = apply_postprocessing(rgb)

                bbox = compute_bbox_from_segmap(segmap, category_id=1)

                split = "val" if random.random() < VAL_SPLIT else "train"
                fname = f"{model_name}_{i:04d}_{cam_name}"
                img_path = os.path.join(OUTPUT_DIR, "images", split, fname + ".png")
                label_path = os.path.join(OUTPUT_DIR, "labels", split, fname + ".txt")


                save_rgb(img_path, rgb)

                # Чистим
                for l in light:
                    l.delete()
            
                if bbox is not None:
                    line = bbox_to_yolo_line(bbox, IMG_RES, IMG_RES, class_id=0)
                    with open(label_path, "w") as f:
                        f.write(line + "\n")
                else:
                    print(f"  ВНИМАНИЕ: объект {model_name} не найден в segmap для {cam_name}!")
                    open(label_path, "w").close()

            obj.delete()

            frame_counter += 1
            if frame_counter % 20 == 0:
                print(f"  рендер {frame_counter} кадров...")

    yaml_content = f"""path: {os.path.abspath(OUTPUT_DIR)}
train: images/train
val: images/val
names:
  0: object
"""
    with open(os.path.join(OUTPUT_DIR, "data.yaml"), "w") as f:
        f.write(yaml_content)

    print(f"Готово. Всего кадров (три проекции: сверху, сбоку, спереди): {frame_counter * 3}")
    print(f"data.yaml сохранён в {OUTPUT_DIR}/data.yaml")


if __name__ == "__main__":
    main()