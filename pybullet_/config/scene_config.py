# ============================================================================
# Конфигурация сцены. Все размеры в метрах, если не указано иное.
# Меняйте значения здесь — код трогать не нужно.
# ============================================================================

workzone:
  width: 6.0     # по X
  length: 10.0   # по Y

main_conveyor:
  length: 5.0
  width: 0.5
  height: 0.6          # высота ленты над полом
  belt_thickness: 0.02
  wall_height: 0.08
  wall_thickness: 0.01
  # Расположение центра ленты в рабочей зоне
  center: [0.0, 0.0]

# Вторая (доупаковочная) лента — включайте когда будете собирать эту ветку.
# enabled: false пока не используется в основном пайплайне.
repack_conveyor:
  enabled: false
  length: 2.0
  width: 0.5
  height: 0.6
  belt_thickness: 0.02
  wall_height: 0.08
  wall_thickness: 0.01
  center: [-1.5, 0.0]   # пример: сбоку от основной ленты

physics:
  gravity: -9.8
  fixed_time_step: 0.0041666667   # 1/240
  num_solver_iterations: 150       # увеличено с дефолтных 10 — устойчивый контакт
  num_sub_steps: 4
  contact_stiffness: 10000
  contact_damping: 50
  ccd_swept_sphere_radius: 0.01
  ccd_motion_threshold: 0.001

placement:
  spacing: 0.7          # расстояние между товарами по ТЗ, м
  drop_height: 0.03      # запас высоты объекта над лентой перед физическим довалом
  max_mass_kg: 20.0       # ограничение по ТЗ

belt_speed_mps: 1.0        # скорость ленты, м/с (для будущей анимации движения)
sorting_time_s: 0.7        # время на определение + сортировку одного товара

# ----------------------------------------------------------------------------
# Камеры. Три поста: camera_set_1 — определение круглого сечения (до основной
# ленты), camera_set_2 — определение габаритов (на основной ленте).
# Пока используется только camera_set_2 (enabled: true), camera_set_1 —
# заготовка под ветку доупаковки.
# eye/target в локальных координатах относительно центра соответствующей ленты
# по Y (0 = центр ленты по длине), абсолютные X/Z.
# ----------------------------------------------------------------------------
camera_sets:
  camera_set_2:
    enabled: true
    attached_to: main_conveyor
    y_position: -1.5   # где вдоль ленты стоит этот пост (относительно центра)
    img_size: 320
    fov: 55
    near_plane: 0.02
    far_plane: 2.0
    jitter_pos_m: 0.01
    jitter_deg: 3
    views:
      top:
        eye_offset: [0.0, 0.0, 0.55]
        target_offset: [0.0, 0.0, 0.05]
      front:
        eye_offset: [0.0, -0.45, 0.30]
        target_offset: [0.0, 0.0, 0.10]
      side:
        eye_offset: [0.45, 0.0, 0.20]
        target_offset: [0.0, 0.0, 0.10]

  camera_set_1:
    enabled: false
    attached_to: main_conveyor
    y_position: -2.2
    img_size: 320
    fov: 55
    near_plane: 0.02
    far_plane: 2.0
    jitter_pos_m: 0.01
    jitter_deg: 3
    views:
      top:
        eye_offset: [0.0, 0.0, 0.55]
        target_offset: [0.0, 0.0, 0.05]
      front:
        eye_offset: [0.0, -0.45, 0.30]
        target_offset: [0.0, 0.0, 0.10]
      side:
        eye_offset: [0.45, 0.0, 0.20]
        target_offset: [0.0, 0.0, 0.10]