# ============================================================================
# Список товаров для сцены. Чтобы убрать объект — удалите блок или поставьте
# enabled: false. Чтобы добавить — скопируйте блок и поправьте под новую модель.
#
# type: "mesh"  — реальная модель из Компаса (STL/OBJ), путь в mesh_path
# type: "box"   — примитивный бокс (для тестов без готовой модели), size_mm
#
# is_round_hint — ваша ЗАРАНЕЕ известная разметка (используется пока нет
# рабочего OpenCV-классификатора формы; после интеграции реальной детекции
# это поле можно использовать как ground truth для проверки точности).
#
# dims_mm — реальные габариты (Д x Ш x В), используются для проверки по
# порогам ТЗ (10x10x10 .. 450x320x320) независимо от того, что покажет CV.
# ============================================================================

objects:

  - name: obj_01_box_small
    enabled: true
    type: box
    size_mm: [80, 80, 80]
    mass_kg: 0.5
    is_round_hint: false
    color_rgba: [0.7, 0.5, 0.3, 1.0]

  - name: obj_02_box_medium
    enabled: true
    type: box
    size_mm: [300, 200, 150]
    mass_kg: 3.0
    is_round_hint: false
    color_rgba: [0.3, 0.6, 0.7, 1.0]

  - name: obj_03_box_large
    enabled: true
    type: box
    size_mm: [400, 400, 300]
    mass_kg: 12.0
    is_round_hint: false
    color_rgba: [0.8, 0.3, 0.3, 1.0]

  - name: obj_04_box_too_small
    enabled: true
    type: box
    size_mm: [5, 5, 5]           # меньше 10x10x10 -> "не подходит"
    mass_kg: 0.01
    is_round_hint: false
    color_rgba: [0.9, 0.9, 0.2, 1.0]

  - name: obj_05_box_too_large
    enabled: true
    type: box
    size_mm: [500, 350, 350]     # больше 450x320x320 -> "не подходит"
    mass_kg: 18.0
    is_round_hint: false
    color_rgba: [0.5, 0.2, 0.6, 1.0]

  # Пример подключения реальной модели из Компаса — раскомментируйте и
  # поправьте путь, когда модели будут разложены в папку models/.
  # ВАЖНО: имя файла и путь — только латиница, без пробелов (см. README).
  #
  # - name: obj_06_helmet
  #   enabled: true
  #   type: mesh
  #   mesh_path: "models/helmet.stl"
  #   mesh_scale: 0.001            # перевод мм -> м
  #   dims_mm: [220, 220, 250]     # реальные габариты для проверки по ТЗ
  #   mass_kg: 1.2
  #   is_round_hint: true
  #   color_rgba: [0.6, 0.6, 0.6, 1.0]