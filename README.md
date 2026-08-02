# Robozon Sorting System

Система сортировки объектов на конвейере с физической симуляцией в MuJoCo и генерацией датасета для обучения.

## 📁 Структура проекта

```
RobozonHakaton/
├── mujoco_/                          # MuJoCo физическая симуляция
│   ├── main.py                       # Точка входа
│   ├── config/
│   │   └── conveyor_conf.py          # Конфигурация конвейера
│   └── pipeline/
│       ├── conveyor_builder.py      # Построение конвейера
│       ├── object_spawner.py         # Спавн объектов
│       ├── scanning_frame.py         # Сканирующая рамка
│       └── shape_detector.py         # Детекция формы
│
├── blender_/                         # Генерация датасета для YOLO
│   ├── generate_dataset.py           # Основной скрипт
│   ├── models/                       # STL/OBJ модели
│   ├── dataset/                      # Сгенерированный датасет
│   ├── hdri/                         # HDRi фоны
│   └── distractor/                   # Декорации
│
├── check_model.py                    # Конвертация STL
├── run.ipynb                         # Jupyter ноутбук
└── MUJOCO_LOG.TXT                    # Логи симуляции

.venv_bds/     # Виртуальное окружение для BlenderProc
.venv_mjc/     # Виртуальное окружение для MuJoCo
```

## ⚙️ Установка

### Шаг 1: Создание виртуальных окружений

```bash
# Виртуальное окружение для MuJoCo (mjc)
python -m venv .venv_mjc
.\.venv_mjc\Scripts\activate
pip install -r mujoco_requirements.txt

# Виртуальное окружение для BlenderProc (bds)
python -m venv .venv_bds
.\.venv_bds\Scripts\activate
pip install -r blenderproc_requirements.txt
```

### Шаг 2: Настройка зависимостей

**mujoco_requirements.txt:**
```
mujoco>=3.0.0
numpy>=1.24.0
imageio>=2.9.0
imageio-ffmpeg>=0.4.0
pyyaml>=6.0
```

**blenderproc_requirements.txt:**
```
blenderproc>=3.3.0
numpy>=1.24.0
scipy>=1.10.0
imageio>=2.9.0
```

### Шаг 3: Настройка Blender

1. Установите Blender 3.6+ (рекомендуется 3.6 или 4.0)
2. Настройте BlenderProc:
   ```bash
   blenderproc install
   ```

### Шаг 4: Дополнительные зависимости

```bash
# MuJoCo
.\.venv_mjc\Scripts\activate
pip install matplotlib trimesh stl

# BlenderProc (если нужно)
.\.venv_bds\Scripts\activate
pip install --upgrade pip
```

## 🚀 Запуск

### MuJoCo симуляция

#### Интерактивный режим
```bash
# Активируйте окружение MuJoCo
.\.venv_mjc\Scripts\activate

# Запуск с 3D-вьюером
python mujoco_/main.py
```

#### Рендер видео
```bash
# Запуск в headless режиме (без окна)
python mujoco_/main.py --mode video
```

#### Настройка параметров конвейера
```bash
# Длина/ширина ленты
python mujoco_/main.py --length 5.0 --width 0.5

# Скорость ленты
python mujoco_/main.py --speed 0.5

# Расстояние между разделителями
python mujoco_/main.py --spacing 0.70

# Наклон конвейера (градусы)
python mujoco_/main.py --incline 5

# Добавление своих STL моделей
python mujoco_/main.py --stl models/my_part.stl

# Полные опции
python mujoco_/main.py --help
```

### Генерация датасета для YOLO

```bash
# Активируйте окружение BlenderProc
.\.venv_bds\Scripts\activate

# Запуск генерации
python blender_/generate_dataset.py
```

### Список доступных моделей

```bash
# Посмотреть модели в папке
dir blender_/models
```

## 📝 Использование STL моделей

### Добавление новых моделей
1. Поместите STL/OBJ файлы в `blender_/models/`
2. Перезапустите генерацию датасета

### Конвертация STL формата
Если при запуске MuJoCo возникает ошибка с STL:
```bash
python check_model.py
```

Этот скрипт автоматически конвертирует ASCII STL в бинарный формат.

## 🎯 Как работает система

### MuJoCo симуляция

1. **Конвейер**: Статичная лента с движущимися объектами
2. **Разделители**: Mocap-тела, двигающиеся вдоль конвейера
3. **Спавн**: Объекты появляются с интервалом `divider_spacing / belt_speed`
4. **Контроль физики**: BeltController гасит вращение и задаёт скорость

### Детекция формы (в разработке)

1. **4 камеры**: Top, Front, Side-Left, Side-Right
2. **Сканирующая рамка**: Невидимая рамка для лучшей детекции OpenCV
3. **Сортировка**: Две категории — "с кругом" и "без круга"
4. **Метод**: Вычисление circularity через отношение периметра к площади

### Ограничения

❌ **Лазерная триангуляция**: MuJoCo не поддерживает, поэтому используется 4 камеры
❌ **Supervision**: Не используется, только OpenCV
❌ **YOLO**: не исползьуеться, не хватает ресурсов для генерации датасета и обучения

### Визуализация

⚠️ **Визуализация не завершена**: В данный момент симуляция показывает только движение объектов и сортировку по сечению

## 🔧 Конфигурация

### Конвейер (mujoco_/config/conveyor_conf.py)

```yaml
conveyers_configs:
  - length: 4.0              # Длина ленты (м)
    width: 0.5               # Ширина ленты (м)
    divider_spacing: 0.70    # Расстояние между разделителями (м)
    incline_deg: 0           # Угол наклона (градусы)
    divider_loop: true       # Зацикливание разделителей

belt_speed: 0.3             # Скорость ленты (м/с)
belt_drag_kp: 15.0          # Сопротивление
freeze_rotation_on_belt: true  # Блокировка вращения
```

### Камеры (определяются в коде)

| Камера | Расположение | FOV |
|--------|--------------|-----|
| Top | (0, 0, 0.7) | 60° |
| Front | (0, -1.45, 0.389) | 30° |
| Side-Left | (0.389, 0.700, 0.389) | 60° |
| Side-Right | (-0.389, -0.700, 0.389) | 60° |

## 📊 Результаты

### MuJoCo симуляция
- Видео сохраняется как `conveyor.mp4` (режим video)
- Рендеринг 30 FPS

### BlenderProc датасет
- Структура: `blender_/dataset/images/{train,val}/` и `labels/{train,val}/`
- 3 кадра на объект (top, front, side)
- Train/val split: 85%/15%

## 🐛 Возможные проблемы

### Ошибка "Failed to load STL"
```bash
# Конвертируйте STL в бинарный формат
python check_model.py
```

### BlenderProc не устанавливается
```bash
# Установите Blender отдельно
# Скачать: https://www.blender.org/download/

# Затем установите BlenderProc
blenderproc install
```

### MuJoCo видео не создаётся
```bash
# Установите imageio и imageio-ffmpeg
pip install imageio imageio-ffmpeg
```

## 📚 Дополнительные команды

### Jupyter Notebook
```bash
.\.venv_mjc\Scripts\activate
jupyter notebook run.ipynb
```

### Проверка модели
```bash
python check_model.py
```

### Просмотр логов
```bash
type MUJOCO_LOG.TXT
```

## 🎨 Добавление новых функций

### MuJoCo
- Изменить `mujoco_/config/conveyor_conf.py` для параметров
- Добавить STL в `blender_/models/`
- Редактировать `mujoco_/main.py` для логики детекции

### BlenderProc
- Редактировать `blender_/generate_dataset.py`
- Добавить новые материалы в `build_scene_static()`
- Настроить камеры в `CAMERA_CONFIGS`



Для вопросов и предложений обращайтесь в репозиторий проекта.