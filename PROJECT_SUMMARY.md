# Robozon Sorting System - Project Summary

## Обзор проекта

Система сортировки объектов на конвейере с физической симуляцией в MuJoCo и генерацией синтетических данных для обучения YOLO.

## 🎯 Основные функции

### MuJoCo Симуляция
- ✅ Физическая симуляция конвейера
- ✅ Движение объектов с BeltController
- ✅ Разделители (DividerController) с зацикливанием
- ✅ Спавн объектов (ObjectSpawner)
- ✅ 4 камеры для детекции

### Shape Detection
- ⚠️ В разработке
- 4 камеры: Top, Front, Side-Left, Side-Right
- Детекция круглого сечения (circularity)
- Две категории: "с кругом" и "без круга"

### Ограничения
- ❌ Лазерная триангуляция — не поддерживается MuJoCo
- ❌ Supervision — не используется
- ❌ YOLO — необходим датасет
- ⚠️ Визуализация не завершена

## 📦 Структура

```
RobozonHakaton/
├── README.md                    — полный документ
├── QUICKSTART.md                — быстрый старт
├── EXAMPLES.md                  — примеры команд
├── MUJOCO_LOG.TXT              — логи симуляции
├── run.ipynb                   — Jupyter ноутбук
├── check_model.py              — конвертация STL
│
├── mujoco_/                     # MuJoCo
│   ├── main.py                 # точка входа
│   ├── config/
│   │   └── conveyor_conf.py    # конфигурация
│   └── pipeline/               # компоненты
│
├── blender_/                    # Dataset Generation
│   ├── generate_dataset.py     # генерация
│   ├── models/                 # STL/OBJ файлы
│   ├── dataset/                # сгенерированный датасет
│   ├── hdri/                   # HDRi фоны
│   └── distractor/             # декорации
│
├── .venv_bds/                   # BlenderProc env
├── .venv_mjc/                   # MuJoCo env
├── mujoco_requirements.txt     # зависимости MuJoCo
└── blenderproc_requirements.txt # зависимости BlenderProc
```

## 🚀 Быстрый старт

### 1. Установка
```bash
# MuJoCo
python -m venv .venv_mjc
.\.venv_mjc\Scripts\activate
pip install -r mujoco_requirements.txt

# BlenderProc
python -m venv .venv_bds
.\.venv_bds\Scripts\activate
pip install -r blenderproc_requirements.txt
blenderproc install
```

### 2. Запуск симуляции
```bash
.\.venv_mjc\Scripts\activate
python mujoco_/main.py --mode video
```

### 3. Генерация датасета
```bash
.\.venv_bds\Scripts\activate
python blender_/generate_dataset.py
```

## 📝 Основные команды

### MuJoCo
```bash
python mujoco_/main.py                    # интерактивный режим
python mujoco_/main.py --mode video       # видео
python mujoco_/main.py --stl models/part.stl  # добавить модель
python check_model.py                     # конвертировать STL
```

### BlenderProc
```bash
python blender_/generate_dataset.py       # генерация
```

## 🎨 Добавление моделей

1. Поместите `.stl` файл в `blender_/models/`
2. Запустите генерацию: `python blender_/generate_dataset.py`

Если MuJoCo выдаёт ошибку со STL:
```bash
python check_model.py
```

## 🔧 Конфигурация

### MuJoCo (conveyor_conf.py)
```yaml
conveyers_configs:
  - length: 4.0              # длина (м)
    width: 0.5               # ширина (м)
    divider_spacing: 0.70    # расстояние между разделителями
    incline_deg: 0           # наклон (градусы)

belt_speed: 0.3             # скорость (м/с)
```

### BlenderProc (generate_dataset.py)
```python
IMG_RES = 640               # разрешение
FRAMES_PER_MODEL = 1        # кадров на модель
VAL_SPLIT = 0.15            # размер validation
```

## 📊 Результаты

### MuJoCo
- Видео: `conveyor.mp4` (30 FPS)
- 4 камеры для детекции

### BlenderProc
- Структура: `blender_/dataset/images/{train,val}/` и `labels/{train,val}/`
- 3 кадра на объект (top, front, side)
- Train/val split: 85%/15%

## ⚠️ Важные примечания

1. **Две venv**: одну для MuJoCo, одну для BlenderProc
2. **STL формат**: автоматически конвертируется через `check_model.py`
3. **Разделители**: mocap-тела, невидимые для лучшей детекции
4. **Рамка**: сканирующая рамка невидимая (для лучшей детекции)
5. **Визуализация**: не завершена, только движение

## 🐛 Решение проблем

### MuJoCo не запускается
```bash
python check_model.py --dir blender_/models
```

### BlenderProc не устанавливается
```bash
# Установите Blender 3.6+
# Скачать: https://www.blender.org/download/
blenderproc install
```

### Видео не создаётся
```bash
pip install imageio-ffmpeg
```

## 📚 Документация

- **README.md** — полное описание
- **QUICKSTART.md** — быстрый старт
- **EXAMPLES.md** — примеры команд

## 🎯 Следующие шаги

1. Завершить визуализацию в MuJoCo
2. Интегрировать детектор формы
3. Обучить YOLO модель
4. Тюнинг параметров конвейера

## 💡 Ключевые решения

### Choice of Physics Engine: MuJoCo
- ✅ Точность (1 мс шаг, 10 substeps)
- ✅ Управление (qpos, qvel, mocap)
- ✅ Производительность (100k+ шагов/сек)
- ❌ Не поддерживает лазерную триангуляцию

### Dataset Generation: BlenderProc
- ✅ Автоматизация рендеринга
- ✅ Встроенная физика
- ✅ Синтетические данные
- ❌ Не для реальной симуляции

## 🔗 Связи с Obsidian Brain

Структура проекта сохранена в Obsidian brain:
- `projects/robozon-sorting-system/` — файлы проекта
- `concepts/` — концепции (MuJoCo, BlenderProc, YOLO и др.)
- `modules/` — модули (Conveyor, Shape Detection, etc.)