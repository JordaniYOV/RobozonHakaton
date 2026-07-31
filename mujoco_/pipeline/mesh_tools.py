"""
pipeline/mesh_tools.py

Автоматическая подготовка STL-моделей для точной коллизии в MuJoCo.

MuJoCo по умолчанию сворачивает mesh geom в ОДИН выпуклый corpus (convex hull) -
для выпуклых объектов это точно, но для вогнутых форм (пакеты, кружки, коробки
с вырезом и т.п.) даёт раздутую оболочку и неверную коллизию: объекты не
проваливаются в вырезы, "зависают" друг над другом, сталкиваются там, где
визуально между ними есть зазор.

Здесь используется автоматическая выпуклая декомпозиция (CoACD, если
установлен, иначе VHACD через trimesh) - меш режется на несколько выпуклых
кусков, объединение которых точно приближает исходную форму. Каждый кусок -
обычный выпуклый geom, физика остаётся такой же быстрой, как обычно у MuJoCo,
а коллизия при этом близка к точной.

Результат кэшируется на диске по хэшу файла + параметров декомпозиции, чтобы
не пересчитывать одно и то же при каждом запуске (декомпозиция может занимать
секунды-десятки секунд на объект).

Использование - полностью автоматическое, ничего вручную указывать не нужно:
    from pipeline.mesh_tools import decompose_mesh
    parts = decompose_mesh("models/bag.stl")   # -> ["models/.mesh_cache/xxx_part0.stl", ...]

Требует ОДНОЙ из библиотек (в песочнице, где это писалось, сети не было, так
что сам код не прогонялся "живьём" - если у установленной у тебя версии coacd
API отличается, увидишь понятный traceback в _decompose_with_coacd):
    pip install coacd --break-system-packages            # рекомендуется, быстрее и точнее
    pip install trimesh[easy] --break-system-packages     # VHACD-бэкенд, запасной вариант
"""
from __future__ import annotations

import hashlib
import os
from typing import List, Optional


def _file_hash(path: str, extra: str = "") -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        h.update(f.read())
    h.update(extra.encode())
    return h.hexdigest()[:16]


def decompose_mesh(
    path: str,
    cache_dir: Optional[str] = None,
    max_convex_hulls: int = 16,
    threshold: float = 0.05,
) -> List[str]:
    """
    Возвращает список путей к выпуклым частям меша (объединение которых
    приближает исходную вогнутую форму). Результат кэшируется на диске.

    max_convex_hulls - верхний предел количества кусков (больше = точнее,
        но дороже по коллизии); threshold - допустимая ошибка приближения
        для CoACD (меньше = точнее и больше кусков).
    """
    if cache_dir is None:
        cache_dir = os.path.join(os.path.dirname(os.path.abspath(path)), ".mesh_cache")
    os.makedirs(cache_dir, exist_ok=True)

    key = _file_hash(path, f"{max_convex_hulls}_{threshold}")
    manifest_path = os.path.join(cache_dir, f"{key}.manifest")

    if os.path.isfile(manifest_path):
        with open(manifest_path) as f:
            parts = [line.strip() for line in f if line.strip()]
        if parts and all(os.path.isfile(p) for p in parts):
            return parts

    parts = _decompose_with_coacd(path, cache_dir, key, max_convex_hulls, threshold)
    if parts is None:
        parts = _decompose_with_vhacd(path, cache_dir, key, max_convex_hulls)
    if not parts:
        raise RuntimeError(
            "Не найдена рабочая библиотека для выпуклой декомпозиции меша "
            f"'{path}'. Установи одну из:\n"
            "  pip install coacd --break-system-packages\n"
            "  pip install trimesh[easy] --break-system-packages\n"
            "Либо поставь use_convex_decomposition=False у StlObjectSpec, чтобы "
            "использовать обычный convex hull (быстро, но неточно для вогнутых форм)."
        )

    with open(manifest_path, "w") as f:
        f.write("\n".join(parts))
    return parts


def _decompose_with_coacd(path, cache_dir, key, max_convex_hulls, threshold) -> Optional[List[str]]:
    try:
        import coacd
        import trimesh
    except ImportError:
        return None

    try:
        mesh = trimesh.load(path, force="mesh")
        cmesh = coacd.Mesh(mesh.vertices, mesh.faces)
        result = coacd.run_coacd(cmesh, threshold=threshold, max_convex_hull=max_convex_hulls)
    except Exception as exc:  # API конкретной версии coacd может отличаться
        print(f"[mesh_tools] CoACD не сработал ({exc}), пробую VHACD...")
        return None

    paths = []
    for i, (verts, faces) in enumerate(result):
        part_path = os.path.join(cache_dir, f"{key}_part{i}.stl")
        trimesh.Trimesh(vertices=verts, faces=faces).export(part_path)
        paths.append(part_path)
    return paths


def _decompose_with_vhacd(path, cache_dir, key, max_convex_hulls) -> Optional[List[str]]:
    try:
        import trimesh
    except ImportError:
        return None

    try:
        mesh = trimesh.load(path, force="mesh")
        parts = mesh.convex_decomposition(maxConvexHulls=max_convex_hulls)
    except Exception as exc:
        print(f"[mesh_tools] VHACD не сработал ({exc}).")
        return None
    if not parts:
        return None

    paths = []
    for i, part in enumerate(parts):
        part_path = os.path.join(cache_dir, f"{key}_part{i}.stl")
        part.export(part_path)
        paths.append(part_path)
    return paths


def mesh_bounds_mm(path: str) -> Optional[tuple]:
    """
    Пытается вернуть реальные габариты (L, W, H) меша в мм (до масштабирования
    scale в StlObjectSpec) - удобно, чтобы не вписывать dims_mm руками.
    Возвращает None, если trimesh не установлен.
    """
    try:
        import trimesh
    except ImportError:
        return None
    mesh = trimesh.load(path, force="mesh")
    extents = mesh.extents  # в единицах самого файла
    return tuple(float(e) for e in extents)


# Приблизительная плотность типичных материалов, кг/м^3.
# Ориентир, а не справочная величина - для объектов, где точность массы
# критична, лучше передать material= с более подходящим значением или
# density= напрямую.
MATERIAL_DENSITY_KG_M3 = {
    "plastic": 950.0,
    "pla": 1250.0,
    "abs": 1040.0,
    "petg": 1270.0,
    "cardboard": 700.0,
    "paper": 800.0,
    "wood": 600.0,
    "metal": 7850.0,
    "steel": 7850.0,
    "aluminum": 2700.0,
    "glass": 2500.0,
    "rubber": 1200.0,
    "fabric": 300.0,
    "food": 900.0,
    "water": 1000.0,
}


def analyze_mesh(
    path: str,
    scale: tuple = (1.0, 1.0, 1.0),
    material: str = "plastic",
    density: Optional[float] = None,
) -> dict:
    """
    Автоматически определяет физические свойства STL-модели: реальные габариты
    (с учётом scale), объём, массу (объём * плотность материала) и грубую
    эвристику "округлости" формы. Всё, что нужно ConveyorBuilder, чтобы
    объект можно было просто загрузить, без ручного заполнения dims_mm/mass.

    Требует trimesh. Если он не установлен - кидает понятную ошибку с
    инструкцией по установке (это единственная жёсткая зависимость фичи
    "просто загрузил модельку").
    """
    try:
        import trimesh
    except ImportError as exc:
        raise RuntimeError(
            "Автоопределение размеров/массы STL требует trimesh:\n"
            "  pip install trimesh --break-system-packages\n"
            "Либо укажи dims_mm и mass вручную в add_stl_model()."
        ) from exc

    mesh = trimesh.load(path, force="mesh")

    # чиним типичные проблемы экспорта из Blender (дыры, вывернутые нормали),
    # чтобы объём/watertight-проверка были адекватнее
    try:
        mesh.remove_unreferenced_vertices()
        trimesh.repair.fix_normals(mesh)
        if not mesh.is_watertight:
            trimesh.repair.fill_holes(mesh)
    except Exception:
        pass  # чинить не обязательно - просто хуже оценка объёма ниже

    sx, sy, sz = scale
    extents_raw = mesh.extents  # в единицах исходного файла, ДО scale
    dims_m = (float(extents_raw[0]) * sx, float(extents_raw[1]) * sy, float(extents_raw[2]) * sz)
    dims_mm = tuple(d * 1000.0 for d in dims_m)

    if mesh.is_watertight:
        volume_raw = abs(mesh.volume)
    else:
        # меш не замкнут - берём объём выпуклой оболочки как консервативную
        # (немного завышенную) оценку, лучше, чем ничего
        volume_raw = abs(mesh.convex_hull.volume)
    volume_m3 = volume_raw * sx * sy * sz

    dens = density if density is not None else MATERIAL_DENSITY_KG_M3.get(
        material.lower(), MATERIAL_DENSITY_KG_M3["plastic"]
    )
    mass_kg = max(volume_m3 * dens, 1e-4)

    bbox_volume = dims_m[0] * dims_m[1] * dims_m[2]
    fill_ratio = volume_m3 / bbox_volume if bbox_volume > 0 else 1.0
    is_round_hint = fill_ratio < 0.65  # плохо заполняет бокс -> скорее всего округлая/сложная форма

    return {
        "dims_mm": dims_mm,
        "dims_m": dims_m,
        "volume_m3": volume_m3,
        "mass_kg": mass_kg,
        "density_used": dens,
        "is_watertight": mesh.is_watertight,
        "is_round_hint": is_round_hint,
    }