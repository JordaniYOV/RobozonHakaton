"""
Камеры для постов детекции. Конфигурация постов и ракурсов — в
scene_config.yaml (camera_sets), код только собирает мировые координаты
из смещений относительно ленты и делает съёмку/проверки.
"""

import pybullet as p
import numpy as np
import os
import imageio


def resolve_camera_world_positions(camera_set_cfg, conveyor_bounds):
    """
    Переводит eye_offset/target_offset (заданные относительно поста на ленте)
    в абсолютные мировые координаты. y_position в конфиге — где вдоль ленты
    стоит пост (0 = центр ленты по длине).
    """
    x_center = conveyor_bounds["x_center"]
    y_center = (conveyor_bounds["y_start"] + conveyor_bounds["y_end"]) / 2
    y_post = y_center + camera_set_cfg["y_position"]

    resolved = {}
    for view_name, view_cfg in camera_set_cfg["views"].items():
        eo = view_cfg["eye_offset"]
        to = view_cfg["target_offset"]
        eye = [x_center + eo[0], y_post + eo[1], eo[2]]
        target = [x_center + to[0], y_post + to[1], to[2]]
        resolved[view_name] = {"eye": eye, "target": target}
    print(resolved)
    return resolved


def apply_jitter(pos, jitter_pos_m):
    return [c + np.random.uniform(-jitter_pos_m, jitter_pos_m) for c in pos]


def check_camera_clearance(cam_eye, body_id, near_plane):
    """Проверка, что камера не оказалась 'внутри' объекта (near-clipping)."""
    aabb_min, aabb_max = p.getAABB(body_id)
    closest = [np.clip(cam_eye[i], aabb_min[i], aabb_max[i]) for i in range(3)]
    dist = np.linalg.norm(np.array(cam_eye) - np.array(closest))
    return dist > near_plane, dist


def capture_view(eye, target, img_size, fov, near_plane, far_plane):
    view_matrix = p.computeViewMatrix(eye, target, [0, 0, 1])
    proj_matrix = p.computeProjectionMatrixFOV(fov, 1.0, near_plane, far_plane)
    width, height, rgba, depth, seg = p.getCameraImage(
        img_size, img_size, view_matrix, proj_matrix,
        renderer=p.ER_TINY_RENDERER,
    )
    rgb = np.array(rgba, dtype=np.uint8).reshape(height, width, 4)[:, :, :3]
    seg_arr = np.array(seg).reshape(height, width)
    return rgb, depth, seg_arr


def capture_camera_set(camera_set_cfg, conveyor_bounds, target_body_id=None,
                        out_dir=None, tag="frame"):
    """
    Снимает все ракурсы одного поста камер. Если target_body_id указан —
    делает проверки near-clipping и видимости объекта в маске. Возвращает
    dict {view_name: {"rgb", "depth", "seg", "path"(если сохранялось)}}.
    """
    positions = resolve_camera_world_positions(camera_set_cfg, conveyor_bounds)
    results = {}

    for view_name, pos in positions.items():
        eye = apply_jitter(pos["eye"], camera_set_cfg["jitter_pos_m"])
        target = pos["target"]
        print(f"  [{view_name}] eye={eye}, target={target}")

        if target_body_id is not None:
            ok, dist = check_camera_clearance(eye, target_body_id, camera_set_cfg["near_plane"])
            if not ok:
                print(f"  [!] '{view_name}': объект слишком близко к камере "
                      f"({dist:.4f} м < near_plane) — возможен пустой кадр")

        rgb, depth, seg = capture_view(
            eye, target,
            camera_set_cfg["img_size"], camera_set_cfg["fov"],
            camera_set_cfg["near_plane"], camera_set_cfg["far_plane"],
        )

        if target_body_id is not None:
            visible_px = np.sum(seg == target_body_id)
            if visible_px < 50:
                print(f"  [!] '{view_name}': объект почти не виден ({visible_px} px)")

        entry = {"rgb": rgb, "depth": depth, "seg": seg}

        if out_dir is not None:
            os.makedirs(out_dir, exist_ok=True)
            path = os.path.join(out_dir, f"{tag}_{view_name}.png")
            imageio.imwrite(path, rgb)
            entry["path"] = path

        results[view_name] = entry
    return results