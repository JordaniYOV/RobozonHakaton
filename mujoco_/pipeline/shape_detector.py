"""
pipeline/shape_detector.py

Определение: есть ли у объекта ХОТЯ БЫ ОДНО круглое сечение.
БЕЗ ОБРЕЗКИ — анализируется весь кадр целиком.
"""
import cv2
import numpy as np
import os
from typing import Dict, Tuple, Optional
from dataclasses import dataclass

try:
    import mujoco
except ImportError:
    mujoco = None


@dataclass
class ShapeVerdict:
    is_round: bool
    confidence: float
    circularity: float
    aspect_ratio: float
    solidity: float
    method: str
    all_verdicts: Dict[str, Dict]


class ShapeDetector:
    def __init__(
        self,
        model,
        data,
        scanning_frame,
        circ_thresh: float = 0.70,
        aspect_thresh: float = 1.30,
        solidity_thresh: float = 0.82,
        interval: float = 0.5,
        debug: bool = True,
    ):
        self.model = model
        self.data = data
        self.frame = scanning_frame
        self.circ_thresh = circ_thresh
        self.aspect_thresh = aspect_thresh
        self.solidity_thresh = solidity_thresh
        self.interval = interval
        self.debug = debug
        self._shot_counter = 0
        self._bg_cache: Dict[str, np.ndarray] = {}

        self._last_check_time: Dict[str, float] = {}
        self._last_verdict: Dict[str, ShapeVerdict] = {}

    # ------------------------------------------------------------------ #
    #  Публичный API
    # ------------------------------------------------------------------ #
    def capture_background(self, cam_name: str = "cam_top"):
        """Сохранить снимок пустой ленты. Делать ДО спавна объектов."""
        shot = self.frame.capture(cam_name)
        if shot and "rgb" in shot:
            self._bg_cache[cam_name] = shot["rgb"].copy()
            print(f"[BG] Фон сохранён для {cam_name}")

    def has_round_cross_section(self, body_name: str) -> Optional[ShapeVerdict]:
        """
        True если хотя бы одна из 3 камер видит КРУГЛОЕ сечение.
        Детекция не чаще чем `interval` секунд.
        """
        sim_time = float(self.data.time)
        last_time = self._last_check_time.get(body_name, -9999.0)

        if sim_time - last_time < self.interval:
            return self._last_verdict.get(body_name)

        self._last_check_time[body_name] = sim_time

        cameras = ["cam_top", "cam_front", "cam_side"]
        results: Dict[str, Dict] = {}

        for cam in cameras:
            r = self._check_single_camera(body_name, cam)
            results[cam] = r if r else {"is_round": False, "circularity": 0.0}

        best_cam = None
        best_circ = 0.0
        for cam, r in results.items():
            if r.get("is_round", False) and r.get("circularity", 0) > best_circ:
                best_circ = r["circularity"]
                best_cam = cam

        if best_cam:
            r = results[best_cam]
            verdict = ShapeVerdict(
                is_round=True,
                confidence=r["confidence"],
                circularity=r["circularity"],
                aspect_ratio=r["aspect_ratio"],
                solidity=r["solidity"],
                method=best_cam,
                all_verdicts=results,
            )
        else:
            worst = max(results.values(), key=lambda x: x.get("circularity", 0))
            verdict = ShapeVerdict(
                is_round=False,
                confidence=worst.get("confidence", 0),
                circularity=worst.get("circularity", 0),
                aspect_ratio=worst.get("aspect_ratio", 999),
                solidity=worst.get("solidity", 0),
                method="none",
                all_verdicts=results,
            )

        self._last_verdict[body_name] = verdict
        return verdict

    # ------------------------------------------------------------------ #
    #  Внутренние методы
    # ------------------------------------------------------------------ #
    def _check_single_camera(self, body_name: str, cam_name: str) -> Optional[Dict]:
        shot = self.frame.capture(cam_name)
        if shot is None or "rgb" not in shot:
            return None

        # БЕЗ ОБРЕЗКИ — анализируем весь кадр
        img = shot["rgb"]
        return self._analyze_image(img, cam_name, body_name)

    def _segment_object(self, img: np.ndarray, cam_name: str) -> np.ndarray:
        """Только background subtraction. Если нет фона — fallback на цвет."""
        h, w = img.shape[:2]

        # 1. Пробуем background subtraction (главный метод)
        if cam_name in self._bg_cache:
            bg = self._bg_cache[cam_name]
            if bg.shape[:2] == img.shape[:2]:
                diff = cv2.absdiff(img, bg)
                diff_gray = cv2.cvtColor(diff, cv2.COLOR_RGB2GRAY)
                # Повышенный порог — чтобы шум не прошёл
                _, mask = cv2.threshold(diff_gray, 35, 255, cv2.THRESH_BINARY)
                
                # Морфология: закрываем дырки в объекте
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
                
                # Если маска не пустая — используем её
                if np.sum(mask) > 1000:
                    return mask

        # 2. Fallback: цветовой контраст (если нет фона или bg дал пустоту)
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        _, sat_mask = cv2.threshold(hsv[:, :, 1], 20, 255, cv2.THRESH_BINARY)
        _, val_mask = cv2.threshold(hsv[:, :, 2], 40, 255, cv2.THRESH_BINARY)
        mask = cv2.bitwise_and(sat_mask, val_mask)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        
        return mask

    def _analyze_image(self, img: np.ndarray, source: str, body_name: str) -> Optional[Dict]:
        if img is None or img.size == 0:
            return None

        self._shot_counter += 1
        h, w = img.shape[:2]

        mask = self._segment_object(img, source)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            self._save_debug(img, mask, None, source, body_name, False, 0.0, "no_contours")
            return None

        # Ищем контур в ЦЕНТРЕ кадра (где объект)
        best_cnt = None
        best_score = 0
        cx, cy = w / 2, h / 2

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 500:          # слишком маленький — шум
                continue
            
            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            
            cnt_cx, cnt_cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
            dist = np.hypot(cnt_cx - cx, cnt_cy - cy)
            
            # Приоритет: близость к центру + площадь
            score = area / (1 + dist / 50)
            if score > best_score:
                best_score = score
                best_cnt = cnt

        if best_cnt is None:
            self._save_debug(img, mask, None, source, body_name, False, 0.0, "no_valid")
            return None

        cnt = best_cnt
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        circularity = (4.0 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0

        (x_c, y_c), radius = cv2.minEnclosingCircle(cnt)
        circle_area = np.pi * radius * radius
        circle_ratio = area / circle_area if circle_area > 0 else 0.0

        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect_ratio = max(bw, bh) / max(min(bw, bh), 1)

        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = float(area) / hull_area if hull_area > 0 else 0.0

        is_round = (
            circularity >= self.circ_thresh
            and aspect_ratio <= self.aspect_thresh
            and solidity >= self.solidity_thresh
            and circle_ratio >= 0.70
        )

        conf = np.clip(
            circularity * (1.0 / max(aspect_ratio, 1.0)) * solidity * circle_ratio,
            0.0, 1.0
        )

        print(f"[DETECT] {source}/{body_name}: circ={circularity:.2f} "
              f"circle_ratio={circle_ratio:.2f} asp={aspect_ratio:.2f} "
              f"sol={solidity:.2f} area={int(area)} -> "
              f"{'ROUND' if is_round else 'NOT ROUND'}")

        if self.debug:
            self._save_debug(img, mask, cnt, source, body_name, is_round, circularity, "ok")

        return {
            "is_round": is_round,
            "confidence": float(conf),
            "circularity": float(circularity),
            "aspect_ratio": float(aspect_ratio),
            "solidity": float(solidity),
            "circle_ratio": float(circle_ratio),
            "area_px": int(area),
        }
    def _save_debug(self, img, mask, cnt, source, body_name, is_round, circ, suffix):
        debug_dir = os.path.abspath("debug_images")
        os.makedirs(debug_dir, exist_ok=True)

        dbg = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if mask is not None:
            mask_color = np.zeros_like(dbg)
            mask_color[mask > 0] = (0, 255, 255) if not is_round else (0, 255, 0)
            dbg = cv2.addWeighted(dbg, 0.7, mask_color, 0.3, 0)

        if cnt is not None:
            color = (0, 255, 0) if is_round else (0, 0, 255)
            cv2.drawContours(dbg, [cnt], -1, color, 2)
            text = f"{'ROUND' if is_round else 'NOT'} C={circ:.2f}"
        else:
            text = f"FAIL: {suffix}"
            cv2.putText(dbg, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        fname = os.path.join(debug_dir, f"debug_{source}_{body_name}_{self._shot_counter:04d}.png")
        success = cv2.imwrite(fname, dbg)
        if success:
            print(f"[DEBUG] Сохранено: {fname}")
        else:
            print(f"[WARN] Не удалось сохранить: {fname}")