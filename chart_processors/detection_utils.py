# chart_processors/detection_utils.py

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass


@dataclass
class BoundingBox:
    corners: np.ndarray
    confidence: float = 1.0
    label: str = ""

    @property
    def x1(self) -> int:
        return int(np.min(self.corners[:, 0]))

    @property
    def y1(self) -> int:
        return int(np.min(self.corners[:, 1]))

    @property
    def x2(self) -> int:
        return int(np.max(self.corners[:, 0]))

    @property
    def y2(self) -> int:
        return int(np.max(self.corners[:, 1]))

    @property
    def x(self) -> int:
        return self.x1

    @property
    def y(self) -> int:
        return self.y1

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def center(self) -> Tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def is_quadrilateral(self) -> bool:
        return self.corners is not None and len(self.corners) == 4

    def extract_pixels(self, image: np.ndarray) -> np.ndarray:
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [self.corners.astype(np.int32)], 255)
        return image[mask == 255]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "corners": self.corners.tolist(),
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "center": self.center,
            "area": self.area,
            "confidence": self.confidence,
            "label": self.label,
        }

    def to_roi_format(self) -> Tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)

    def to_patch_format(self, color_name: Optional[str] = None) -> Dict[str, Any]:
        return {
            "id": self.label,
            "name": color_name if color_name else self.label,
            "corners": self.corners.tolist(),
            "coordinates": {
                "x1": self.x1,
                "y1": self.y1,
                "x2": self.x2,
                "y2": self.y2,
            },
        }


def create_axis_aligned_box(x1, y1, x2, y2, confidence=1.0, label="") -> BoundingBox:
    corners = np.array(
        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32
    )
    return BoundingBox(corners=corners, confidence=confidence, label=label)


def convert_boxes_to_patches(boxes, color_names=None):
    if color_names and len(color_names) == len(boxes):
        return [b.to_patch_format(color_names[i]) for i, b in enumerate(boxes)]
    return [b.to_patch_format() for b in boxes]


def draw_detected_regions(image, regions):
    vis = image.copy()
    for box in regions:
        pts = box.corners.astype(np.int32)
        cv2.polylines(vis, [pts], True, (0, 255, 255), 3)
        cx, cy = box.center
        cv2.putText(vis, box.label, (cx - 40, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return vis


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

class BaseDetectionMixin:
    def __init__(self):
        """Initialize debug visualization state."""
        self._debug_window_count = 0
        self._debug_step_count = 0

    def _show_debug_image(self, image: np.ndarray, title: str, wait_key: int = 0):
        if not getattr(self, 'debug', False):
            return

        # Create unique window name
        window_name = f"{title} [{self._debug_window_count}]"
        self._debug_window_count += 1

        # Resize if image is too large
        h, w = image.shape[:2]
        max_size = 1200
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            new_w = int(w * scale)
            new_h = int(h * scale)
            display_img = cv2.resize(image, (new_w, new_h))
        else:
            display_img = image

        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.imshow(window_name, display_img)
        cv2.waitKey(wait_key)

    def _save_debug_image(self, image: np.ndarray, step_name: str, chart_name: str = "chart"):
        if not getattr(self, 'debug', False):
            return

        # Get output directory from processor
        output_dir = getattr(self, 'output_dir', None)
        if output_dir is None:
            return

        from pathlib import Path
        from datetime import datetime

        # Create debug subdirectory
        debug_dir = Path(output_dir) / "debug"
        debug_dir.mkdir(exist_ok=True)

        # Generate filename with step number for ordering
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        step_num = self._debug_step_count
        self._debug_step_count += 1

        # Sanitize step name for filename
        safe_step_name = step_name.replace(" ", "_").replace(".", "").lower()
        filename = f"{chart_name}_{step_num:02d}_{safe_step_name}_{timestamp}.png"
        filepath = debug_dir / filename

        # Save image
        cv2.imwrite(str(filepath), image)
        print(f"[DEBUG] Saved intermediate step: {filepath.name}")

    def _close_debug_windows(self):
        """Close all debug windows."""
        if getattr(self, 'debug', False):
            cv2.destroyAllWindows()
            self._debug_window_count = 0
            self._debug_step_count = 0

    def _preprocess_image(self, image: np.ndarray, chart_name: str = "chart") -> np.ndarray:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        if getattr(self, 'debug', False):
            self._show_debug_image(gray, "1. Grayscale Image")
            self._save_debug_image(gray, "1. Grayscale Image", chart_name)

        # Apply slight Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        if getattr(self, 'debug', False):
            self._show_debug_image(blurred, "2. Gaussian Blur")
            self._save_debug_image(blurred, "2. Gaussian Blur", chart_name)

        return blurred

def auto_detect_chart_type(image_path: str) -> str:
    path = Path(image_path)

    filename = path.name.lower()
    fullpath = " ".join(p.lower() for p in path.parts)

    # MCC
    if any(k in fullpath for k in ['colorchecker', 'mcc', 'macbeth']):
        return 'mcc'

    # eSFR
    if any(k in fullpath for k in [
        'esfr', 'sfr', '12233', 'iso12233', 'iso-12233',
        'sfrplus', 'sfrreg', 'mtf', 'slanted'
    ]):
        return 'esfr'

    # Dynamic Range / HDR
    if any(k in fullpath for k in [
        'hdr', 'dynamic_range', 'dynamicrange',
        'dr36', 'xyla', 'itldr', 'ithdr', 'itwdr'
    ]):
        return 'dynamic_range'

    # Uniformity
    if any(k in fullpath for k in [
        'uniformity', 'flatfield', 'flat_field',
        'hotdead', 'hot_dead', 'vignetting', 'shading'
    ]):
        return 'uniformity'

    # Texture
    if any(k in fullpath for k in [
        'texture', 'spilled', 'coins', 'dead_leaves', 'deadleaves'
    ]):
        return 'texture'

    return 'unknown'