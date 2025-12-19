# chart_processors/circle_hough.py
"""
circle_hough.py
----------------
Responsible ONLY for detecting circular fiducials using Hough Transform
and classifying them into TL / TR / BL / BR corners.

NO texture logic
NO ROI logic
NO homography
"""

from dataclasses import dataclass
from typing import List, Dict, Optional
import numpy as np
import cv2


# =========================
# Data Structures
# =========================

@dataclass
class Circle:
    x: int
    y: int
    r: int
    confidence: float = 1.0
    label: str = ""

    @property
    def center(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=np.float32)


# =========================
# Circle Detection
# =========================

def _extract_circle_roi(gray: np.ndarray, c, scale: float = 0.6) -> np.ndarray:
    r = int(c.r * scale)
    x1 = max(0, c.x - r)
    y1 = max(0, c.y - r)
    x2 = min(gray.shape[1], c.x + r)
    y2 = min(gray.shape[0], c.y + r)
    return gray[y1:y2, x1:x2]

def _cross_score(gray_roi: np.ndarray) -> float:
    h, w = gray_roi.shape[:2]
    if h < 15 or w < 15:
        return 0.0

    roi = gray_roi.astype(np.float32)
    roi -= roi.mean()

    gx = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)

    cx, cy = w // 2, h // 2

    # ✅ dynamic band: 4% of ROI size (min 2px, max 8px)
    band = int(max(2, min(8, 0.04 * min(h, w))))

    x1 = max(0, cx - band); x2 = min(w, cx + band + 1)
    y1 = max(0, cy - band); y2 = min(h, cy + band + 1)

    vert_energy = float(np.mean(np.abs(gx[:, x1:x2])))
    hori_energy = float(np.mean(np.abs(gy[y1:y2, :])))

    bg_x = float(np.mean(np.abs(gx)) + 1e-6)
    bg_y = float(np.mean(np.abs(gy)) + 1e-6)

    # ratio-based → contrast invariant
    score = 0.5 * ((vert_energy / bg_x) + (hori_energy / bg_y))
    return score



def detect_circles(
    image: np.ndarray,
    dp: float = 1.2,
    min_dist_ratio: float = 0.1,
    param1: int = 120,
    param2: int = 25,
    min_radius_ratio: float = 0.015,
    max_radius_ratio: float = 0.06,
    debug: bool = False
) -> List[Circle]:

    if image is None or image.size == 0:
        return []

    gray_raw = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray_raw, (9, 9), 1.5)

    h, w = gray.shape[:2]
    min_dist = int(min(h, w) * min_dist_ratio)
    min_r = int(min(h, w) * min_radius_ratio)
    max_r = int(min(h, w) * max_radius_ratio)

    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT,
        dp=dp, minDist=min_dist,
        param1=param1, param2=param2,
        minRadius=min_r, maxRadius=max_r
    )

    if circles is None:
        if debug:
            print("[circle_hough] No circles detected")
        return []

    circles = np.round(circles[0]).astype(int)

    candidates: List[Circle] = []

    for x, y, r in circles:
        c = Circle(x=int(x), y=int(y), r=int(r))

        roi = _extract_circle_roi(gray_raw, c, scale=0.75)  # ✅ slightly larger ROI than 0.6
        cross = _cross_score(roi)

        # ✅ mild border preference (do NOT dominate)
        border_dist = min(c.x, c.y, w - c.x, h - c.y)
        border_bonus = 0.15 * (1.0 - (border_dist / (min(h, w) + 1e-6)))


        c.confidence = float(cross + border_bonus)
        candidates.append(c)

    # Sort by score
    candidates.sort(key=lambda c: c.confidence, reverse=True)

    # ✅ Adaptive threshold: keep circles close to the best one
    best = candidates[0].confidence
    # allow variation across charts (lighting, blur)
    thr = max(1.15, best * 0.65)

    filtered = [c for c in candidates if c.confidence >= thr]

    # If filtering becomes too aggressive, keep top-N anyway
    if len(filtered) < 4:
        filtered = candidates[:4]
    elif len(filtered) > 10:
        filtered = filtered[:10]

    if debug:
        print(f"[circle_hough] total={len(candidates)} kept={len(filtered)} thr={thr:.2f}")
        for c in filtered[:8]:
            print(f"  ({c.x},{c.y}) r={c.r} score={c.confidence:.2f}")

    return filtered


def select_best_rectangle(circles: List[Circle]) -> List[Circle]:
    """
    From N detected cross-circles (N>=4), select the 4 that form
    the largest-area rectangle.
    """
    if len(circles) <= 4:
        return circles

    best = None
    best_area = 0.0

    pts = np.array([c.center for c in circles])

    for i in range(len(circles)):
        for j in range(i+1, len(circles)):
            for k in range(j+1, len(circles)):
                for l in range(k+1, len(circles)):
                    quad = np.array([
                        pts[i], pts[j], pts[k], pts[l]
                    ])

                    rect = cv2.minAreaRect(quad.astype(np.float32))
                    (_, _), (w, h), _ = rect
                    area = w * h

                    if area > best_area:
                        best_area = area
                        best = [circles[i], circles[j],
                                circles[k], circles[l]]

    return best if best is not None else circles[:4]


def _classify_by_centroid(circles: List[Circle]) -> Dict[str, Circle]:
    """
    Fallback: classify corners based on relative position to centroid.
    Assumes circles are already valid fiducials.
    """
    if len(circles) < 4:
        return {}

    centers = np.array([c.center for c in circles])
    centroid = np.mean(centers, axis=0)

    tl = tr = bl = br = None

    for c in circles:
        if c.x < centroid[0] and c.y < centroid[1]:
            tl = c
        elif c.x > centroid[0] and c.y < centroid[1]:
            tr = c
        elif c.x < centroid[0] and c.y > centroid[1]:
            bl = c
        elif c.x > centroid[0] and c.y > centroid[1]:
            br = c

    if not all([tl, tr, bl, br]):
        return {}

    for label, c in zip(["TL", "TR", "BL", "BR"], [tl, tr, bl, br]):
        c.label = label

    return {"TL": tl, "TR": tr, "BL": bl, "BR": br}


def classify_corners(
    circles: List[Circle],
    image_shape: Optional[tuple] = None,
    margin: float = 0.22,
    min_margin: float = 0.15
) -> Dict[str, Circle]:

    if image_shape is None or len(circles) < 4:
        return {}

    h, w = image_shape[:2]

    while margin >= min_margin:
        mx, my = int(w * margin), int(h * margin)

        def in_tl(c): return c.x < mx and c.y < my
        def in_tr(c): return c.x > (w - mx) and c.y < my
        def in_bl(c): return c.x < mx and c.y > (h - my)
        def in_br(c): return c.x > (w - mx) and c.y > (h - my)

        tl = [c for c in circles if in_tl(c)]
        tr = [c for c in circles if in_tr(c)]
        bl = [c for c in circles if in_bl(c)]
        br = [c for c in circles if in_br(c)]

        if tl and tr and bl and br:
            TL = min(tl, key=lambda c: c.x**2 + c.y**2)
            TR = min(tr, key=lambda c: (w - c.x)**2 + c.y**2)
            BL = min(bl, key=lambda c: c.x**2 + (h - c.y)**2)
            BR = min(br, key=lambda c: (w - c.x)**2 + (h - c.y)**2)

            for label, c in zip(["TL","TR","BL","BR"], [TL,TR,BL,BR]):
                c.label = label

            return {"TL": TL, "TR": TR, "BL": BL, "BR": BR}

        margin -= 0.03

    return _classify_by_centroid(circles)



# def _choose_closer(existing: Optional[Circle], candidate: Circle, centroid: np.ndarray) -> Circle:
#     """
#     Select the circle closer to the centroid for corner stability.
#     """
#     if existing is None:
#         return candidate

#     d_existing = np.linalg.norm(existing.center - centroid)
#     d_candidate = np.linalg.norm(candidate.center - centroid)

#     return candidate if d_candidate < d_existing else existing


# =========================
# Validation
# =========================

def validate_corners(corners: Dict[str, Circle]) -> bool:
    """
    Validate that all 4 corners exist and are unique.
    """

    required = {"TL", "TR", "BL", "BR"}

    if set(corners.keys()) != required:
        return False

    if any(v is None for v in corners.values()):
        return False

    centers = [tuple(c.center) for c in corners.values()]
    return len(set(centers)) == 4


# =========================
# Debug Drawing
# =========================

def draw_corners(image: np.ndarray, corners: Dict[str, Circle]) -> np.ndarray:
    """
    Draw detected corner circles and labels (debug only).
    """

    vis = image.copy()

    for label, c in corners.items():
        if c is None:
            continue
        cv2.circle(vis, (c.x, c.y), c.r, (0, 255, 255), 2)
        cv2.putText(
            vis,
            label,
            (c.x - 10, c.y + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            2
        )

    return vis
