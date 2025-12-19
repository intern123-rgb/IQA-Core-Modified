# chart_processors/geometry_utils

import numpy as np
import cv2

def _order_quad_pts(pts: np.ndarray) -> np.ndarray:
    """
    Ensure points are in TL, TR, BR, BL order.
    pts: (4,2)
    """
    pts = np.asarray(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)

    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    return np.stack([tl, tr, br, bl], axis=0)

def warp_quad_to_rect(image: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """
    quad: TL, TR, BR, BL (float32)
    returns warped rectangle crop.
    """
    quad = _order_quad_pts(quad)

    (tl, tr, br, bl) = quad
    wA = np.linalg.norm(br - bl)
    wB = np.linalg.norm(tr - tl)
    hA = np.linalg.norm(tr - br)
    hB = np.linalg.norm(tl - bl)

    W = int(max(wA, wB))
    H = int(max(hA, hB))
    W = max(W, 2)
    H = max(H, 2)

    dst = np.array([[0, 0],
                    [W - 1, 0],
                    [W - 1, H - 1],
                    [0, H - 1]], dtype=np.float32)

    M = cv2.getPerspectiveTransform(quad, dst)
    warped = cv2.warpPerspective(image, M, (W, H))
    return warped

def project_normalized_roi_to_image(
    roi_norm: np.ndarray,
    img_fids: np.ndarray
) -> np.ndarray:
    unit = np.array(
        [[0,0],[1,0],[1,1],[0,1]],
        dtype=np.float32
    )

    H = cv2.getPerspectiveTransform(unit, img_fids)

    roi_img = cv2.perspectiveTransform(
        roi_norm.reshape(-1,1,2), H
    )

    return roi_img.reshape(-1,2)

def normalize_roi_to_fiducials(
    roi_ref: np.ndarray,
    ref_fids: np.ndarray
) -> np.ndarray:
    """
    Converts ROI points into normalized fiducial coordinate space (0–1).
    """
    H, _ = cv2.findHomography(ref_fids, np.array(
        [[0,0],[1,0],[1,1],[0,1]], dtype=np.float32
    ))

    roi_norm = cv2.perspectiveTransform(
        roi_ref.reshape(-1,1,2), H
    )

    return roi_norm.reshape(-1,2)