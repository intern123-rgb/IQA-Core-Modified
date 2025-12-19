# chart_processors/sift_detection_utils.py
"""
SIFT-RANSAC based patch detection utilities.

Provides homography-based patch warping for chart detection.
"""
import cv2
import numpy as np
import json
from typing import List, Dict, Any
from .detection_utils import BoundingBox


def warp_patches_with_sift_ransac(
    target_image: np.ndarray,
    ref_image_path: str,
    patches_json_path: str,
    debug: bool = False
) -> List[BoundingBox]:
    """
    Use SIFT + RANSAC to find homography between reference and target image,
    then warp reference patch coordinates to target image space.

    This is a generic utility that can be used by any chart processor.

    Args:
        target_image: Target image to detect patches in (BGR)
        ref_image_path: Path to reference chart image
        patches_json_path: Path to JSON file with reference patch coordinates
        debug: Enable debug logging

    Returns:
        List of BoundingBox objects for warped patches
    """
    if debug:
        print(f"\n[SIFT-RANSAC] === Starting Detection ===")
        print(f"[SIFT-RANSAC] Target image shape: {target_image.shape}")
        print(f"[SIFT-RANSAC] Reference path: {ref_image_path}")
        print(f"[SIFT-RANSAC] Patches JSON path: {patches_json_path}")

    # ------------------------------------------------------------------
    # Step 1: Load reference image
    # ------------------------------------------------------------------
    ref_img = cv2.imread(ref_image_path)
    if ref_img is None:
        print(f"[ERROR] Failed to load reference image: {ref_image_path}")
        return []

    if debug:
        print(f"[SIFT-RANSAC] Reference image loaded: {ref_img.shape}")

    # ------------------------------------------------------------------
    # Step 2: Load patch JSON
    # ------------------------------------------------------------------
    try:
        with open(patches_json_path, 'r') as f:
            patch_data = json.load(f)
    except Exception as e:
        print(f"[ERROR] Failed to load patches JSON: {e}")
        return []

    # ------------------------------------------------------------------
    # Step 2b: Normalize patch format (eSFR + Texture compatible)
    # ------------------------------------------------------------------
    patches: List[Dict[str, Any]] = []

    if 'patches' in patch_data:
        # eSFR / MCC style
        patches = patch_data['patches']
        if debug:
            print(f"[SIFT-RANSAC] Using {len(patches)} patches (patches[])")
    elif 'regions' in patch_data:
        # Texture / Spilled Coins style
        for region in patch_data.get('regions', []):
            poly = region.get('polygon', [])
            if len(poly) != 4:
                continue

            xs = [p['x'] for p in poly]
            ys = [p['y'] for p in poly]

            patches.append({
                'label': region.get('label', 'Texture_ROI'),
                'coordinates': {
                    'x1': min(xs),
                    'y1': min(ys),
                    'x2': max(xs),
                    'y2': max(ys),
                }
            })

        if debug:
            print(f"[SIFT-RANSAC] Converted {len(patches)} regions → patches")
    else:
        print("[ERROR] Unsupported patch JSON format")
        return []

    if not patches:
        print("[ERROR] No valid patches found after normalization")
        return []

    # ------------------------------------------------------------------
    # Step 3: Convert to grayscale
    # ------------------------------------------------------------------
    gray_ref = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
    gray_target = cv2.cvtColor(target_image, cv2.COLOR_BGR2GRAY)

    # ------------------------------------------------------------------
    # Step 4: SIFT feature detection
    # ------------------------------------------------------------------
    sift = cv2.SIFT_create()
    kp_ref, desc_ref = sift.detectAndCompute(gray_ref, None)
    kp_target, desc_target = sift.detectAndCompute(gray_target, None)

    if desc_ref is None or desc_target is None:
        print("[ERROR] Failed to detect SIFT features")
        return []

    if debug:
        print(f"[SIFT-RANSAC] Reference keypoints: {len(kp_ref)}")
        print(f"[SIFT-RANSAC] Target keypoints: {len(kp_target)}")

    # ------------------------------------------------------------------
    # Step 5: Match features using FLANN
    # ------------------------------------------------------------------
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(desc_ref, desc_target, k=2)

    # ------------------------------------------------------------------
    # Step 6: Lowe's ratio test
    # ------------------------------------------------------------------
    good_matches = []
    for m_n in matches:
        if len(m_n) == 2:
            m, n = m_n
            if m.distance < 0.7 * n.distance:
                good_matches.append(m)

    if len(good_matches) < 10:
        print(f"[ERROR] Not enough good matches: {len(good_matches)}")
        return []

    if debug:
        print(f"[SIFT-RANSAC] Good matches: {len(good_matches)}")

    # ------------------------------------------------------------------
    # Step 7: Extract matched keypoints
    # ------------------------------------------------------------------
    src_pts = np.float32([kp_ref[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_target[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    # ------------------------------------------------------------------
    # Step 8: Compute homography
    # ------------------------------------------------------------------
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

    if H is None:
        print("[ERROR] Failed to compute homography")
        return []

    inliers = int(np.sum(mask)) if mask is not None else 0
    if debug:
        print(f"[SIFT-RANSAC] Homography computed")
        print(f"[SIFT-RANSAC] Inliers: {inliers}/{len(good_matches)}")

    # ------------------------------------------------------------------
    # Step 9: Warp patch coordinates
    # ------------------------------------------------------------------
    warped_patches: List[BoundingBox] = []
    h, w = target_image.shape[:2]

    for i, patch in enumerate(patches):
        try:
            coords = patch['coordinates']
            x1, y1 = coords['x1'], coords['y1']
            x2, y2 = coords['x2'], coords['y2']

            corners = np.float32([
                [x1, y1],
                [x2, y1],
                [x2, y2],
                [x1, y2]
            ]).reshape(-1, 1, 2)

            warped_corners = cv2.perspectiveTransform(corners, H)
            warped_corners = warped_corners.reshape(-1, 2)

            x_min = int(np.min(warped_corners[:, 0]))
            y_min = int(np.min(warped_corners[:, 1]))
            x_max = int(np.max(warped_corners[:, 0]))
            y_max = int(np.max(warped_corners[:, 1]))

            x_min = max(0, min(x_min, w - 1))
            y_min = max(0, min(y_min, h - 1))
            x_max = max(0, min(x_max, w - 1))
            y_max = max(0, min(y_max, h - 1))

            if x_max > x_min and y_max > y_min:
                bbox = BoundingBox(
                    corners=warped_corners,
                    confidence=0.9,
                    label=patch.get('label', f'Patch_{i}')
                )
                warped_patches.append(bbox)
            elif debug:
                print(f"[SIFT-RANSAC] Patch {i} filtered (out of bounds)")
        except Exception as e:
            print(f"[ERROR] Failed to warp patch {i}: {e}")
            continue

    # ------------------------------------------------------------------
    # Step 10: Ensure Texture ROI ordering (important)
    # ------------------------------------------------------------------
    warped_patches.sort(
        key=lambda p: 0 if 'texture' in p.label.lower() else 1
    )

    if debug:
        print(f"[SIFT-RANSAC] Successfully warped {len(warped_patches)}/{len(patches)} patches")
        edge_count = sum(1 for p in warped_patches if p.label.startswith('SFR_'))
        oecf_count = sum(1 for p in warped_patches if p.label.startswith('OECF_'))
        print(f"[SIFT-RANSAC] Edge regions: {edge_count}, OECF patches: {oecf_count}")

    return warped_patches
