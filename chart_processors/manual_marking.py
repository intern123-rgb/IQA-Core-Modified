"""
Manual ROI marking utilities for chart processors.

Provides interactive GUI for manually marking regions/patches
on charts with non-uniform layouts.
"""

from typing import Dict, List, Any, Tuple
import numpy as np
import cv2

from __test__.utils.chart_detector import BoundingBox


def manual_mark_texture_region(image: np.ndarray) -> Dict[str, Any]:
    """
    Manual ROI marking for Texture/Spilled Coins charts.

    User draws a rectangle around the random pattern region.

    Args:
        image: Input image (BGR format)

    Returns:
        Detection result dictionary with manually marked region:
        {
            'regions': List[Dict],
            'num_regions': int,
        }
    """
    print("\n[MANUAL MARKING] Draw a rectangle around the texture pattern region")
    print("[MANUAL MARKING] Click and drag to select the ROI")
    print("[MANUAL MARKING] Press 'r' to reset, 'Enter' when done")

    # Create a copy for display
    display_img = image.copy()
    h, w = display_img.shape[:2]

    # Resize if too large
    max_height = 900
    scale = 1.0
    if h > max_height:
        scale = max_height / h
        new_w = int(w * scale)
        new_h = int(h * scale)
        display_img = cv2.resize(display_img, (new_w, new_h))

    # Storage for ROI
    roi_start = None
    roi_end = None
    drawing = False

    def mouse_callback(event, x, y, flags, param):
        nonlocal roi_start, roi_end, drawing, display_img

        if event == cv2.EVENT_LBUTTONDOWN:
            roi_start = (x, y)
            drawing = True

        elif event == cv2.EVENT_MOUSEMOVE:
            if drawing:
                # Show preview rectangle
                temp_img = display_img.copy()
                cv2.rectangle(temp_img, roi_start, (x, y), (0, 255, 0), 2)
                cv2.imshow('Texture ROI Selection', temp_img)

        elif event == cv2.EVENT_LBUTTONUP:
            roi_end = (x, y)
            drawing = False
            # Draw final rectangle
            cv2.rectangle(display_img, roi_start, roi_end, (0, 255, 0), 2)
            cv2.imshow('Texture ROI Selection', display_img)

    # Create window and set callback
    cv2.namedWindow('Texture ROI Selection')
    cv2.setMouseCallback('Texture ROI Selection', mouse_callback)

    while True:
        cv2.imshow('Texture ROI Selection', display_img)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('r'):
            # Reset
            display_img = image.copy()
            if scale != 1.0:
                new_w = int(w * scale)
                new_h = int(h * scale)
                display_img = cv2.resize(display_img, (new_w, new_h))
            roi_start = None
            roi_end = None
            print("[MANUAL MARKING] Reset - draw rectangle again")

        elif key == 13:  # Enter
            if roi_start and roi_end:
                break
            else:
                print("[MANUAL MARKING] Please draw a rectangle first")

    cv2.destroyAllWindows()

    # Convert to original image coordinates
    if roi_start and roi_end:
        x1 = int(min(roi_start[0], roi_end[0]) / scale)
        y1 = int(min(roi_start[1], roi_end[1]) / scale)
        x2 = int(max(roi_start[0], roi_end[0]) / scale)
        y2 = int(max(roi_start[1], roi_end[1]) / scale)

        texture_region = BoundingBox(
            x=x1,
            y=y1,
            width=x2 - x1,
            height=y2 - y1,
            label='Texture Pattern'
        )

        print(f"[MANUAL MARKING] Texture region marked: {x2-x1}x{y2-y1} at ({x1}, {y1})")

        return {
            'regions': [texture_region],
            'num_regions': 1,
        }
    else:
        # Fallback: use entire image
        print("[MANUAL MARKING] No region marked, using entire image")
        return {
            'regions': [BoundingBox(
                x=0,
                y=0,
                width=w,
                height=h,
                label='Texture Pattern'
            )],
            'num_regions': 1,
        }


def manual_mark_hdr_patches(image: np.ndarray, num_patches: int = 36) -> Dict[str, Any]:
    """
    Manual ROI marking for HDR/Dynamic Range charts.
    
    User clicks to mark patches in order (lightest to darkest).
    
    Args:
        image: Input image (BGR format)
        num_patches: Expected number of patches (default: 36)
    
    Returns:
        Detection result dictionary with manually marked patches:
        {
            'regions': List[BoundingBox],
            'num_regions': int,
        }
    """
    print(f"\n[MANUAL MARKING] Mark {num_patches} patches by clicking on each patch center")
    print("[MANUAL MARKING] Click patches in order: lightest to darkest")
    print("[MANUAL MARKING] Press 'r' to reset, 'q' to finish early, 'Enter' when done")
    
    # Create a copy for display
    display_img = image.copy()
    h, w = display_img.shape[:2]
    
    # Resize if too large
    max_height = 900
    scale = 1.0
    if h > max_height:
        scale = max_height / h
        new_w = int(w * scale)
        new_h = int(h * scale)
        display_img = cv2.resize(display_img, (new_w, new_h))
    
    # Storage for clicked points
    clicked_points = []
    
    def mouse_callback(event, x, y, flags, param):
        nonlocal clicked_points, display_img
        
        if event == cv2.EVENT_LBUTTONDOWN:
            # Scale coordinates back to original image size
            orig_x = int(x / scale)
            orig_y = int(y / scale)
            clicked_points.append((orig_x, orig_y))
            
            # Draw marker on display image
            cv2.circle(display_img, (x, y), 5, (0, 255, 0), -1)
            cv2.putText(display_img, str(len(clicked_points)), (x + 10, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            cv2.imshow("Manual ROI Marking", display_img)
            
            print(f"  [OK] Marked patch {len(clicked_points)}/{num_patches} at ({orig_x}, {orig_y})")
    
    # Create window and set callback
    cv2.namedWindow("Manual ROI Marking")
    cv2.setMouseCallback("Manual ROI Marking", mouse_callback)
    cv2.imshow("Manual ROI Marking", display_img)
    
    # Wait for user to finish marking
    while True:
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('r'):  # Reset
            clicked_points = []
            display_img = image.copy()
            if scale != 1.0:
                display_img = cv2.resize(display_img, (int(w * scale), int(h * scale)))
            cv2.imshow("Manual ROI Marking", display_img)
            print("  [INFO] Reset all markers")
        
        elif key == ord('q') or key == 13:  # 'q' or Enter to finish
            break
        
        elif len(clicked_points) >= num_patches:  # Auto-finish when all patches marked
            print(f"  [OK] All {num_patches} patches marked!")
            break
    
    cv2.destroyAllWindows()
    
    # Convert clicked points to bounding boxes
    patches = _convert_points_to_patches(clicked_points, w, h)
    
    return {
        'regions': patches,
        'num_regions': len(patches),
    }


def _convert_points_to_patches(points: List[Tuple[int, int]], 
                               image_width: int, 
                               image_height: int) -> List[BoundingBox]:
    """
    Convert clicked points to bounding boxes.
    
    Args:
        points: List of (x, y) clicked points
        image_width: Width of the image
        image_height: Height of the image
    
    Returns:
        List of BoundingBox objects
    """
    # Estimate patch size based on image dimensions and number of patches
    avg_patch_size = int(min(image_width, image_height) / 12)  # Rough estimate
    
    patches = []
    for i, (cx, cy) in enumerate(points):
        # Create bounding box centered on clicked point
        half_size = avg_patch_size // 2
        x1 = max(0, cx - half_size)
        y1 = max(0, cy - half_size)
        x2 = min(x1 + avg_patch_size, image_width)
        y2 = min(y1 + avg_patch_size, image_height)

        patch = BoundingBox(
            x1=x1, y1=y1, x2=x2, y2=y2,
            label=f"DR_Patch_{i+1}"
        )
        patches.append(patch)
    
    return patches

