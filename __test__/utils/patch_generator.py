"""
Patch/ROI generation utilities for testing.
"""

import numpy as np
from typing import List, Dict, Tuple, Any


def generate_mcc_patches(
    image_width: int = 1280,
    image_height: int = 720,
    num_patches: int = 24
) -> List[Dict[str, Any]]:
    """
    Generate mock MCC (MacBeth Color Checker) patches.
    
    Args:
        image_width: Image width
        image_height: Image height
        num_patches: Number of patches (typically 24 for MCC)
    
    Returns:
        List of patch dictionaries with coordinates and metadata
    """
    patches = []
    
    # MCC is typically 6 columns x 4 rows
    cols = 6
    rows = 4
    
    # Calculate patch dimensions (with margins)
    margin_x = image_width * 0.1
    margin_y = image_height * 0.1
    usable_width = image_width - 2 * margin_x
    usable_height = image_height - 2 * margin_y
    
    patch_width = usable_width / cols
    patch_height = usable_height / rows
    
    # Generate patches
    patch_id = 0
    for row in range(rows):
        for col in range(cols):
            x1 = int(margin_x + col * patch_width)
            y1 = int(margin_y + row * patch_height)
            w = int(patch_width * 0.8)  # 80% of cell size (leave gaps)
            h = int(patch_height * 0.8)
            x2 = x1 + w
            y2 = y1 + h

            patch = {
                "id": patch_id,
                "name": f"patch_{patch_id}",
                "coordinates": {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                },
                "row": row,
                "col": col,
            }
            patches.append(patch)
            patch_id += 1

    return patches


def generate_sfr_patches(
    image_width: int = 1280,
    image_height: int = 720,
    num_patches: int = 5
) -> List[Dict[str, Any]]:
    """
    Generate mock SFR (Spatial Frequency Response) patches.
    
    Args:
        image_width: Image width
        image_height: Image height
        num_patches: Number of SFR patches (typically 5: center + 4 corners)
    
    Returns:
        List of SFR patch dictionaries
    """
    patches = []
    
    # Patch size
    patch_size = 200
    
    # Positions: center, top-left, top-right, bottom-left, bottom-right
    positions = [
        ("center", image_width // 2 - patch_size // 2, image_height // 2 - patch_size // 2),
        ("top_left", 50, 50),
        ("top_right", image_width - patch_size - 50, 50),
        ("bottom_left", 50, image_height - patch_size - 50),
        ("bottom_right", image_width - patch_size - 50, image_height - patch_size - 50),
    ]
    
    for i, (name, x, y) in enumerate(positions[:num_patches]):
        patch = {
            "id": i,
            "name": name,
            "coordinates": {
                "x1": x,
                "y1": y,
                "x2": x + patch_size,
                "y2": y + patch_size,
            },
            "angle": 5.0,  # Slanted edge angle in degrees
        }
        patches.append(patch)

    return patches


def generate_mock_patches(
    patch_type: str = "mcc",
    **kwargs
) -> List[Dict[str, Any]]:
    """
    Generate mock patches based on type.
    
    Args:
        patch_type: Type of patches ('mcc', 'sfr', 'dynamic_range')
        **kwargs: Additional arguments passed to specific generators
    
    Returns:
        List of patch dictionaries
    """
    if patch_type == "mcc":
        return generate_mcc_patches(**kwargs)
    elif patch_type == "sfr":
        return generate_sfr_patches(**kwargs)
    elif patch_type == "dynamic_range":
        # Dynamic range uses similar patches to MCC
        return generate_mcc_patches(**kwargs)
    else:
        raise ValueError(f"Unsupported patch type: {patch_type}")


def extract_patch_from_image(
    image: np.ndarray,
    patch: Dict[str, Any]
) -> np.ndarray:
    """
    Extract a patch region from an image.

    Args:
        image: Input image (H, W) or (H, W, C)
        patch: Patch dictionary with coordinates: {x1, y1, x2, y2}

    Returns:
        Extracted patch region
    """
    coords = patch["coordinates"]
    x1 = coords["x1"]
    y1 = coords["y1"]
    x2 = coords["x2"]
    y2 = coords["y2"]

    # Ensure coordinates are within image bounds
    if len(image.shape) == 2:
        height, width = image.shape
    else:
        height, width, _ = image.shape

    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(x1 + 1, min(x2, width))
    y2 = max(y1 + 1, min(y2, height))

    return image[y1:y2, x1:x2]


def calculate_patch_statistics(
    image: np.ndarray,
    patches: List[Dict[str, Any]]
) -> Dict[str, Dict[str, float]]:
    """
    Calculate statistics for each patch.
    
    Args:
        image: Input image
        patches: List of patch dictionaries
    
    Returns:
        Dictionary mapping patch ID to statistics (mean, std, min, max)
    """
    stats = {}
    
    for patch in patches:
        patch_region = extract_patch_from_image(image, patch)
        
        stats[patch["id"]] = {
            "mean": float(np.mean(patch_region)),
            "std": float(np.std(patch_region)),
            "min": float(np.min(patch_region)),
            "max": float(np.max(patch_region)),
        }
    
    return stats

