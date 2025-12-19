"""
Chart detection utilities for automatic bounding box extraction.

This module provides utilities to automatically detect and extract bounding boxes
for various test charts including:
- MacBeth Color Checker (MCC)
- eSFR charts (slanted edges)
- Dynamic Range charts
- Checkerboard patterns
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass


@dataclass
class BoundingBox:
    """
    Represents a region defined by 4 corner points (quadrilateral).

    Stores corner points as primary data, with axis-aligned bounding box
    coordinates computed as properties. This preserves exact geometric
    information from detection (e.g., OpenCV MCC) without approximation.

    For pixel extraction, use extract_pixels() to get only pixels within
    the quadrilateral region using a polygon mask.
    """
    corners: np.ndarray  # PRIMARY: 4 corner points (4, 2) defining the quadrilateral
    confidence: float = 1.0
    label: str = ""

    @property
    def x1(self) -> int:
        """Leftmost x coordinate (computed from corners)."""
        return int(np.min(self.corners[:, 0]))

    @property
    def y1(self) -> int:
        """Topmost y coordinate (computed from corners)."""
        return int(np.min(self.corners[:, 1]))

    @property
    def x2(self) -> int:
        """Rightmost x coordinate (computed from corners)."""
        return int(np.max(self.corners[:, 0]))

    @property
    def y2(self) -> int:
        """Bottommost y coordinate (computed from corners)."""
        return int(np.max(self.corners[:, 1]))

    @property
    def x(self) -> int:
        """Left edge x-coordinate (alias for x1, for backward compatibility)."""
        return self.x1

    @property
    def y(self) -> int:
        """Top edge y-coordinate (alias for y1, for backward compatibility)."""
        return self.y1

    @property
    def width(self) -> int:
        """Width of axis-aligned bounding box (computed from corners)."""
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        """Height of axis-aligned bounding box (computed from corners)."""
        return self.y2 - self.y1

    @property
    def center(self) -> Tuple[int, int]:
        """Center point of axis-aligned bounding box."""
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def area(self) -> int:
        """Area of axis-aligned bounding box (approximation)."""
        return self.width * self.height

    @property
    def is_quadrilateral(self) -> bool:
        """Check if this bounding box has quadrilateral corner data."""
        return self.corners is not None and len(self.corners) == 4

    def extract_pixels(self, image: np.ndarray) -> np.ndarray:
        """
        Extract pixels that fall within the quadrilateral region.

        Uses cv2.fillPoly to create a mask of the quadrilateral, then
        extracts only pixels inside the region. This avoids including
        background pixels that would be included in an axis-aligned crop.

        Args:
            image: Input image (can be grayscale or color)

        Returns:
            Array of pixels within the quadrilateral:
            - For grayscale: shape (N,) where N is number of pixels
            - For color: shape (N, 3) where N is number of pixels
        """
        # Create mask for the quadrilateral
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [self.corners.astype(np.int32)], 255)

        # Extract pixels within the quadrilateral
        pixels = image[mask == 255]

        return pixels

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary format."""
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
        """Convert to ROI format (x, y, x2, y2)."""
        return (self.x, self.y, self.x2, self.y2)
    
    def to_patch_format(self, color_name: Optional[str] = None) -> Dict[str, Any]:
        """
        Convert to patch format used by KPI framework.

        Includes both corner points (primary data) and axis-aligned coordinates
        (computed properties) for compatibility with external modules.

        Format:
        {
            'id': str,
            'name': str,
            'corners': [[x, y], [x, y], [x, y], [x, y]],  # Quadrilateral corners
            'coordinates': {
                'x1': int,  # Axis-aligned bounds (computed)
                'y1': int,
                'x2': int,
                'y2': int
            }
        }

        Args:
            color_name: Optional color name to use instead of label (for MCC patches)
        """
        return {
            "id": self.label,
            "name": color_name if color_name is not None else self.label,
            "corners": self.corners.tolist(),  # Primary data
            "coordinates": {
                "x1": self.x1,  # Computed from corners
                "y1": self.y1,
                "x2": self.x2,
                "y2": self.y2,
            }
        }


def create_axis_aligned_box(x1: int, y1: int, x2: int, y2: int,
                           confidence: float = 1.0, label: str = "") -> BoundingBox:
    """
    Create a BoundingBox from axis-aligned coordinates.

    Converts (x1, y1, x2, y2) to corner points for the BoundingBox.
    Used by test utilities that don't have actual quadrilateral detection.

    Args:
        x1: Left x coordinate
        y1: Top y coordinate
        x2: Right x coordinate
        y2: Bottom y coordinate
        confidence: Detection confidence
        label: Region label

    Returns:
        BoundingBox with corners representing an axis-aligned rectangle
    """
    # Create corner points for axis-aligned rectangle
    # Order: top-left, top-right, bottom-right, bottom-left
    corners = np.array([
        [x1, y1],  # Top-left
        [x2, y1],  # Top-right
        [x2, y2],  # Bottom-right
        [x1, y2],  # Bottom-left
    ], dtype=np.float32)

    return BoundingBox(corners=corners, confidence=confidence, label=label)


class ChartDetector:
    """Base class for chart detection."""

    def __init__(self, debug: bool = False):
        """
        Initialize chart detector.

        Args:
            debug: Enable debug visualization
        """
        self.debug = debug
        self._debug_window_count = 0

    def _show_debug_image(self, image: np.ndarray, title: str, wait_key: int = 0):
        """
        Show debug image in a named window.

        Args:
            image: Image to display
            title: Window title
            wait_key: Time to wait in ms (0 = wait for key press)
        """
        if not self.debug:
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

    def _close_debug_windows(self):
        """Close all debug windows."""
        if self.debug:
            cv2.destroyAllWindows()
            self._debug_window_count = 0

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for detection.

        Args:
            image: Input image (BGR or grayscale)

        Returns:
            Preprocessed grayscale image
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        if self.debug:
            self._show_debug_image(gray, "1. Grayscale Image")

        # Apply slight Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        if self.debug:
            self._show_debug_image(blurred, "2. Gaussian Blur")

        return blurred
    
    def visualize_detections(self, image: np.ndarray, boxes: List[BoundingBox],
                            window_name: str = "Detections") -> np.ndarray:
        """
        Visualize detected bounding boxes on image.
        
        Args:
            image: Input image
            boxes: List of detected bounding boxes
            window_name: Window name for display
            
        Returns:
            Image with drawn bounding boxes
        """
        vis_image = image.copy()
        if len(vis_image.shape) == 2:
            vis_image = cv2.cvtColor(vis_image, cv2.COLOR_GRAY2BGR)
        
        for i, box in enumerate(boxes):
            color = (0, 255, 0) if box.confidence > 0.7 else (0, 165, 255)
            cv2.rectangle(vis_image, (box.x, box.y), (box.x2, box.y2), color, 2)
            
            # Draw label
            label_text = f"{box.label} ({box.confidence:.2f})"
            cv2.putText(vis_image, label_text, (box.x, box.y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        if self.debug:
            cv2.imshow(window_name, vis_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        return vis_image


class MCCDetector(ChartDetector):
    """Detector for MacBeth Color Checker charts.

    Uses improved detection with OpenCV's MCC module if available,
    otherwise falls back to custom detection algorithm.
    """

    def __init__(self, debug: bool = False, use_opencv_mcc: bool = True):
        """
        Initialize MCC detector.

        Args:
            debug: Enable debug visualization
            use_opencv_mcc: Try to use OpenCV's MCC module if available
        """
        super().__init__(debug)
        self.expected_patches = 24
        self.grid_rows = 4
        self.grid_cols = 6
        self.use_opencv_mcc = use_opencv_mcc

        # Load MCC color names from custom_mcc.json
        self.mcc_color_names = self._load_mcc_color_names()

        # Check if OpenCV MCC module is available
        self.opencv_mcc_available = False
        if use_opencv_mcc:
            try:
                import cv2.mcc
                self.opencv_mcc_available = True
                if debug:
                    print("✓ Using OpenCV MCC module for detection")
            except (ImportError, AttributeError):
                if debug:
                    print("⚠ OpenCV MCC module not available, using custom detection")

    def _load_mcc_color_names(self) -> List[str]:
        """
        Load MCC color names from custom_mcc.json.

        Returns:
            List of 24 color names in grid order (left-to-right, top-to-bottom)
        """
        import json
        from pathlib import Path

        # Try to find custom_mcc.json in the repository
        current_dir = Path(__file__).resolve().parent

        # Search upward for the file
        search_paths = [
            current_dir / "../../metrices/data/custom_mcc.json",
            current_dir / "../../../metrices/data/custom_mcc.json",
            Path("metrices/data/custom_mcc.json"),
        ]

        for path in search_paths:
            try:
                resolved_path = path.resolve()
                if resolved_path.exists():
                    with open(resolved_path, 'r') as f:
                        data = json.load(f)
                        # Updated to use 'patches' key (new reference data format)
                        patches = data.get('patches', data.get('color_patches', []))
                        if len(patches) == 24:
                            return [patch['name'] for patch in patches]
            except Exception:
                continue

        # Fallback to default names if file not found
        if self.debug:
            print("⚠ Could not load custom_mcc.json, using default color names")

        return [
            "Dark Skin", "Light Skin", "Blue Sky", "Foliage", "Blue Flower", "Bluish Green",
            "Orange", "Purplish Blue", "Moderate Red", "Purple", "Yellow Green", "Orange Yellow",
            "Blue", "Green", "Red", "Yellow", "Magenta", "Cyan",
            "White", "Neutral 8", "Neutral 6.5", "Neutral 5", "Neutral 3.5", "Black"
        ]

    def get_color_name(self, patch_index: int) -> str:
        """
        Get the color name for a patch based on its index.

        Args:
            patch_index: Patch index (0-23)

        Returns:
            Color name string
        """
        if 0 <= patch_index < len(self.mcc_color_names):
            return self.mcc_color_names[patch_index]
        return f"Patch_{patch_index:02d}"

    def detect_chart_opencv_mcc(self, image: np.ndarray) -> Optional[BoundingBox]:
        """
        Detect MCC chart using OpenCV's built-in MCC detector.

        Args:
            image: Input image (BGR)

        Returns:
            BoundingBox of the detected chart, or None if not found
        """
        try:
            import cv2.mcc as mcc

            # Create MCC detector
            detector = mcc.CCheckerDetector_create()

            # Detect the chart
            detector.process(image, mcc.MCC24)

            # Get detected checkers
            checkers = detector.getListColorChecker()

            if len(checkers) == 0:
                return None

            # Use the first detected checker
            checker = checkers[0]

            # Get the bounding box
            box = checker.getBox()

            # Convert box corners to bounding box
            x_coords = [int(pt[0]) for pt in box]
            y_coords = [int(pt[1]) for pt in box]

            x = min(x_coords)
            y = min(y_coords)
            w = max(x_coords) - x
            x2 = max(x_coords)
            y2 = max(y_coords)

            return create_axis_aligned_box(x, y, x2, y2, confidence=0.95, label="MCC_Chart_OpenCV")

        except Exception as e:
            if self.debug:
                print(f"OpenCV MCC detection failed: {e}")
            return None

    def detect_chart(self, image: np.ndarray) -> Optional[BoundingBox]:
        """
        Detect the main MCC chart bounding box.

        Tries OpenCV MCC module first if available, then falls back to custom detection.

        Args:
            image: Input image (BGR or grayscale)

        Returns:
            BoundingBox of the detected chart, or None if not found
        """
        # Try OpenCV MCC module first
        if self.opencv_mcc_available:
            result = self.detect_chart_opencv_mcc(image)
            if result is not None:
                if self.debug:
                    vis_img = image.copy()
                    cv2.rectangle(vis_img, (result.x, result.y), (result.x2, result.y2), (0, 255, 0), 3)
                    self._show_debug_image(vis_img, "MCC Chart Detection (OpenCV)")
                return result
            elif self.debug:
                print("OpenCV MCC detection failed, falling back to custom detection")

        # Fallback to custom detection
        gray = self.preprocess_image(image)

        # Apply adaptive thresholding to find chart region
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, 11, 2)

        if self.debug:
            self._show_debug_image(binary, "3. Adaptive Threshold (Binary)")

        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if self.debug:
            contour_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            cv2.drawContours(contour_img, contours, -1, (0, 255, 0), 2)
            self._show_debug_image(contour_img, f"4. All Contours ({len(contours)} found)")

        if not contours:
            return None

        # Find the largest rectangular contour (likely the chart)
        best_box = None
        max_area = 0
        candidate_boxes = []

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 1000:  # Filter small noise
                continue

            # Approximate contour to polygon
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * peri, True)

            # Check if it's roughly rectangular (4 corners)
            if len(approx) >= 4 and area > max_area:
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h if h > 0 else 0

                # MCC has aspect ratio of approximately 6:4 = 1.5
                if 1.2 < aspect_ratio < 1.8:
                    max_area = area
                    best_box = create_axis_aligned_box(x, y, x+w, y+h, confidence=0.9, label="MCC_Chart")
                    candidate_boxes.append((best_box, aspect_ratio, area))

        if self.debug and candidate_boxes:
            # Show all candidate boxes
            candidate_img = image.copy() if len(image.shape) == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            for box, ar, area in candidate_boxes:
                color = (0, 255, 0) if box == best_box else (0, 165, 255)
                thickness = 3 if box == best_box else 2
                cv2.rectangle(candidate_img, (box.x, box.y), (box.x2, box.y2), color, thickness)
                label = f"AR:{ar:.2f} A:{area:.0f}"
                cv2.putText(candidate_img, label, (box.x, box.y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            self._show_debug_image(candidate_img, f"5. Chart Candidates (Best in Green)")

        if self.debug and best_box:
            final_img = image.copy() if len(image.shape) == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            cv2.rectangle(final_img, (best_box.x, best_box.y), (best_box.x2, best_box.y2), (0, 255, 0), 3)
            cv2.putText(final_img, "MCC Chart Detected", (best_box.x, best_box.y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            self._show_debug_image(final_img, "6. Final Chart Detection")

        return best_box

    def detect_patches_opencv_mcc(self, image: np.ndarray) -> Optional[List[BoundingBox]]:
        """
        Detect individual patches using OpenCV's MCC module.

        Args:
            image: Input image (BGR)

        Returns:
            List of BoundingBox objects for patches, or None if detection fails
        """
        try:
            import cv2.mcc as mcc

            # Create MCC detector
            detector = mcc.CCheckerDetector_create()

            # Detect the chart
            detector.process(image, mcc.MCC24)

            # Get detected checkers
            checkers = detector.getListColorChecker()

            if len(checkers) == 0:
                return None

            # Use the first detected checker
            checker = checkers[0]

            # Get the chart box for reference
            box = checker.getBox()

            # Get patch centers
            charts_rgb = checker.getChartsRGB()

            # MCC24 has 24 patches in 4x6 layout
            patches = []

            # Calculate patch size from chart box
            x_coords = [int(pt[0]) for pt in box]
            y_coords = [int(pt[1]) for pt in box]

            chart_x = min(x_coords)
            chart_y = min(y_coords)
            chart_w = max(x_coords) - chart_x
            chart_h = max(y_coords) - chart_y

            # Calculate patch dimensions
            margin_x = int(chart_w * 0.05)
            margin_y = int(chart_h * 0.05)

            usable_width = chart_w - 2 * margin_x
            usable_height = chart_h - 2 * margin_y

            patch_width = usable_width // self.grid_cols
            patch_height = usable_height // self.grid_rows

            # Generate patches in 4x6 grid
            patch_id = 0
            for row in range(self.grid_rows):
                for col in range(self.grid_cols):
                    x = chart_x + margin_x + col * patch_width
                    y = chart_y + margin_y + row * patch_height

                    # Use 80% of patch size to avoid borders
                    inner_margin_x = int(patch_width * 0.1)
                    inner_margin_y = int(patch_height * 0.1)

                    x1 = x + inner_margin_x
                    y1 = y + inner_margin_y
                    x2 = x1 + patch_width - 2 * inner_margin_x
                    y2 = y1 + patch_height - 2 * inner_margin_y

                    patch = create_axis_aligned_box(
                        x1, y1, x2, y2,
                        confidence=0.98,
                        label=f"Patch_{patch_id:02d}_R{row}C{col}_OpenCV"
                    )
                    patches.append(patch)
                    patch_id += 1

            return patches

        except Exception as e:
            if self.debug:
                print(f"OpenCV MCC patch detection failed: {e}")
            return None

    def detect_patches(self, image: np.ndarray,
                      chart_box: Optional[BoundingBox] = None) -> List[BoundingBox]:
        """
        Detect individual color patches in the MCC chart.

        Tries OpenCV MCC module first if available, then falls back to custom detection.

        Args:
            image: Input image (BGR or grayscale)
            chart_box: Optional pre-detected chart bounding box

        Returns:
            List of BoundingBox objects for each patch
        """
        # Try OpenCV MCC module first
        if self.opencv_mcc_available:
            result = self.detect_patches_opencv_mcc(image)
            if result is not None:
                if self.debug:
                    vis_img = image.copy() if len(image.shape) == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                    for patch in result:
                        cv2.rectangle(vis_img, (patch.x, patch.y), (patch.x2, patch.y2), (0, 255, 0), 2)
                    self._show_debug_image(vis_img, f"7. Patch Detection (OpenCV) - {len(result)} patches")
                return result
            elif self.debug:
                print("OpenCV MCC patch detection failed, falling back to custom detection")

        # Fallback to custom detection
        if chart_box is None:
            chart_box = self.detect_chart(image)
            if chart_box is None:
                # Fallback: use entire image
                h, w = image.shape[:2]
                chart_box = create_axis_aligned_box(0, 0, w, h, label="Full_Image")

        if self.debug:
            chart_img = image.copy() if len(image.shape) == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            cv2.rectangle(chart_img, (chart_box.x, chart_box.y), (chart_box.x2, chart_box.y2), (255, 0, 0), 3)
            self._show_debug_image(chart_img, "7. Chart Box for Patch Grid")

        patches = []

        # Calculate patch dimensions with margins
        margin_x = int(chart_box.width * 0.05)  # 5% margin
        margin_y = int(chart_box.height * 0.05)

        usable_width = chart_box.width - 2 * margin_x
        usable_height = chart_box.height - 2 * margin_y

        patch_width = usable_width // self.grid_cols
        patch_height = usable_height // self.grid_rows

        if self.debug:
            print(f"[DEBUG] Chart box: {chart_box.width}x{chart_box.height}")
            print(f"[DEBUG] Margins: {margin_x}x{margin_y}")
            print(f"[DEBUG] Patch size: {patch_width}x{patch_height}")
            print(f"[DEBUG] Grid: {self.grid_rows}x{self.grid_cols}")

        # Generate patches in 4x6 grid
        patch_id = 0
        for row in range(self.grid_rows):
            for col in range(self.grid_cols):
                x = chart_box.x + margin_x + col * patch_width
                y = chart_box.y + margin_y + row * patch_height

                # Use 80% of patch size to avoid borders
                inner_margin_x = int(patch_width * 0.1)
                inner_margin_y = int(patch_height * 0.1)

                x1 = x + inner_margin_x
                y1 = y + inner_margin_y
                x2 = x1 + patch_width - 2 * inner_margin_x
                y2 = y1 + patch_height - 2 * inner_margin_y

                patch = create_axis_aligned_box(
                    x1, y1, x2, y2,
                    confidence=0.95,
                    label=f"Patch_{patch_id:02d}_R{row}C{col}"
                )
                patches.append(patch)
                patch_id += 1

        if self.debug:
            # Show grid layout
            grid_img = image.copy() if len(image.shape) == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

            # Draw chart box
            cv2.rectangle(grid_img, (chart_box.x, chart_box.y), (chart_box.x2, chart_box.y2), (255, 0, 0), 2)

            # Draw all patches with different colors for rows
            colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
            for i, patch in enumerate(patches):
                row = i // self.grid_cols
                color = colors[row % len(colors)]
                cv2.rectangle(grid_img, (patch.x, patch.y), (patch.x2, patch.y2), color, 2)

                # Add patch number
                cv2.putText(grid_img, str(i), (patch.x + 5, patch.y + 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            self._show_debug_image(grid_img, f"8. Patch Grid - {len(patches)} patches (4x6)")

        return patches

    def detect_all(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Detect both chart and patches.

        Args:
            image: Input image (BGR or grayscale)

        Returns:
            Dictionary with 'chart' and 'patches' keys
        """
        if self.debug:
            print("\n" + "="*60)
            print("MCC DETECTION DEBUG MODE")
            print("="*60)
            print("Press any key to advance through detection steps...")
            print("="*60 + "\n")

        chart_box = self.detect_chart(image)
        patches = self.detect_patches(image, chart_box)

        if self.debug:
            print(f"\n[DEBUG] Detection complete: {len(patches)} patches detected")
            print("Press any key to close all debug windows...")
            cv2.waitKey(0)
            self._close_debug_windows()

        return {
            "chart": chart_box,
            "patches": patches,
            "num_patches": len(patches),
        }


class eSFRDetector(ChartDetector):
    """Detector for eSFR (slanted edge) charts."""

    def __init__(self, debug: bool = False):
        """
        Initialize eSFR detector.

        Args:
            debug: Enable debug visualization
        """
        super().__init__(debug)
        self.expected_regions = 5  # Center + 4 corners

    def detect_slanted_edges(self, image: np.ndarray,
                            min_edge_length: int = 50) -> List[BoundingBox]:
        """
        Detect slanted edge regions in eSFR chart.

        Args:
            image: Input image (BGR or grayscale)
            min_edge_length: Minimum edge length to consider

        Returns:
            List of BoundingBox objects for edge regions
        """
        gray = self.preprocess_image(image)

        # Detect edges using Canny
        edges = cv2.Canny(gray, 50, 150)

        if self.debug:
            self._show_debug_image(edges, "3. Canny Edge Detection")

        # Dilate to connect nearby edges
        kernel = np.ones((5, 5), np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=2)

        if self.debug:
            self._show_debug_image(dilated, "4. Dilated Edges")

        # Find contours
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if self.debug:
            contour_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            cv2.drawContours(contour_img, contours, -1, (0, 255, 0), 2)
            self._show_debug_image(contour_img, f"5. All Contours ({len(contours)} found)")

        edge_regions = []

        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area < min_edge_length * min_edge_length:
                continue

            x, y, w, h = cv2.boundingRect(contour)

            # Filter by aspect ratio (edges should be elongated)
            aspect_ratio = max(w, h) / min(w, h) if min(w, h) > 0 else 0

            if aspect_ratio > 2.0:  # Elongated region
                edge_region = create_axis_aligned_box(
                    x, y, x+w, y+h,
                    confidence=0.8,
                    label=f"Edge_{i}"
                )
                edge_regions.append(edge_region)

        if self.debug:
            edge_img = image.copy() if len(image.shape) == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            for edge in edge_regions:
                cv2.rectangle(edge_img, (edge.x, edge.y), (edge.x2, edge.y2), (0, 255, 0), 2)
                cv2.putText(edge_img, edge.label, (edge.x, edge.y - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            self._show_debug_image(edge_img, f"6. Detected Edge Regions ({len(edge_regions)} found)")

        return edge_regions

    def detect_standard_positions(self, image: np.ndarray) -> List[BoundingBox]:
        """
        Detect edge regions at standard positions (center + 4 corners).

        Args:
            image: Input image (BGR or grayscale)

        Returns:
            List of 5 BoundingBox objects for standard positions
        """
        h, w = image.shape[:2]

        if self.debug:
            print(f"[DEBUG] Image size: {w}x{h}")

        # Define standard ROI positions
        roi_size_w = w // 5
        roi_size_h = h // 5

        if self.debug:
            print(f"[DEBUG] ROI size: {roi_size_w}x{roi_size_h}")

        positions = [
            ("Center", w // 2 - roi_size_w // 2, h // 2 - roi_size_h // 2),
            ("TopLeft", w // 10, h // 10),
            ("TopRight", w - w // 10 - roi_size_w, h // 10),
            ("BottomLeft", w // 10, h - h // 10 - roi_size_h),
            ("BottomRight", w - w // 10 - roi_size_w, h - h // 10 - roi_size_h),
        ]

        regions = []
        for label, x, y in positions:
            region = create_axis_aligned_box(
                x, y, x + roi_size_w, y + roi_size_h,
                confidence=1.0,
                label=f"SFR_{label}"
            )
            regions.append(region)

        if self.debug:
            # Show standard positions
            pos_img = image.copy() if len(image.shape) == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]

            for i, region in enumerate(regions):
                color = colors[i % len(colors)]
                cv2.rectangle(pos_img, (region.x, region.y), (region.x2, region.y2), color, 3)

                # Add label
                label_text = region.label.replace("SFR_", "")
                cv2.putText(pos_img, label_text, (region.x + 10, region.y + 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            self._show_debug_image(pos_img, f"3. Standard eSFR Positions ({len(regions)} regions)")

        return regions

    def detect_all(self, image: np.ndarray,
                  use_standard_positions: bool = True) -> Dict[str, Any]:
        """
        Detect all eSFR regions.

        Args:
            image: Input image (BGR or grayscale)
            use_standard_positions: Use standard 5-position layout

        Returns:
            Dictionary with detected regions
        """
        if self.debug:
            print("\n" + "="*60)
            print("eSFR DETECTION DEBUG MODE")
            print("="*60)
            print("Press any key to advance through detection steps...")
            print("="*60 + "\n")

        if use_standard_positions:
            regions = self.detect_standard_positions(image)
        else:
            regions = self.detect_slanted_edges(image)

        if self.debug:
            print(f"\n[DEBUG] Detection complete: {len(regions)} regions detected")
            print("Press any key to close all debug windows...")
            cv2.waitKey(0)
            self._close_debug_windows()

        return {
            "regions": regions,
            "num_regions": len(regions),
        }


class DynamicRangeDetector(ChartDetector):
    """Detector for Dynamic Range charts (36-patch, Xyla, etc.)."""

    def __init__(self, debug: bool = False):
        """
        Initialize Dynamic Range detector.

        Args:
            debug: Enable debug visualization
        """
        super().__init__(debug)

    def detect_chart_boundary(self, image: np.ndarray) -> Optional[BoundingBox]:
        """
        Detect the main chart boundary, excluding registration marks and labels.

        Args:
            image: Input image (BGR or grayscale)

        Returns:
            BoundingBox of the chart region, or None if not found
        """
        gray = self.preprocess_image(image)
        h, w = gray.shape

        # Apply binary thresholding to find dark regions
        _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return None

        # Find the largest rectangular contour (likely the chart)
        max_area = 0
        best_rect = None

        for contour in contours:
            area = cv2.contourArea(contour)
            if area > max_area and area > (h * w * 0.1):  # At least 10% of image
                x, y, cw, ch = cv2.boundingRect(contour)
                # Check if it's reasonably rectangular
                aspect_ratio = cw / ch if ch > 0 else 0
                if 0.5 < aspect_ratio < 2.0:  # Reasonable aspect ratio
                    max_area = area
                    best_rect = (x, y, cw, ch)

        if best_rect:
            x, y, cw, ch = best_rect
            return create_axis_aligned_box(x, y, x+cw, y+ch, confidence=0.95, label="Chart")

        return None

    def detect_patches(self, image: np.ndarray,
                      num_patches: int = 36,
                      grid_layout: Optional[Tuple[int, int]] = None) -> List[BoundingBox]:
        """
        Detect grayscale patches in dynamic range chart using image processing.

        Args:
            image: Input image (BGR or grayscale)
            num_patches: Expected number of patches (36 for DR36, 21/26 for Xyla)
            grid_layout: Optional (rows, cols) layout. Auto-detected if None

        Returns:
            List of BoundingBox objects for patches
        """
        gray = self.preprocess_image(image)
        h, w = gray.shape

        # Try to detect chart boundary first
        chart_box = self.detect_chart_boundary(image)
        if chart_box:
            # Crop to chart region
            x, y, cw, ch = chart_box.x, chart_box.y, chart_box.width, chart_box.height
            gray = gray[y:y+ch, x:x+cw]
            offset_x, offset_y = x, y
        else:
            offset_x, offset_y = 0, 0
            cw, ch = w, h

        # Auto-detect grid layout if not provided
        if grid_layout is None:
            if num_patches == 36:
                grid_layout = (6, 6)  # 6x6 grid
            elif num_patches == 21:
                grid_layout = (3, 7)  # 3x7 grid (Xyla 21)
            elif num_patches == 26:
                grid_layout = (2, 13)  # 2x13 grid (Xyla 26)
            else:
                # Try to estimate
                rows = int(np.sqrt(num_patches))
                cols = (num_patches + rows - 1) // rows
                grid_layout = (rows, cols)

        rows, cols = grid_layout

        # Calculate patch dimensions with adaptive margins
        margin_x = int(cw * 0.08)  # Increased margin to avoid borders
        margin_y = int(ch * 0.08)

        usable_width = cw - 2 * margin_x
        usable_height = ch - 2 * margin_y

        patch_width = usable_width // cols
        patch_height = usable_height // rows

        patches = []
        patch_id = 0

        for row in range(rows):
            for col in range(cols):
                if patch_id >= num_patches:
                    break

                x = margin_x + col * patch_width
                y = margin_y + row * patch_height

                # Use 70% of patch size to avoid borders and gaps
                inner_margin_x = int(patch_width * 0.15)
                inner_margin_y = int(patch_height * 0.15)

                x1 = offset_x + x + inner_margin_x
                y1 = offset_y + y + inner_margin_y
                x2 = x1 + patch_width - 2 * inner_margin_x
                y2 = y1 + patch_height - 2 * inner_margin_y

                patch = create_axis_aligned_box(
                    x1, y1, x2, y2,
                    confidence=0.9,
                    label=f"DR_Patch_{patch_id:02d}"
                )
                patches.append(patch)
                patch_id += 1

        return patches

    def detect_all(self, image: np.ndarray, num_patches: int = 36) -> Dict[str, Any]:
        """
        Detect all dynamic range patches.

        Args:
            image: Input image (BGR or grayscale)
            num_patches: Expected number of patches

        Returns:
            Dictionary with detected patches
        """
        patches = self.detect_patches(image, num_patches)

        return {
            "patches": patches,
            "num_patches": len(patches),
        }


class CheckerboardDetector(ChartDetector):
    """Detector for checkerboard patterns."""

    def __init__(self, debug: bool = False):
        """
        Initialize Checkerboard detector.

        Args:
            debug: Enable debug visualization
        """
        super().__init__(debug)

    def detect_corners(self, image: np.ndarray,
                      pattern_size: Tuple[int, int] = (9, 6)) -> Optional[np.ndarray]:
        """
        Detect checkerboard corners using OpenCV.

        Args:
            image: Input image (BGR or grayscale)
            pattern_size: (cols, rows) of internal corners

        Returns:
            Array of corner coordinates, or None if not found
        """
        gray = self.preprocess_image(image)

        # Find checkerboard corners
        ret, corners = cv2.findChessboardCorners(gray, pattern_size, None)

        if ret:
            # Refine corner positions
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            return corners

        return None

    def detect_grid_regions(self, image: np.ndarray,
                           grid_size: Tuple[int, int] = (10, 10)) -> List[BoundingBox]:
        """
        Detect grid regions in checkerboard.

        Args:
            image: Input image (BGR or grayscale)
            grid_size: (rows, cols) grid divisions

        Returns:
            List of BoundingBox objects for grid cells
        """
        h, w = image.shape[:2]
        rows, cols = grid_size

        cell_width = w // cols
        cell_height = h // rows

        regions = []

        for row in range(rows):
            for col in range(cols):
                x = col * cell_width
                y = row * cell_height

                region = create_axis_aligned_box(
                    x, y, x + cell_width, y + cell_height,
                    confidence=1.0,
                    label=f"Grid_R{row}C{col}"
                )
                regions.append(region)

        return regions

    def detect_all(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Detect checkerboard pattern.

        Args:
            image: Input image (BGR or grayscale)

        Returns:
            Dictionary with detected corners and regions
        """
        corners = self.detect_corners(image)
        regions = self.detect_grid_regions(image)

        return {
            "corners": corners,
            "regions": regions,
            "num_corners": len(corners) if corners is not None else 0,
            "num_regions": len(regions),
        }


# ==================== Helper Functions ====================

def convert_boxes_to_patches(boxes: List[BoundingBox],
                            color_names: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """
    Convert BoundingBox objects to patch format for KPI framework.

    Args:
        boxes: List of BoundingBox objects
        color_names: Optional list of color names to assign to patches (for MCC)

    Returns:
        List of patch dictionaries
    """
    if color_names is not None and len(color_names) == len(boxes):
        return [box.to_patch_format(color_name=color_names[i]) for i, box in enumerate(boxes)]
    return [box.to_patch_format() for box in boxes]


def filter_boxes_by_area(boxes: List[BoundingBox],
                        min_area: int = 100,
                        max_area: Optional[int] = None) -> List[BoundingBox]:
    """
    Filter bounding boxes by area.

    Args:
        boxes: List of BoundingBox objects
        min_area: Minimum area threshold
        max_area: Maximum area threshold (None for no limit)

    Returns:
        Filtered list of BoundingBox objects
    """
    filtered = [box for box in boxes if box.area >= min_area]
    if max_area is not None:
        filtered = [box for box in filtered if box.area <= max_area]
    return filtered


def sort_boxes_grid(boxes: List[BoundingBox],
                   rows: int, cols: int) -> List[BoundingBox]:
    """
    Sort bounding boxes in grid order (left-to-right, top-to-bottom).

    Args:
        boxes: List of BoundingBox objects
        rows: Number of rows
        cols: Number of columns

    Returns:
        Sorted list of BoundingBox objects
    """
    # Sort by y-coordinate first (rows), then by x-coordinate (columns)
    sorted_boxes = sorted(boxes, key=lambda b: (b.y, b.x))
    return sorted_boxes


def auto_detect_chart_type(image_path: str) -> str:
    """
    Automatically detect chart type from image.

    Args:
        image_path: Path to chart image

    Returns:
        Chart type: 'mcc', 'esfr', 'dynamic_range', 'checkerboard', or 'unknown'
    """
    # First check filename for hints
    filename = Path(image_path).name.lower()

    # Check for specific chart types in filename
    if 'colorchecker' in filename or 'mcc' in filename or 'macbeth' in filename:
        return 'mcc'

    # eSFR and ISO 12233 charts - check for various naming patterns
    if any(keyword in filename for keyword in ['esfr', 'sfr', '12233', 'iso12233', 'iso-12233',
                                                 'sfrplus', 'sfrreg', 'mtf', 'slanted']):
        return 'esfr'

    if 'checkerboard' in filename or 'checker' in filename:
        return 'checkerboard'

    # Dynamic range charts - be specific to avoid false positives
    if any(keyword in filename for keyword in ['dr36', 'dr_', 'xyla', 'itldr', 'ithdr', 'itwdr',
                                                 'dynamic_range', 'dynamicrange']):
        return 'dynamic_range'

    # Uniformity / Flat Field charts
    if any(keyword in filename for keyword in ['uniformity', 'flatfield', 'flat_field', 'hotdead',
                                                 'hot_dead', 'vignetting', 'shading']):
        return 'uniformity'

    # If filename doesn't give hints, try image analysis
    image = cv2.imread(image_path)
    if image is None:
        return 'unknown'

    # Try MCC detection (look for 4:6 aspect ratio chart)
    mcc_detector = MCCDetector()
    mcc_result = mcc_detector.detect_chart(image)
    if mcc_result is not None and mcc_result.confidence > 0.8:
        # Verify aspect ratio is close to 1.5 (6:4)
        aspect_ratio = mcc_result.width / mcc_result.height
        if 1.2 < aspect_ratio < 1.8:
            return 'mcc'

    # Try checkerboard detection
    checker_detector = CheckerboardDetector()
    corners = checker_detector.detect_corners(image)
    if corners is not None and len(corners) > 20:
        return 'checkerboard'

    # Try eSFR detection (look for slanted edges)
    esfr_detector = eSFRDetector()
    edges = esfr_detector.detect_slanted_edges(image)
    if len(edges) >= 3:
        return 'esfr'

    # Default to unknown (don't assume dynamic_range)
    return 'unknown'


def detect_chart_auto(image_path: str, debug: bool = False) -> Dict[str, Any]:
    """
    Automatically detect chart type and extract bounding boxes.

    Args:
        image_path: Path to chart image
        debug: Enable debug visualization

    Returns:
        Dictionary with chart type and detected regions/patches

    Raises:
        ValueError: If chart type cannot be determined
    """
    chart_type = auto_detect_chart_type(image_path)
    image = cv2.imread(image_path)

    if chart_type == 'mcc':
        detector = MCCDetector(debug=debug)
        result = detector.detect_all(image)
        result['chart_type'] = 'mcc'
    elif chart_type == 'esfr':
        detector = eSFRDetector(debug=debug)
        result = detector.detect_all(image)
        result['chart_type'] = 'esfr'
    elif chart_type == 'checkerboard':
        detector = CheckerboardDetector(debug=debug)
        result = detector.detect_all(image)
        result['chart_type'] = 'checkerboard'
    elif chart_type == 'dynamic_range':
        detector = DynamicRangeDetector(debug=debug)
        result = detector.detect_all(image)
        result['chart_type'] = 'dynamic_range'
    else:
        # Unknown chart type - don't try to process it
        raise ValueError(
            f"Unable to automatically detect chart type for: {Path(image_path).name}\n"
            f"The chart appears to be an unsupported type or the image quality is insufficient.\n"
            f"Supported types: MCC (ColorChecker), eSFR (ISO 12233), Dynamic Range (DR36/Xyla), Checkerboard\n"
            f"Please verify the chart type or use a manual detection method."
        )

    return result

