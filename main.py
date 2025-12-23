"""
KPI Evaluation Workflow - Chart Processor Architecture

Factory-based architecture for ISP/camera quality testing with support for:
- MCC (MacBeth Color Checker)
- eSFR (ISO 12233)
- Dynamic Range / HDR charts

Features:
- Auto-detection of chart types
- Modular chart processors
- Programmatic configuration (no external config files required)
- Imatest-style visualizations
- Manual ROI marking support

Usage:
    python main.py
    python main.py --debug  # Enable debug mode with intermediate detection steps

For documentation, see README_CHART_PROCESSORS.md
"""

import sys
import cv2
import numpy as np
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

# Import chart processor architecture
from chart_processors import ChartProcessorFactory
from chart_processors.detection_utils import auto_detect_chart_type
from visualizations import ChartVisualizer
from visualizations.report_generator import generate_html_report


class KPIWorkflow:
    """Simplified KPI evaluation workflow using chart processors."""

    def __init__(self, output_dir: Optional[str] = None, debug: bool = False):
        """
        Initialize the workflow.

        Args:
            output_dir: Output directory (defaults to 'output')
            debug: Enable debug mode (saves intermediate detection steps)
        """
        # Initialize factory with auto-registration
        ChartProcessorFactory.initialize()

        # Set output directory
        self.debug = debug
        if output_dir is None:
            output_dir = "output"

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize visualizer
        self.visualizer = ChartVisualizer(self.output_dir)

        print(f"[OK] Initialized KPI Workflow with Chart Processor Architecture")
        print(f"[OK] Output directory: {self.output_dir}")
        print(f"[OK] Supported chart types: {ChartProcessorFactory.get_supported_types()}")

    def load_image(self, chart_path: str) -> tuple[np.ndarray, str]:
        """Load chart image."""
        print("\n" + "="*70)
        print("STEP 1: Loading Test Chart")
        print("="*70)

        chart_path = Path(chart_path)

        if not chart_path.exists():
            raise FileNotFoundError(f"Chart not found: {chart_path}")

        image = cv2.imread(str(chart_path))

        if image is None:
            raise ValueError(f"Failed to load image: {chart_path}")

        print(f"[OK] Loaded chart: {chart_path.name}")
        print(f"[OK] Image size: {image.shape[1]}x{image.shape[0]}")

        return image, str(chart_path)

    def run_complete_workflow(self, chart_path: str) -> Dict[str, Any]:
        """
        Run the complete end-to-end workflow using chart processors.

        Args:
            chart_path: Path to chart image

        Returns:
            Dictionary with all results and output paths
        """
        print("\n" + "="*70)
        print("KPI EVALUATION - CHART PROCESSOR ARCHITECTURE")
        print("="*70)
        print(f"Chart: {chart_path}")
        print(f"Output: {self.output_dir}")

        try:
            # Step 1: Load image
            image, chart_path_str = self.load_image(chart_path)
            chart_name = Path(chart_path).stem
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            # Step 2: Auto-detect chart type
            print("\n" + "="*70)
            print("STEP 2: Automatic Chart Type Detection")
            print("="*70)

            chart_type = auto_detect_chart_type(chart_path_str)
            print(f"[OK] Detected chart type: {chart_type.upper()}")

            # Step 3: Create processor using factory
            print("\n" + "="*70)
            print("STEP 3: Creating Chart Processor")
            print("="*70)

            processor = ChartProcessorFactory.create(chart_type, self.output_dir, debug=self.debug)
            print(f"[OK] Created processor: {processor.__class__.__name__}")
            print(f"[OK] Display name: {processor.get_display_name()}")
            print(f"[OK] Supported KPIs: {[kpi.value for kpi in processor.get_supported_kpis()]}")
            if self.debug:
                print(f"[DEBUG] Debug mode enabled - intermediate steps will be saved to output/debug/")

            # Step 4: Detect regions (processor handles identification + detection)
            print("\n" + "="*70)
            print("STEP 4: Chart Identification & Region Detection")
            print("="*70)

            detection_result = processor.detect_regions(image, chart_path_str)

            # Check if chart was identified
            if not detection_result.get('is_valid', False):
                error_msg = detection_result.get('error', 'Unknown error')
                print(f"[ERROR] Chart identification failed: {error_msg}")
                print(f"[INFO] Confidence: {detection_result.get('confidence', 0.0):.2f}")
                if 'identification' in detection_result:
                    features = detection_result['identification'].get('features', {})
                    print(f"[INFO] Features detected: {features}")
                return {
                    'success': False,
                    'error': error_msg,
                    'chart_path': chart_path,
                    'confidence': detection_result.get('confidence', 0.0)
                }


            # Chart identified successfully
            print(f"[OK] Chart identified: {detection_result['identification']['chart_type']}")
            print(f"[OK] Confidence: {detection_result['confidence']:.2f}")
            print(f"[OK] Detected {detection_result['num_regions']} regions")

            # Show identification features
            if 'identification' in detection_result:
                features = detection_result['identification'].get('features', {})
                print(f"[INFO] Identification features:")
                for key, value in features.items():
                    print(f"       - {key}: {value}")

            # Step 5: Visualize detection
            print("\n" + "="*70)
            print("STEP 5: Detection Visualization")
            print("="*70)

            detection_viz_path = self.visualizer.visualize_detection(
                image, detection_result, chart_type, chart_name, timestamp
            )
            print(f"[OK] Saved detection visualization: {detection_viz_path}")

            # Step 6: Calculate KPIs
            print("\n" + "="*70)
            print("STEP 6: KPI Calculation (IQ Analysis Mode)")
            print("="*70)

            kpi_results = processor.calculate_kpis(
                chart_path_str,
                detection_result['regions'],
                is_iq_analysis=True
            )
            print(f"[OK] Calculated {len(kpi_results)} KPIs")
            # print(f"[OK] Calculated KPI values : {kpi_results}")

            # Step 7: Visualize results
            print("\n" + "="*70)
            print("STEP 7: IQ Analysis Visualization")
            print("="*70)

            results_viz_path = self.visualizer.visualize_results(
                kpi_results, chart_type, chart_name, timestamp
            )
            print(f"[OK] Saved results visualization: {results_viz_path}")

            # Step 8: Generate Report Analysis
            print("\n" + "="*70)
            print("STEP 8: Generating Report Analysis")
            print("="*70)

            report_data = processor.report(kpi_results)
            print(f"[OK] Generated report analysis")
            print(f"[OK] Score: {report_data.get('score', 0):.1f}/100")
            print(f"[OK] Status: {report_data.get('status', 'UNKNOWN')}")
            
            # Debug: Print chart_data structure
            if 'chart_data' in report_data:
                print(f"[DEBUG] Chart data keys: {list(report_data['chart_data'].keys())}")
                if 'luminance_uniformity_map' in report_data['chart_data']:
                    print(f"[DEBUG] Luminance uniformity map found with data shape: {len(report_data['chart_data']['luminance_uniformity_map'].get('data', []))}x{len(report_data['chart_data']['luminance_uniformity_map'].get('data', [[]])[0]) if report_data['chart_data']['luminance_uniformity_map'].get('data') else 0}")
                else:
                    print("[DEBUG] No luminance_uniformity_map in chart_data")
            else:
                print("[DEBUG] No chart_data in report_data")

            # Return results
            return {
                'success': True,
                'chart_type': chart_type,
                'chart_name': chart_name,
                'num_regions': detection_result['num_regions'],
                'kpi_results': kpi_results,
                'detection_viz': detection_viz_path,
                'results_viz': results_viz_path,
                'report': report_data
            }

        except Exception as e:
            print(f"\n[ERROR] Workflow failed: {e}")
            import traceback
            traceback.print_exc()
            return {
                'success': False,
                'error': str(e),
                'chart_path': chart_path,
            }


def main():
    """Main entry point."""
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='KPI Evaluation Workflow - Chart Processor Architecture')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode (saves intermediate detection steps)')
    parser.add_argument('--output', type=str, default='output', help='Output directory (default: output)')
    parser.add_argument('--image', type=str, help='Path to a specific image to process')
    args = parser.parse_args()

    # Initialize workflow
    workflow = KPIWorkflow(output_dir=args.output, debug=args.debug)

    # Test charts - using reference charts for reliable testing
    if args.image:
        test_charts = [("Custom Image", args.image)]
    else:
        test_charts = [
            ("MCC Chart", "input_charts/mcc/ColorChecker_2592x1536_12bits_RGGB_ISO_100_proc.png"),
            # ("MCC Chart", "input_charts/mcc/STM32MP25XX_RGGB_12bit_2592x1940_MCC_proc.png"),
            ("eSFR Chart", "input_charts/esfr/esfr_d65_proc.png"),
            # ("eSFR Chart", "input_charts/esfr/esfr_d65_raw.jpg"),
            # ("Texture/Spilled Coins Chart", "input_charts/spilled_coin/spilled_coins_chart.JPG"),
            # ("Texture/Spilled Coins Chart", "input_charts/spilled_coin/spilled_coins_chart copy.JPG"),
            # ("Texture/Spilled Coins Chart", "input_charts/spilled_coin/spilled_coins_1.jpg"),
            ("Texture/Spilled Coins Chart", "input_charts/spilled_coin/TE276_lowcontrast_500.jpg"),
            # ("Texture/Spilled Coins Chart", "input_charts/spilled_coin/Dead_leaves_chart.jpg"),
            # ("Texture/Spilled Coins Chart", "input_charts/spilled_coin/spilled_coins_proc.png"),
            # ("Texture/Spilled Coins Chart", "input_charts/spilled_coin/spilled_coins.jpg"),
            # ("HDR/Dynamic Range Chart", "input_charts/hdr/img_26.66ms_0000.png"),
            # ("HDR/Dynamic Range Chart", "input_charts/hdr/img_33.08ms_0000.png"),
            ("HDR/Dynamic Range Chart", "input_charts/hdr/itldr36_2.jpg"),
            ("Uniformity / Flat Field Chart", "input_charts/uniformity/Uniformity-HotDead_1.jpg"),
        ]

    # Process all charts
    results = []
    for chart_label, chart_path in test_charts:
        print(f"\n\n{'='*70}")
        print(f"PROCESSING: {chart_label}")
        print(f"{'='*70}")

        result = workflow.run_complete_workflow(chart_path)
        results.append((chart_label, result))

    # Print summary
    print("\n\n" + "="*70)
    print("WORKFLOW SUMMARY")
    print("="*70)
    print(f"Total charts processed: {len(results)}")

    successful = sum(1 for _, r in results if r['success'])
    failed = len(results) - successful

    print(f"[SUCCESS] Successful: {successful}")
    print(f"[FAILED] Failed: {failed}")

    for chart_label, result in results:
        if result['success']:
            print(f"\n[SUCCESS] {chart_label}")
            print(f"  Chart Type: {result['chart_type']}")
            print(f"  Regions: {result['num_regions']}")
            print(f"  Detection Viz: {result['detection_viz']}")
            print(f"  Results Viz: {result['results_viz']}")
        else:
            print(f"\n[FAILED] {chart_label}")
            print(f"  Error: {result['error']}")

    if failed == 0:
        print(f"\n{'='*70}")
        print("[SUCCESS] All charts processed successfully!")
        print(f"{'='*70}")

    # Generate consolidated report
    if results:
        print("\n\n" + "="*70)
        print("GENERATING GLOBAL REPORT")
        print("="*70)

        successful_results = [r for _, r in results if r['success']]
        if successful_results:
            report_path = Path(args.output) / "index.html"
            generate_html_report(successful_results, str(report_path))
            print(f"[OK] Generated global report: {report_path}")
            print(f"[OK] Generated spider chart: {Path(args.output) / 'spider_chart.png'}")
        else:
            print("[WARNING] No successful results to report.")


if __name__ == "__main__":
    main()
