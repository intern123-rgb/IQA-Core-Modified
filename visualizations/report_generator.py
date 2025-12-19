"""
Report Generator Module.

Handles generation of consolidated HTML reports and spider charts for IQ analysis.
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Dict, List, Any
import datetime
from jinja2 import Environment, FileSystemLoader

def convert_numpy_types(obj):
    """Recursively convert numpy types to Python native types for JSON serialization."""
    import numpy as np

    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    else:
        return obj

def generate_spider_chart(scores: Dict[str, float], output_path: str):
    """
    Generate a spider/radar chart for IQ scores.

    Args:
        scores: Dictionary mapping category names to scores (0-100)
        output_path: Path to save the chart image
    """
    categories = list(scores.keys())
    values = list(scores.values())

    # Number of variables
    N = len(categories)

    # Compute angle for each axis
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    values += values[:1]  # Close the loop
    angles += angles[:1]  # Close the loop

    # Initialize plot
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))

    # Draw one axe per variable + add labels
    plt.xticks(angles[:-1], categories, color='grey', size=10)

    # Draw ylabels
    ax.set_rlabel_position(0)
    plt.yticks([20, 40, 60, 80, 100], ["20", "40", "60", "80", "100"], color="grey", size=7)
    plt.ylim(0, 100)

    # Plot data
    ax.plot(angles, values, linewidth=1, linestyle='solid')
    ax.fill(angles, values, 'b', alpha=0.1)

    plt.title("IQ Score Analysis", size=15, color='blue', y=1.1)

    plt.savefig(output_path, bbox_inches='tight')
    plt.close()

def generate_html_report(reports: List[Dict[str, Any]], output_path: str):
    """
    Generate a consolidated HTML report using Jinja2.

    Args:
        reports: List of report dictionaries from processors
        output_path: Path to save the HTML file
    """

    # Calculate global score
    total_score = 0
    count = 0
    scores_for_chart = {}

    # Prepare data for template
    processed_reports = []

    for report in reports:
        chart_name = report.get('chart_name', 'Unknown')
        score = report.get('report', {}).get('score', 0)
        total_score += score
        count += 1
        scores_for_chart[chart_name] = score

        # Add relative path for visualization
        viz_path = report.get('results_viz', '')
        if viz_path:
            report['results_viz_rel'] = Path(viz_path).name
        else:
            report['results_viz_rel'] = ""

        # Add relative path for detection visualization
        det_path = report.get('detection_viz', '')
        if det_path:
            report['detection_viz_rel'] = Path(det_path).name
        else:
            report['detection_viz_rel'] = ""

        processed_reports.append(report)

    global_score = total_score / count if count > 0 else 0

    # Generate spider chart
    spider_chart_path = Path(output_path).parent / "spider_chart.png"
    if scores_for_chart:
        generate_spider_chart(scores_for_chart, str(spider_chart_path))
        spider_chart_rel = "spider_chart.png"
    else:
        spider_chart_rel = None

    # Setup Jinja2 environment
    # Assuming templates are in 'templates' directory at project root
    # We need to find the project root relative to this file
    # This file is in visualizations/report_generator.py
    # So project root is ../../

    project_root = Path(__file__).resolve().parent.parent.parent
    # Or simpler, assume we run from project root, so 'templates' is in CWD
    # But better to be robust

    # Try to find templates dir
    possible_roots = [
        Path.cwd(),
        Path(__file__).resolve().parent.parent,
        Path(__file__).resolve().parent.parent.parent
    ]

    template_dir = None
    for root in possible_roots:
        if (root / "templates").exists():
            template_dir = root / "templates"
            break

    if template_dir is None:
        # Fallback to creating it in CWD if not found (should have been created)
        template_dir = Path.cwd() / "templates"
        template_dir.mkdir(exist_ok=True)
        print(f"[WARNING] Templates directory not found, using {template_dir}")

    env = Environment(loader=FileSystemLoader(str(template_dir)))

    try:
        template = env.get_template("report.html")
    except Exception as e:
        print(f"[ERROR] Could not load template report.html: {e}")
        # Fallback to simple string if template fails?
        # For now, let's raise or print error
        return

    # Render template
    # Convert numpy types to Python types for JSON serialization
    processed_reports = convert_numpy_types(processed_reports)

    html_content = template.render(
        reports=processed_reports,
        global_score=global_score,
        spider_chart_path=spider_chart_rel,
        generated_at=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
