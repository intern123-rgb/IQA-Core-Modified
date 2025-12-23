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


# ==============================
# Utilities
# ==============================

def convert_numpy_types(obj):
    """Recursively convert numpy types to Python native types."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(v) for v in obj]
    return obj


# ==============================
# Chart Data Validation
# ==============================

def validate_chart_data(chart_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize + validate chart_data so Jinja never breaks.
    Matches keys expected by report.html.
    """
    if not isinstance(chart_data, dict):
        return {}

    # ---- Normalize legacy keys ----
    key_map = {
        "chartgroups": "chart_groups",
        "standardcharts": "standard_charts",
        "edgeanalysistabs": "edge_analysis_tabs",
    }

    for old, new in key_map.items():
        if old in chart_data and new not in chart_data:
            chart_data[new] = chart_data.pop(old)

    # ---- Validate chart_groups ----
    if "chart_groups" in chart_data and isinstance(chart_data["chart_groups"], list):
        for group in chart_data["chart_groups"]:
            if not isinstance(group, dict):
                continue
            charts = group.get("charts", {})
            if not isinstance(charts, dict):
                group["charts"] = {}
                continue

            clean_charts = {}
            for k, v in charts.items():
                if not isinstance(v, dict):
                    continue
                if v.get("type") != "heatmap":
                    v.setdefault("labels", [])
                    v.setdefault("datasets", [])
                clean_charts[k] = v
            group["charts"] = clean_charts

    # ---- Validate standard_charts ----
    if "standard_charts" in chart_data and isinstance(chart_data["standard_charts"], dict):
        clean_std = {}
        for k, v in chart_data["standard_charts"].items():
            if not isinstance(v, dict):
                continue
            if v.get("type") != "heatmap":
                v.setdefault("labels", [])
                v.setdefault("datasets", [])
            clean_std[k] = v
        chart_data["standard_charts"] = clean_std

    # ---- Validate edge_analysis_tabs ----
    if "edge_analysis_tabs" in chart_data and isinstance(chart_data["edge_analysis_tabs"], list):
        for tab in chart_data["edge_analysis_tabs"]:
            if not isinstance(tab, dict):
                continue
            for key in ("esf_chart", "lsf_chart"):
                if key in tab and isinstance(tab[key], dict):
                    tab[key].setdefault("labels", [])
                    tab[key].setdefault("datasets", [])

    return chart_data


# ==============================
# Spider Chart
# ==============================

def generate_spider_chart(scores: Dict[str, float], output_path: str):
    categories = list(scores.keys())
    values = list(scores.values())

    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    values += values[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    plt.xticks(angles[:-1], categories, size=10)
    ax.set_rlabel_position(0)
    plt.yticks([20, 40, 60, 80, 100])
    plt.ylim(0, 100)

    ax.plot(angles, values, linewidth=1)
    ax.fill(angles, values, alpha=0.1)

    plt.title("IQ Score Analysis", y=1.1)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


# ==============================
# HTML Report Generator
# ==============================

def generate_html_report(reports: List[Dict[str, Any]], output_path: str):
    total_score = 0
    scores_for_chart = []
    processed_reports = []

    for report in reports:
        score = report.get("report", {}).get("score", 0)
        total_score += score
        scores_for_chart.append(score)

        # Relative paths
        if report.get("results_viz"):
            report["results_viz_rel"] = Path(report["results_viz"]).name
        else:
            report["results_viz_rel"] = ""

        if report.get("detection_viz"):
            report["detection_viz_rel"] = Path(report["detection_viz"]).name
        else:
            report["detection_viz_rel"] = ""

        processed_reports.append(report)

    global_score = total_score / len(processed_reports) if processed_reports else 0

    # Spider chart
    spider_chart_rel = None
    if processed_reports:
        scores = {
            r.get("chart_name", f"C{i}"): r.get("report", {}).get("score", 0)
            for i, r in enumerate(processed_reports)
        }
        spider_path = Path(output_path).parent / "spider_chart.png"
        generate_spider_chart(scores, spider_path)
        spider_chart_rel = "spider_chart.png"

    # Convert numpy → python
    processed_reports = convert_numpy_types(processed_reports)

    # Validate chart_data
    for r in processed_reports:
        if "report" in r and "chart_data" in r["report"]:
            r["report"]["chart_data"] = validate_chart_data(
                r["report"]["chart_data"]
            )

    # Jinja setup
    template_dir = None
    for root in [Path.cwd(), Path(__file__).resolve().parent.parent]:
        if (root / "templates").exists():
            template_dir = root / "templates"
            break

    if template_dir is None:
        raise RuntimeError("templates/report.html not found")

    env = Environment(loader=FileSystemLoader(str(template_dir)))
    template = env.get_template("report.html")

    html = template.render(
        reports=processed_reports,
        global_score=global_score,
        spider_chart_path=spider_chart_rel,
        generated_at=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )

    Path(output_path).write_text(html, encoding="utf-8")