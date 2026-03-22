"""Report export module for medical record tension detection.

Supports exporting TensionReport to JSON, CSV, and HTML formats.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .models import TensionReport
from .pipeline import get_tension_label

logger = logging.getLogger(__name__)

# Template directory relative to this file
_TEMPLATES_DIR = Path(__file__).parent.parent / "templates"


def _get_jinja_env() -> Environment:
    """Get configured Jinja2 environment for templates."""
    templates_path = _TEMPLATES_DIR
    if not templates_path.exists():
        templates_path = Path(__file__).parent.parent / "templates"

    env = Environment(
        loader=FileSystemLoader(str(templates_path)),
        autoescape=select_autoescape(["html", "xml"]),
    )
    return env


def _get_severity_color(score: float) -> str:
    """Get color for a tension score."""
    if score < 3:
        return "#10b981"  # green
    elif score < 6:
        return "#f59e0b"  # yellow/orange
    elif score < 10:
        return "#f97316"  # orange
    else:
        return "#ef4444"  # red


def _get_severity_label(score: float) -> tuple[str, str]:
    """Get (label, description) for a tension score."""
    return get_tension_label(score)


def export_report(
    report: TensionReport,
    format: str = "json",
    output_path: Optional[str] = None,
) -> str:
    """Export a tension report to the specified format.

    Args:
        report: The TensionReport to export
        format: Export format - "json", "csv", or "html"
        output_path: Optional file path to write to; if None, returns string

    Returns:
        Exported content as string (if output_path is None)

    Raises:
        ValueError: If format is not supported
    """
    if format == "json":
        return _export_json(report, output_path)
    elif format == "csv":
        return _export_csv(report, output_path)
    elif format == "html":
        return _export_html(report, output_path)
    else:
        raise ValueError(f"Unsupported export format: {format}. Supported: json, csv, html")


def _export_json(report: TensionReport, output_path: Optional[str] = None) -> str:
    """Export report to JSON format.

    Args:
        report: The tension report to export
        output_path: Optional file path to write to

    Returns:
        JSON string (if output_path is None)
    """
    report_dict = report.model_dump(mode="json")
    # Convert datetime to ISO format string
    if isinstance(report_dict.get("generated_at"), datetime):
        report_dict["generated_at"] = report_dict["generated_at"].isoformat()

    json_str = json.dumps(report_dict, ensure_ascii=False, indent=2)

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(json_str)
        logger.info(f"JSON report saved to: {output_path}")

    return json_str


def _export_csv(report: TensionReport, output_path: Optional[str] = None) -> str:
    """Export report to CSV format with expanded contradiction pairs.

    Each contradiction pair becomes one row in the CSV.

    Args:
        report: The tension report to export
        output_path: Optional file path to write to

    Returns:
        CSV string (if output_path is None)
    """
    fieldnames = [
        "patient_id",
        "total_records",
        "total_claims",
        "tension_score",
        "tension_label",
        "generated_at",
        # Contradiction pair fields
        "pair_id",
        "contradiction_type",
        "severity",
        "is_explainable",
        # Claim A
        "claim_a_id",
        "claim_a_type",
        "claim_a_subject",
        "claim_a_predicate",
        "claim_a_details",
        "claim_a_record_id",
        # Claim B
        "claim_b_id",
        "claim_b_type",
        "claim_b_subject",
        "claim_b_predicate",
        "claim_b_details",
        "claim_b_record_id",
        # Explanation
        "explanation",
    ]

    label, _ = _get_severity_label(report.tension_score)
    generated_at_str = report.generated_at.strftime("%Y-%m-%d %H:%M:%S") if isinstance(report.generated_at, datetime) else str(report.generated_at)

    rows = []
    if report.contradiction_pairs:
        for pair in report.contradiction_pairs:
            rows.append({
                "patient_id": report.patient_id,
                "total_records": report.total_records,
                "total_claims": report.total_claims,
                "tension_score": report.tension_score,
                "tension_label": label,
                "generated_at": generated_at_str,
                "pair_id": pair.pair_id,
                "contradiction_type": pair.contradiction_type,
                "severity": pair.severity,
                "is_explainable": "是" if pair.is_explainable else "否",
                "claim_a_id": pair.claim_a.claim_id,
                "claim_a_type": pair.claim_a.claim_type.value if hasattr(pair.claim_a.claim_type, 'value') else str(pair.claim_a.claim_type),
                "claim_a_subject": pair.claim_a.subject,
                "claim_a_predicate": pair.claim_a.predicate,
                "claim_a_details": pair.claim_a.details,
                "claim_a_record_id": pair.claim_a.record_id,
                "claim_b_id": pair.claim_b.claim_id,
                "claim_b_type": pair.claim_b.claim_type.value if hasattr(pair.claim_b.claim_type, 'value') else str(pair.claim_b.claim_type),
                "claim_b_subject": pair.claim_b.subject,
                "claim_b_predicate": pair.claim_b.predicate,
                "claim_b_details": pair.claim_b.details,
                "claim_b_record_id": pair.claim_b.record_id,
                "explanation": pair.explanation,
            })
    else:
        # No contradictions - still output header row with report metadata
        rows.append({
            "patient_id": report.patient_id,
            "total_records": report.total_records,
            "total_claims": report.total_claims,
            "tension_score": report.tension_score,
            "tension_label": label,
            "generated_at": generated_at_str,
            "pair_id": "",
            "contradiction_type": "",
            "severity": "",
            "is_explainable": "",
            "claim_a_id": "",
            "claim_a_type": "",
            "claim_a_subject": "",
            "claim_a_predicate": "",
            "claim_a_details": "",
            "claim_a_record_id": "",
            "claim_b_id": "",
            "claim_b_type": "",
            "claim_b_subject": "",
            "claim_b_predicate": "",
            "claim_b_details": "",
            "claim_b_record_id": "",
            "explanation": "未检测到矛盾对",
        })

    output = []
    output.append(",".join(fieldnames))
    for row in rows:
        values = []
        for field in fieldnames:
            val = str(row.get(field, "")).replace('"', '""')
            if ',' in val or '"' in val or '\n' in val:
                val = f'"{val}"'
            values.append(val)
        output.append(",".join(values))

    csv_str = "\n".join(output)

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8-sig") as f:
            f.write(csv_str)
        logger.info(f"CSV report saved to: {output_path}")

    return csv_str


def _export_html(report: TensionReport, output_path: Optional[str] = None) -> str:
    """Export report to HTML format with styling.

    Args:
        report: The tension report to export
        output_path: Optional file path to write to

    Returns:
        HTML string (if output_path is None)
    """
    try:
        env = _get_jinja_env()
        template = env.get_template("report_template.html")
    except Exception:
        # Fallback to inline template if file not found
        template = _get_inline_template()

    label, description = _get_severity_label(report.tension_score)
    score_color = _get_severity_color(report.tension_score)

    # Sort contradictions by severity descending
    sorted_pairs = sorted(report.contradiction_pairs, key=lambda p: p.severity, reverse=True)

    # Build contradiction pairs data for template
    contradiction_data = []
    for pair in sorted_pairs:
        contradiction_data.append({
            "pair_id": pair.pair_id,
            "contradiction_type": pair.contradiction_type,
            "severity": pair.severity,
            "severity_stars": "★" * pair.severity + "☆" * (5 - pair.severity),
            "is_explainable": "是" if pair.is_explainable else "否",
            "explanation": pair.explanation,
            "claim_a": {
                "type": pair.claim_a.claim_type.value if hasattr(pair.claim_a.claim_type, 'value') else str(pair.claim_a.claim_type),
                "subject": pair.claim_a.subject,
                "predicate": pair.claim_a.predicate,
                "details": pair.claim_a.details,
                "record_id": pair.claim_a.record_id,
            },
            "claim_b": {
                "type": pair.claim_b.claim_type.value if hasattr(pair.claim_b.claim_type, 'value') else str(pair.claim_b.claim_type),
                "subject": pair.claim_b.subject,
                "predicate": pair.claim_b.predicate,
                "details": pair.claim_b.details,
                "record_id": pair.claim_b.record_id,
            },
        })

    # Severity breakdown
    severity_breakdown = {i: 0 for i in range(1, 6)}
    for pair in report.contradiction_pairs:
        severity_breakdown[pair.severity] = severity_breakdown.get(pair.severity, 0) + 1

    html_content = template.render(
        patient_id=report.patient_id,
        total_records=report.total_records,
        total_claims=report.total_claims,
        tension_score=report.tension_score,
        score_color=score_color,
        tension_label=label,
        tension_description=description,
        generated_at=report.generated_at.strftime("%Y-%m-%d %H:%M:%S") if isinstance(report.generated_at, datetime) else str(report.generated_at),
        contradiction_count=len(report.contradiction_pairs),
        contradiction_data=contradiction_data,
        severity_breakdown=severity_breakdown,
        has_contradictions=len(report.contradiction_pairs) > 0,
    )

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html_content)
        logger.info(f"HTML report saved to: {output_path}")

    return html_content


def _get_inline_template():
    """Get an inline Jinja2 template as fallback when template file is not available."""
    from jinja2 import Template
    inline_template = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>病历张力报告 - {{ patient_id }}</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; line-height: 1.6; color: #1f2937; background: #f9fafb; }
        .container { max-width: 900px; margin: 0 auto; padding: 20px; }
        .cover { background: linear-gradient(135deg, #1e3a5f 0%, #2563eb 100%); color: white; padding: 40px; border-radius: 12px; margin-bottom: 24px; text-align: center; }
        .cover h1 { font-size: 28px; margin-bottom: 8px; }
        .cover .subtitle { opacity: 0.9; margin-bottom: 24px; }
        .score-badge { display: inline-block; background: {{ score_color }}; color: white; padding: 16px 32px; border-radius: 50%; font-size: 36px; font-weight: bold; margin-bottom: 16px; }
        .score-label { display: block; font-size: 14px; opacity: 0.9; margin-bottom: 4px; }
        .report-meta { display: flex; justify-content: center; gap: 24px; flex-wrap: wrap; margin-top: 16px; }
        .report-meta span { background: rgba(255,255,255,0.2); padding: 6px 14px; border-radius: 20px; font-size: 14px; }
        .summary-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-bottom: 24px; }
        .card { background: white; border-radius: 8px; padding: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
        .card h3 { font-size: 14px; color: #6b7280; margin-bottom: 8px; }
        .card .value { font-size: 28px; font-weight: bold; color: #1f2937; }
        .severity-legend { display: flex; justify-content: center; gap: 12px; margin-bottom: 24px; }
        .legend-item { display: flex; align-items: center; gap: 4px; font-size: 13px; }
        .severity-bar { height: 8px; border-radius: 4px; }
        .contradiction-section { background: white; border-radius: 8px; padding: 24px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); margin-bottom: 24px; }
        .contradiction-section h2 { margin-bottom: 16px; color: #1f2937; border-bottom: 2px solid #e5e7eb; padding-bottom: 8px; }
        .contradiction-card { border: 1px solid #e5e7eb; border-radius: 8px; padding: 16px; margin-bottom: 16px; }
        .contradiction-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; }
        .contradiction-type { font-weight: 600; color: #1f2937; }
        .severity-badge { padding: 4px 12px; border-radius: 12px; font-size: 12px; font-weight: 600; }
        .severity-1 { background: #dcfce7; color: #166534; }
        .severity-2 { background: #fef9c3; color: #854d0e; }
        .severity-3 { background: #fed7aa; color: #9a3412; }
        .severity-4 { background: #fecaca; color: #b91c1c; }
        .severity-5 { background: #fca5a5; color: #991b1b; }
        .claim-pair { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 12px; }
        .claim-box { background: #f9fafb; border-radius: 6px; padding: 12px; }
        .claim-label { font-size: 11px; text-transform: uppercase; color: #6b7280; font-weight: 600; }
        .claim-type { font-size: 12px; color: #2563eb; margin-bottom: 4px; }
        .claim-subject { font-weight: 600; margin-bottom: 2px; }
        .claim-predicate { font-size: 14px; color: #374151; }
        .claim-details { font-size: 12px; color: #6b7280; margin-top: 4px; }
        .explanation-box { background: #fffbeb; border-left: 4px solid #f59e0b; padding: 12px; border-radius: 0 6px 6px 0; }
        .explanation-label { font-size: 12px; font-weight: 600; color: #92400e; margin-bottom: 4px; }
        .explanation-text { font-size: 14px; color: #78350f; }
        .explainable-tag { display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 11px; margin-top: 8px; }
        .explainable-tag.yes { background: #dcfce7; color: #166534; }
        .explainable-tag.no { background: #fee2e2; color: #991b1b; }
        .no-contradictions { text-align: center; padding: 40px; color: #6b7280; }
        .no-contradictions .icon { font-size: 48px; margin-bottom: 12px; }
        .footer { text-align: center; padding: 16px; color: #9ca3af; font-size: 12px; }
        @media print { body { background: white; } .cover { box-shadow: none; } }
    </style>
</head>
<body>
    <div class="container">
        <div class="cover">
            <h1>🏥 病历张力检测报告</h1>
            <p class="subtitle">Medical Record Tension Detection Report</p>
            <div class="score-badge">
                <span class="score-label">张力评分</span>
                {{ "%.2f"|format(tension_score) }}
            </div>
            <p style="font-size: 18px; margin-bottom: 8px;">{{ tension_label }} — {{ tension_description }}</p>
            <div class="report-meta">
                <span>👤 {{ patient_id }}</span>
                <span>📋 {{ total_records }} 条记录</span>
                <span>💡 {{ total_claims }} 条主张</span>
                <span>⏰ {{ generated_at }}</span>
            </div>
        </div>

        <div class="summary-cards">
            <div class="card">
                <h3>张力评分</h3>
                <div class="value" style="color: {{ score_color }}">{{ "%.2f"|format(tension_score) }}</div>
            </div>
            <div class="card">
                <h3>矛盾对数量</h3>
                <div class="value">{{ contradiction_count }}</div>
            </div>
            <div class="card">
                <h3>病历记录数</h3>
                <div class="value">{{ total_records }}</div>
            </div>
            <div class="card">
                <h3>提取主张数</h3>
                <div class="value">{{ total_claims }}</div>
            </div>
        </div>

        <div class="severity-legend">
            {% for i in range(1, 6) %}
            <div class="legend-item">
                <span class="severity-bar" style="background: {% if i == 1 %}#dcfce7{% elif i == 2 %}#fef9c3{% elif i == 3 %}#fed7aa{% elif i == 4 %}#fecaca{% else %}#fca5a5{% endif %}"></span>
                {{ severity_breakdown[i] }} 个 (严重程度 {{ i }})
            </div>
            {% endfor %}
        </div>

        <div class="contradiction-section">
            <h2>矛盾对详情</h2>
            {% if has_contradictions %}
                {% for item in contradiction_data %}
                <div class="contradiction-card">
                    <div class="contradiction-header">
                        <span class="contradiction-type">{{ item.contradiction_type }}</span>
                        <span class="severity-badge severity-{{ item.severity }}">{{ item.severity_stars }} 严重程度 {{ item.severity }}/5</span>
                    </div>
                    <div class="claim-pair">
                        <div class="claim-box">
                            <div class="claim-label">主张 A</div>
                            <div class="claim-type">{{ item.claim_a.type }}</div>
                            <div class="claim-subject">{{ item.claim_a.subject }}</div>
                            <div class="claim-predicate">{{ item.claim_a.predicate }}</div>
                            {% if item.claim_a.details %}<div class="claim-details">{{ item.claim_a.details }}</div>{% endif %}
                        </div>
                        <div class="claim-box">
                            <div class="claim-label">主张 B</div>
                            <div class="claim-type">{{ item.claim_b.type }}</div>
                            <div class="claim-subject">{{ item.claim_b.subject }}</div>
                            <div class="claim-predicate">{{ item.claim_b.predicate }}</div>
                            {% if item.claim_b.details %}<div class="claim-details">{{ item.claim_b.details }}</div>{% endif %}
                        </div>
                    </div>
                    <div class="explanation-box">
                        <div class="explanation-label">解释</div>
                        <div class="explanation-text">{{ item.explanation }}</div>
                        <span class="explainable-tag {% if item.is_explainable %}yes{% else %}no{% endif %}">{{ item.is_explainable }}</span>
                    </div>
                </div>
                {% endfor %}
            {% else %}
                <div class="no-contradictions">
                    <div class="icon">✅</div>
                    <p>未检测到矛盾对，病历一致性良好</p>
                </div>
            {% endif %}
        </div>

        <div class="footer">
            <p>由病历张力检测系统自动生成 | 仅供参考，实际使用请遵循医院规定</p>
            <p>生成时间：{{ generated_at }}</p>
        </div>
    </div>
</body>
</html>"""
    return Template(inline_template)


def get_export_formats() -> list[str]:
    """Return list of supported export formats."""
    return ["json", "csv", "html"]
