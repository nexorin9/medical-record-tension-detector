"""Command-line interface for medical record tension detection."""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from .models import TensionReport
from .pipeline import AnalysisConfig, run_analysis_pipeline, get_tension_label
from .simulator import load_from_json
from .exporter import export_report

__version__ = "0.1.0"

console = Console()


def setup_logging(log_level: str = "INFO") -> None:
    """Configure logging with Rich handler.

    Args:
        log_level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    """
    from .logging import setup_logging as _setup_logging

    _setup_logging(
        level=log_level,
        rich_tracebacks=True,
        show_time=True,
    )


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the CLI.

    Returns:
        Configured ArgumentParser
    """
    parser = argparse.ArgumentParser(
        prog="medical-record-tension-detector",
        description="病历张力检测器 — 用LLM自动提取电子病历中的事实主张，检测逻辑矛盾对。",
    )

    # Version
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    # Global log level (applied before subcommand parsing)
    parser.add_argument(
        "--log-level",
        "-L",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default="INFO",
        help="日志级别（默认: INFO）",
    )

    # Subcommands
    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # Analyze command (single patient)
    analyze_parser = subparsers.add_parser(
        "analyze",
        help="分析单患者病历，输出张力报告",
    )
    analyze_parser.add_argument(
        "--patient-id",
        type=str,
        help="患者ID（若不指定则从输入文件推断）",
    )
    analyze_parser.add_argument(
        "--input",
        "-i",
        type=str,
        help="输入病历JSON文件路径（与 --emr-adapter 二选一）",
    )
    analyze_parser.add_argument(
        "--emr-adapter",
        type=str,
        choices=["mock", "csv"],
        help="EMR适配器类型：mock（本地JSON）、csv（CSV文件）",
    )
    analyze_parser.add_argument(
        "--emr-source",
        type=str,
        help="EMR数据源路径：JSON目录（mock）或CSV文件路径（csv）",
    )
    analyze_parser.add_argument(
        "--output",
        "-o",
        type=str,
        help="输出报告文件路径（JSON格式）",
    )
    analyze_parser.add_argument(
        "--model",
        "-m",
        type=str,
        default="gpt-4o-mini",
        help="LLM模型名称（默认: gpt-4o-mini）",
    )
    analyze_parser.add_argument(
        "--rules",
        type=str,
        help="自定义矛盾检测规则YAML文件路径",
    )
    analyze_parser.add_argument(
        "--format",
        "-f",
        choices=["json", "text"],
        default="text",
        help="输出格式：json（机器可读）或 text（人类可读，默认）",
    )
    analyze_parser.add_argument(
        "--export-format",
        "-e",
        type=str,
        choices=["json", "csv", "html"],
        dest="export_format",
        help="导出报告格式：json、csv 或 html（需配合 --output 使用）",
    )
    analyze_parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="显示详细日志",
    )
    analyze_parser.add_argument(
        "--save-extracted",
        type=str,
        metavar="FILE",
        help="保存提取的主张到指定文件（JSON格式）",
    )
    analyze_parser.add_argument(
        "--no-llm-detection",
        action="store_true",
        help="禁用LLM矛盾检测，仅使用规则检测",
    )
    analyze_parser.add_argument(
        "--max-workers",
        type=int,
        default=5,
        help="主张提取并发数（默认: 5）",
    )
    analyze_parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="每次LLM调用包含的病历数量（用于节省token，默认: 1）",
    )
    analyze_parser.add_argument(
        "--async-mode",
        action="store_true",
        help="使用异步模式进行主张提取（需要真实API密钥）",
    )

    # Batch command
    batch_parser = subparsers.add_parser(
        "batch",
        help="批量分析多个患者病历，生成汇总报告",
    )
    batch_parser.add_argument(
        "--input-dir",
        "-i",
        type=str,
        required=True,
        help="输入目录路径（含多个患者JSON文件）或CSV文件（含患者ID列表）",
    )
    batch_parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="batch_summary.json",
        help="输出汇总报告文件路径（默认: batch_summary.json）",
    )
    batch_parser.add_argument(
        "--model",
        "-m",
        type=str,
        default="gpt-4o-mini",
        help="LLM模型名称（默认: gpt-4o-mini）",
    )
    batch_parser.add_argument(
        "--rules",
        type=str,
        help="自定义矛盾检测规则YAML文件路径",
    )
    batch_parser.add_argument(
        "--format",
        "-f",
        choices=["json", "text"],
        default="json",
        help="输出格式：json（机器可读）或 text（人类可读）",
    )
    batch_parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="显示详细日志",
    )
    batch_parser.add_argument(
        "--no-llm-detection",
        action="store_true",
        help="禁用LLM矛盾检测，仅使用规则检测",
    )
    batch_parser.add_argument(
        "--max-workers",
        type=int,
        default=5,
        help="主张提取并发数（默认: 5）",
    )
    batch_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅扫描不调用LLM（测试数据流）",
    )
    batch_parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="每次LLM调用包含的病历数量（用于节省token，默认: 1）",
    )
    batch_parser.add_argument(
        "--async-mode",
        action="store_true",
        help="使用异步模式进行主张提取（需要真实API密钥）",
    )

    # Generate command
    generate_parser = subparsers.add_parser(
        "generate",
        help="生成模拟病历数据，用于测试和演示",
    )
    generate_parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default="data/generated",
        help="输出目录路径（默认: data/generated）",
    )
    generate_parser.add_argument(
        "--n-patients",
        "-n",
        type=int,
        default=5,
        help="生成患者数量（默认: 5）",
    )
    generate_parser.add_argument(
        "--contradiction-rate",
        "-r",
        type=float,
        default=0.3,
        help="矛盾病历比例（0.0-1.0，默认: 0.3）",
    )
    generate_parser.add_argument(
        "--preview",
        action="store_true",
        help="仅生成1个样本并打印内容（不保存）",
    )
    generate_parser.add_argument(
        "--days",
        type=int,
        default=5,
        help="每个患者病历时间跨度（天数，默认: 5）",
    )

    return parser


def load_llm_client(verbose: bool = False) -> any:
    """Load and configure the LLM client.

    Attempts to load OpenAI client from environment variable or .env file.
    Falls back to MockLLMClient if no API key is available.

    Args:
        verbose: Whether to enable verbose logging

    Returns:
        LLM client instance (real or mock)
    """
    import os

    try:
        from openai import OpenAI
        from dotenv import load_dotenv

        # Try to load from .env file
        env_path = Path(".env")
        if env_path.exists():
            load_dotenv(env_path)

        api_key = os.environ.get("OPENAI_API_KEY")
        base_url = os.environ.get("OPENAI_BASE_URL")

        if not api_key:
            if verbose:
                console.print(
                    "[yellow]警告：未设置 OPENAI_API_KEY，使用模拟LLM客户端[/yellow]"
                )
            return MockLLMClient()

        client_kwargs = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url

        return OpenAI(**client_kwargs)

    except ImportError:
        if verbose:
            console.print(
                "[yellow]警告：未安装 openai 或 python-dotenv，使用模拟LLM客户端[/yellow]"
            )
        return MockLLMClient()
    except Exception as e:
        if verbose:
            console.print(f"[yellow]警告：LLM客户端初始化失败: {e}，使用模拟LLM客户端[/yellow]")
        return MockLLMClient()


class MockLLMClient:
    """Mock LLM client for testing when no real API key is available."""

    def __init__(self):
        self.chat = MockChat()

    def __repr__(self):
        return "MockLLMClient()"


class MockChat:
    """Mock chat completions for the mock client."""

    def __init__(self):
        self.completions = MockCompletions()


class MockCompletions:
    """Mock completions create method."""

    def create(self, **kwargs):
        """Return a mock response that triggers rule-based contradictions."""
        from unittest.mock import MagicMock

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        # Return empty claims - rule-based detection will still work
        mock_response.choices[0].message.content = '{"claims": []}'
        return mock_response


def output_report_json(report: TensionReport, output_path: str | None = None) -> None:
    """Output report in JSON format.

    Args:
        report: The tension report to output
        output_path: Optional file path to write to; if None, prints to stdout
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
        console.print(f"[green]报告已保存至: {output_path}[/green]")
    else:
        console.print(json_str)


def output_report_text(report: TensionReport, verbose: bool = False) -> None:
    """Output report in human-readable text format with Rich formatting.

    Args:
        report: The tension report to output
        verbose: Whether to show verbose details
    """
    label, desc = get_tension_label(report.tension_score)

    # Color for tension level
    if report.tension_score < 3:
        score_color = "green"
    elif report.tension_score < 6:
        score_color = "yellow"
    elif report.tension_score < 10:
        score_color = "red"
    else:
        score_color = "bold red"

    # Header panel
    header = Panel(
        f"[bold cyan]患者ID:[/bold cyan] {report.patient_id}\n"
        f"[bold cyan]张力评分:[/bold cyan] [{score_color}]{report.tension_score:.2f}[/{score_color}] ({label})\n"
        f"[bold cyan]矛盾对数:[/bold cyan] {len(report.contradiction_pairs)}\n"
        f"[bold cyan]分析记录:[/bold cyan] {report.total_records} | [bold cyan]提取主张:[/bold cyan] {report.total_claims}",
        title="病历张力报告",
        border_style="cyan",
    )
    console.print(header)

    # Contradiction table
    if report.contradiction_pairs:
        table = Table(title="矛盾对详情", show_header=True, header_style="bold magenta")
        table.add_column("ID", style="dim", width=20)
        table.add_column("类型", width=12)
        table.add_column("严重程度", width=12)
        table.add_column("主张A", width=25)
        table.add_column("主张B", width=25)
        table.add_column("可解释", width=8)

        for pair in report.contradiction_pairs:
            severity_display = f"[red]{'★' * pair.severity}[/red]{'☆' * (5 - pair.severity)}"
            is_exp = "[green]是[/green]" if pair.is_explainable else "[red]否[/red]"

            claim_a_text = f"{pair.claim_a.subject}: {pair.claim_a.predicate} {pair.claim_a.details}"
            claim_b_text = f"{pair.claim_b.subject}: {pair.claim_b.predicate} {pair.claim_b.details}"

            # Truncate long text
            if len(claim_a_text) > 24:
                claim_a_text = claim_a_text[:21] + "..."
            if len(claim_b_text) > 24:
                claim_b_text = claim_b_text[:21] + "..."

            table.add_row(
                pair.pair_id[:18] + "..." if len(pair.pair_id) > 20 else pair.pair_id,
                pair.contradiction_type,
                severity_display,
                claim_a_text,
                claim_b_text,
                is_exp,
            )

        console.print(table)

        if verbose:
            console.print("\n[bold yellow]详细解释：[/bold yellow]")
            for i, pair in enumerate(report.contradiction_pairs, 1):
                console.print(f"\n[bold]矛盾对 {i}:[/bold] {pair.pair_id}")
                console.print(f"  类型: {pair.contradiction_type} | 严重程度: {pair.severity}/5")
                console.print(f"  主张A: {pair.claim_a.subject} - {pair.claim_a.predicate} {pair.claim_a.details}")
                console.print(f"  主张B: {pair.claim_b.subject} - {pair.claim_b.predicate} {pair.claim_b.details}")
                console.print(f"  解释: {pair.explanation}")
                if pair.is_explainable:
                    console.print("  [dim](可解释)[/dim]")
    else:
        console.print("\n[green]✓ 未发现矛盾对，病历一致性良好。[/green]")

    # Footer
    console.print(f"\n[dim]报告生成时间: {report.generated_at.strftime('%Y-%m-%d %H:%M:%S')}[/dim]")


def save_extracted_claims(
    records: list,
    claims: dict[str, list],
    output_path: str,
) -> None:
    """Save extracted claims to a JSON file.

    Args:
        records: List of medical records
        claims: Dict mapping record_id -> list of ExtractedClaim
        output_path: Path to save the claims JSON
    """
    output_data = {
        "saved_at": datetime.now().isoformat(),
        "total_records": len(records),
        "total_claims": sum(len(c) for c in claims.values()),
        "claims_by_record": {
            record_id: [claim.model_dump(mode="json") for claim in claim_list]
            for record_id, claim_list in claims.items()
        },
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    console.print(f"[green]主张已保存至: {output_path}[/green]")


def cmd_analyze(args: argparse.Namespace) -> int:
    """Execute the analyze command.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 = success, 1 = error)
    """
    # Load records via EMR adapter or direct file
    records = None
    patient_id = args.patient_id

    if args.emr_adapter:
        from .emr_adapter import create_emr_adapter, EMRAdapterError

        if not patient_id:
            console.print("[red]错误：使用 --emr-adapter 时必须指定 --patient-id[/red]")
            return 1

        try:
            if args.emr_adapter == "csv":
                if not args.emr_source:
                    console.print("[red]错误：csv 适配器需要 --emr-source 指定CSV文件路径[/red]")
                    return 1
                adapter = create_emr_adapter("csv", csv_path=args.emr_source)
            else:
                data_dir = args.emr_source if args.emr_source else "data"
                adapter = create_emr_adapter("mock", data_dir=data_dir)

            console.print(f"[cyan]使用 {args.emr_adapter} 适配器加载病历...[/cyan]")
            records = adapter.load_patient_records(patient_id)
            console.print(f"[cyan]已加载 {len(records)} 条病历记录[/cyan]")
        except EMRAdapterError as e:
            console.print(f"[red]错误：加载病历失败: {e}[/red]")
            return 1
    elif args.input:
        # Legacy direct file loading
        input_path = Path(args.input)
        if not input_path.exists():
            console.print(f"[red]错误：输入文件不存在: {args.input}[/red]")
            return 1

        try:
            records = load_from_json(input_path)
            console.print(f"[cyan]已加载 {len(records)} 条病历记录[/cyan]")
        except Exception as e:
            console.print(f"[red]错误：加载病历文件失败: {e}[/red]")
            return 1

        if not patient_id:
            patient_ids = set(r.patient_id for r in records)
            if len(patient_ids) == 1:
                patient_id = patient_ids.pop()
            elif len(patient_ids) > 1:
                console.print(
                    "[yellow]警告：多条患者记录，患者ID不唯一。指定 --patient-id 或确保记录一致。[/yellow]"
                )
                patient_id = patient_ids.pop()
            else:
                console.print("[red]错误：无法确定患者ID[/red]")
                return 1
    else:
        console.print("[red]错误：必须指定 --input 或 --emr-adapter[/red]")
        return 1

    if not records:
        console.print("[yellow]警告：病历记录为空[/yellow]")
        return 1

    console.print(f"[cyan]分析患者: {patient_id}[/cyan]")

    # Load LLM client
    llm_client = load_llm_client(verbose=args.verbose)
    if llm_client is None:
        console.print(
            "[yellow]注意：无LLM客户端，将使用仅规则检测模式[/yellow]"
        )

    # Configure pipeline
    config = AnalysisConfig(
        llm_client=llm_client,
        llm_model=args.model,
        llm_temperature=0.1,
        max_workers=args.max_workers,
        rules_file=args.rules,
        thresholds_file=None,
        time_window_hours=72,
        llm_confidence_threshold=0.7,
        enable_llm_detection=not args.no_llm_detection and llm_client is not None,
        progress_callback=None,
        timeout_seconds=0.0,
    )

    # Run pipeline
    try:
        console.print("[cyan]开始分析...[/cyan]")
        report = run_analysis_pipeline(patient_id, records, config)
    except Exception as e:
        console.print(f"[red]错误：分析失败: {e}[/red]")
        if args.verbose:
            import traceback
            console.print(traceback.format_exc())
        return 1

    # Save extracted claims if requested
    if args.save_extracted and llm_client:
        try:
            # Extract claims for saving (already done in pipeline, but we re-run to get the dict)
            from .extractor import extract_claims_batch
            claims_dict = extract_claims_batch(records, llm_client, max_workers=args.max_workers)
            save_extracted_claims(records, claims_dict, args.save_extracted)
        except Exception as e:
            console.print(f"[yellow]警告：保存主张失败: {e}[/yellow]")

    # Output report
    if args.format == "json":
        output_report_json(report, args.output)
    else:
        output_report_text(report, verbose=args.verbose)
        if args.output:
            output_report_json(report, args.output)

    # Export report in specified format (if --export-format is provided)
    if args.export_format and args.output:
        try:
            export_path = args.output
            # If output already has extension, adjust export filename
            output_p = Path(args.output)
            if output_p.suffix:
                # Replace extension with export format extension
                export_path = str(output_p.with_suffix(f".{args.export_format}"))

            export_report(report, format=args.export_format, output_path=export_path)
            console.print(f"[green]报告已导出为 {args.export_format.upper()} 格式: {export_path}[/green]")
        except Exception as e:
            console.print(f"[yellow]警告：导出报告失败: {e}[/yellow]")

    console.print("\n[bold green]✓ 分析完成[/bold green]")
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    """Execute the batch command.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 = success, 1 = error)
    """
    import csv
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from collections import Counter
    from typing import TypedDict

    class BatchSummary(TypedDict):
        total_patients: int
        successful: int
        failed: int
        tension_ranking: list[dict]
        high_tension_patients: list[dict]
        contradiction_types: dict[str, int]
        suspicious_authors: list[dict]
        generated_at: str

    logger = logging.getLogger(__name__)

    input_path = Path(args.input_dir)

    # Determine if input is a directory or CSV file
    patient_files: list[tuple[str, Path]] = []

    if input_path.suffix.lower() == ".csv":
        # CSV file: read patient IDs and construct file paths
        try:
            with open(input_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                base_dir = input_path.parent
                for row in reader:
                    patient_id = row.get("patient_id") or row.get("id") or row.get("PatientID")
                    if patient_id:
                        # Try to find matching JSON file in the same directory
                        json_path = base_dir / f"{patient_id}.json"
                        if json_path.exists():
                            patient_files.append((patient_id, json_path))
                        else:
                            # Try subdirectory
                            json_path = base_dir / patient_id / f"{patient_id}.json"
                            if json_path.exists():
                                patient_files.append((patient_id, json_path))
                            else:
                                console.print(f"[yellow]警告：找不到患者 {patient_id} 对应的JSON文件[/yellow]")
        except Exception as e:
            console.print(f"[red]错误：读取CSV文件失败: {e}[/red]")
            return 1
    elif input_path.is_dir():
        # Directory: find all JSON files
        json_files = list(input_path.glob("*.json"))
        for json_file in json_files:
            try:
                records = load_from_json(json_file)
                if records:
                    patient_ids = set(r.patient_id for r in records)
                    for pid in patient_ids:
                        patient_files.append((pid, json_file))
            except Exception as e:
                console.print(f"[yellow]警告：加载文件 {json_file} 失败: {e}[/yellow]")
    else:
        console.print(f"[red]错误：输入路径不存在或既不是目录也不是CSV文件: {args.input_dir}[/red]")
        return 1

    if not patient_files:
        console.print("[yellow]警告：没有找到任何患者数据[/yellow]")
        return 1

    # Deduplicate by patient_id (keep first file)
    seen_patients = set()
    unique_patient_files: list[tuple[str, Path]] = []
    for pid, path in patient_files:
        if pid not in seen_patients:
            seen_patients.add(pid)
            unique_patient_files.append((pid, path))

    total_patients = len(unique_patient_files)
    console.print(f"[cyan]找到 {total_patients} 个患者待分析[/cyan]")

    # Load LLM client (unless dry-run)
    llm_client = None
    if not args.dry_run:
        llm_client = load_llm_client(verbose=args.verbose)
        if llm_client is None:
            console.print("[yellow]注意：无LLM客户端，将使用仅规则检测模式[/yellow]")

    # Results collection
    results: list[dict] = []
    tension_ranking: list[dict] = []
    all_contradiction_types: Counter = Counter()
    all_authors: dict[str, dict] = {}

    # Progress tracking with Rich
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

    def analyze_single_patient(patient_id: str, file_path: Path) -> dict | None:
        """Analyze a single patient and return results."""
        try:
            records = load_from_json(file_path)
            if not records:
                return None

            config = AnalysisConfig(
                llm_client=llm_client,
                llm_model=args.model,
                llm_temperature=0.1,
                max_workers=args.max_workers,
                rules_file=args.rules,
                thresholds_file=None,
                time_window_hours=72,
                llm_confidence_threshold=0.7,
                enable_llm_detection=not args.no_llm_detection and llm_client is not None and not args.dry_run,
                progress_callback=None,
                timeout_seconds=0.0,
            )

            report = run_analysis_pipeline(patient_id, records, config)

            # Collect author stats
            for record in records:
                if record.author not in all_authors:
                    all_authors[record.author] = {"records": 0, "contradictions": 0}
                all_authors[record.author]["records"] += 1

            for pair in report.contradiction_pairs:
                all_contradiction_types[pair.contradiction_type] += 1
                author_a = None
                author_b = None
                for record in records:
                    if record.record_id == pair.claim_a.record_id:
                        author_a = record.author
                    if record.record_id == pair.claim_b.record_id:
                        author_b = record.author
                if author_a and author_a in all_authors:
                    all_authors[author_a]["contradictions"] += 1
                if author_b and author_b in all_authors:
                    all_authors[author_b]["contradictions"] += 1

            return {
                "patient_id": patient_id,
                "tension_score": report.tension_score,
                "total_records": report.total_records,
                "total_claims": report.total_claims,
                "contradiction_count": len(report.contradiction_pairs),
                "severities": [p.severity for p in report.contradiction_pairs],
                "report": report,
            }
        except Exception as e:
            logger.error(f"分析患者 {patient_id} 失败: {e}")
            return None

    # Execute batch analysis
    successful = 0
    failed = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("[cyan]批量分析进度", total=total_patients)

        if args.max_workers == 1:
            # Sequential processing
            for patient_id, file_path in unique_patient_files:
                progress.update(task, description=f"[cyan]分析患者: {patient_id}")
                result = analyze_single_patient(patient_id, file_path)
                if result:
                    results.append(result)
                    successful += 1
                else:
                    failed += 1
                progress.advance(task)
        else:
            # Parallel processing
            with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
                future_to_patient = {
                    executor.submit(analyze_single_patient, pid, path): pid
                    for pid, path in unique_patient_files
                }

                for future in as_completed(future_to_patient):
                    patient_id = future_to_patient[future]
                    try:
                        result = future.result()
                        if result:
                            results.append(result)
                            successful += 1
                        else:
                            failed += 1
                    except Exception as e:
                        logger.error(f"患者 {patient_id} 处理异常: {e}")
                        failed += 1
                    progress.advance(task)

    # Build summary
    tension_ranking = sorted(results, key=lambda x: x["tension_score"], reverse=True)

    high_tension_patients = [
        {
            "patient_id": r["patient_id"],
            "tension_score": r["tension_score"],
            "contradiction_count": r["contradiction_count"],
        }
        for r in tension_ranking[:10]  # Top 10 high tension
    ]

    # Suspicious authors ranking by contradiction density
    suspicious_authors = []
    for author, stats in all_authors.items():
        if stats["records"] > 0:
            density = stats["contradictions"] / stats["records"]
            suspicious_authors.append({
                "author": author,
                "records": stats["records"],
                "contradictions": stats["contradictions"],
                "density": round(density, 3),
            })
    suspicious_authors = sorted(suspicious_authors, key=lambda x: x["density"], reverse=True)

    summary: BatchSummary = {
        "total_patients": total_patients,
        "successful": successful,
        "failed": failed,
        "tension_ranking": tension_ranking,
        "high_tension_patients": high_tension_patients,
        "contradiction_types": dict(all_contradiction_types.most_common(10)),
        "suspicious_authors": suspicious_authors[:10],
        "generated_at": datetime.now().isoformat(),
    }

    # Output
    if args.format == "text":
        console.print("\n[bold cyan]========== 批量分析汇总报告 ==========[/bold cyan]")
        console.print(f"[bold]总患者数:[/bold] {total_patients}")
        console.print(f"[bold green]成功:[/bold green] {successful} | [bold red]失败:[/bold red] {failed}")

        console.print("\n[bold yellow]张力评分排名 (Top 10):[/bold yellow]")
        for i, r in enumerate(tension_ranking[:10], 1):
            console.print(f"  {i}. 患者 {r['patient_id']}: {r['tension_score']:.2f} 分 ({r['contradiction_count']} 矛盾)")

        if high_tension_patients:
            console.print("\n[bold red]高张力患者 (需重点审查):[/bold red]")
            for item in high_tension_patients:
                console.print(f"  - 患者 {item['patient_id']}: {item['tension_score']:.2f} 分")

        if all_contradiction_types:
            console.print("\n[bold magenta]高频矛盾类型:[/bold magenta]")
            for ctype, count in all_contradiction_types.most_common(5):
                console.print(f"  - {ctype}: {count} 次")

        if suspicious_authors:
            console.print("\n[bold]可疑科室/医生 (矛盾密度):[/bold]")
            for item in suspicious_authors[:5]:
                console.print(f"  - {item['author']}: 密度 {item['density']:.3f} ({item['contradictions']}/{item['records']} 记录)")

        # Convert summary to JSON-serializable format for file output
        serializable_summary = summary.copy()
        serializable_summary["tension_ranking"] = [
            {
                "patient_id": r["patient_id"],
                "tension_score": r["tension_score"],
                "total_records": r["total_records"],
                "total_claims": r["total_claims"],
                "contradiction_count": r["contradiction_count"],
                "severities": r["severities"],
            }
            for r in tension_ranking
        ]
        console.print(json.dumps(serializable_summary, ensure_ascii=False, indent=2))
    else:
        # Convert summary to JSON-serializable format
        serializable_summary = summary.copy()
        serializable_summary["tension_ranking"] = [
            {
                "patient_id": r["patient_id"],
                "tension_score": r["tension_score"],
                "total_records": r["total_records"],
                "total_claims": r["total_claims"],
                "contradiction_count": r["contradiction_count"],
                "severities": r["severities"],
            }
            for r in tension_ranking
        ]
        console.print(json.dumps(serializable_summary, ensure_ascii=False, indent=2))

    # Save to file
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Re-use serializable_summary if already created in text branch
    if args.format == "text":
        serializable_summary = summary.copy()
        serializable_summary["tension_ranking"] = [
            {
                "patient_id": r["patient_id"],
                "tension_score": r["tension_score"],
                "total_records": r["total_records"],
                "total_claims": r["total_claims"],
                "contradiction_count": r["contradiction_count"],
                "severities": r["severities"],
            }
            for r in tension_ranking
        ]

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(serializable_summary, f, ensure_ascii=False, indent=2)

    console.print(f"\n[green]汇总报告已保存至: {output_path}[/green]")
    console.print(f"[bold green]✓ 批量分析完成[/bold green] (成功: {successful}/{total_patients})")

    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    """Execute the generate command.

    Args:
        args: Parsed command-line arguments

    Returns:
        Exit code (0 = success, 1 = error)
    """
    import random
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

    from .simulator import (
        generate_patient_records,
        generate_contradiction_case,
        save_to_json,
    )

    # Validate contradiction rate
    if not 0.0 <= args.contradiction_rate <= 1.0:
        console.print("[red]错误：矛盾比例必须在 0.0 到 1.0 之间[/red]")
        return 1

    # Preview mode: generate 1 sample and print
    if args.preview:
        console.print("[cyan]预览模式：生成1个样本病历[/cyan]")
        console.print()

        # Alternate between normal and contradiction based on rate
        if random.random() < args.contradiction_rate:
            records = generate_contradiction_case()
            console.print("[yellow]生成矛盾类型病历[/yellow]")
        else:
            records = generate_patient_records("PREVIEW-P001", n_days=args.days)
            console.print("[green]生成正常类型病历[/green]")

        console.print()
        for i, record in enumerate(records, 1):
            console.print(f"[bold cyan]--- 记录 {i} ---[/bold cyan]")
            console.print(f"类型: {record.record_type.value}")
            console.print(f"时间: {record.record_datetime.strftime('%Y-%m-%d %H:%M:%S')}")
            console.print(f"作者: {record.author}")
            console.print(f"内容: {record.content[:200]}..." if len(record.content) > 200 else f"内容: {record.content}")
            console.print()

        console.print(f"[dim]共 {len(records)} 条病历记录[/dim]")
        console.print("\n[bold green]✓ 预览完成（未保存）[/bold green]")
        return 0

    # Normal mode: generate multiple patients
    output_dir = Path(args.output_dir)

    # Create output directory
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        console.print(f"[red]错误：无法创建输出目录: {e}[/red]")
        return 1

    # Calculate how many should have contradictions
    n_contradiction = int(args.n_patients * args.contradiction_rate)
    n_normal = args.n_patients - n_contradiction

    console.print(f"[cyan]开始生成 {args.n_patients} 个患者的病历数据...[/cyan]")
    console.print(f"[cyan]  - 正常病历: {n_normal} 个[/cyan]")
    console.print(f"[cyan]  - 矛盾病历: {n_contradiction} 个[/cyan]")
    console.print()

    # Generate patient IDs
    patient_ids = [f"P{str(i+1).zfill(3)}" for i in range(args.n_patients)]
    # Randomly assign which patients have contradictions
    random.shuffle(patient_ids)
    contradiction_patients = set(patient_ids[:n_contradiction])

    # Generate and save
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("[cyan]生成进度", total=args.n_patients)

        for i, patient_id in enumerate(patient_ids, 1):
            # Determine if this patient should have contradictions
            if patient_id in contradiction_patients:
                records = generate_contradiction_case()
                # Update patient_id to match our generated IDs
                records = [
                    r.model_copy(update={"patient_id": patient_id})
                    for r in records
                ]
                progress.update(task, description=f"[cyan]生成患者 {patient_id} (矛盾型)")
            else:
                records = generate_patient_records(patient_id, n_days=args.days)
                progress.update(task, description=f"[cyan]生成患者 {patient_id} (正常型)")

            # Save to file
            output_file = output_dir / f"patient_{patient_id.lower()}.json"
            try:
                save_to_json(records, output_file)
            except Exception as e:
                console.print(f"[yellow]警告：保存患者 {patient_id} 失败: {e}[/yellow]")

            progress.advance(task)

    console.print()
    console.print("[bold green]✓ 生成完成！[/bold green]")
    console.print(f"[cyan]输出目录: {output_dir.absolute()}[/cyan]")
    console.print(f"[cyan]生成文件: {args.n_patients} 个 JSON 文件[/cyan]")
    console.print()
    console.print("[dim]使用示例：[/dim]")
    console.print(f"  [dim]单患者分析: python -m src.cli analyze -i {output_dir / 'patient_p001.json'}[/dim]")
    console.print(f"  [dim]批量分析: python -m src.cli batch --input-dir {output_dir}[/dim]")

    return 0


def main(argv: list[str] | None = None) -> int:
    """Main entry point for the CLI.

    Args:
        argv: Command-line arguments (defaults to sys.argv)

    Returns:
        Exit code
    """
    parser = create_parser()
    args = parser.parse_args(argv)

    # Setup logging early with the specified log level
    setup_logging(log_level=args.log_level)

    if args.command is None:
        parser.print_help()
        return 0

    try:
        if args.command == "analyze":
            return cmd_analyze(args)
        elif args.command == "batch":
            return cmd_batch(args)
        elif args.command == "generate":
            return cmd_generate(args)
        else:
            parser.print_help()
            return 0
    except KeyboardInterrupt:
        console.print("\n[yellow]操作已取消（Ctrl+C）[/yellow]")
        return 130
    except TimeoutError:
        console.print("[red]操作超时[/red]")
        return 124
    except Exception as e:
        logger = logging.getLogger(__name__)
        logger.error(f"未处理的异常: {e}")
        if args.log_level == "DEBUG":
            import traceback
            console.print(traceback.format_exc())
        return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        console.print("\n[yellow]操作已取消（Ctrl+C）[/yellow]")
        sys.exit(130)
    except TimeoutError:
        console.print("[red]操作超时[/red]")
        sys.exit(124)
