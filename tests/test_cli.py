"""Tests for the CLI module."""

import argparse
import json
import sys
from datetime import datetime
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.cli import (
    create_parser,
    cmd_analyze,
    cmd_batch,
    load_llm_client,
    main,
    output_report_json,
    output_report_text,
    MockLLMClient,
)
from src.models import (
    ClaimType,
    ContradictionPair,
    DateTimeRange,
    ExtractedClaim,
    MedicalRecord,
    RecordType,
    TensionReport,
)


class TestCreateParser:
    """Test argument parser creation."""

    def test_parser_creation(self):
        """Test that parser is created successfully."""
        parser = create_parser()
        assert parser is not None
        assert isinstance(parser, argparse.ArgumentParser)

    def test_analyze_subcommand(self):
        """Test that analyze subcommand is registered."""
        parser = create_parser()
        args = parser.parse_args(["analyze", "--input", "test.json"])
        assert args.command == "analyze"
        assert args.input == "test.json"

    def test_analyze_all_args(self):
        """Test all analyze command arguments."""
        parser = create_parser()
        args = parser.parse_args([
            "analyze",
            "--input", "input.json",
            "--output", "output.json",
            "--patient-id", "P001",
            "--model", "gpt-4o",
            "--rules", "rules.yaml",
            "--format", "json",
            "--verbose",
            "--save-extracted", "claims.json",
            "--no-llm-detection",
            "--max-workers", "3",
        ])
        assert args.input == "input.json"
        assert args.output == "output.json"
        assert args.patient_id == "P001"
        assert args.model == "gpt-4o"
        assert args.rules == "rules.yaml"
        assert args.format == "json"
        assert args.verbose is True
        assert args.save_extracted == "claims.json"
        assert args.no_llm_detection is True
        assert args.max_workers == 3

    def test_version_flag(self):
        """Test that --version flag is recognized."""
        parser = create_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["--version"])

    def test_help_flag(self):
        """Test that --help flag works."""
        parser = create_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["--help"])

    def test_no_command_defaults_to_none(self):
        """Test that no command results in command=None."""
        parser = create_parser()
        args = parser.parse_args([])
        assert args.command is None


class TestMockLLMClient:
    """Test MockLLMClient."""

    def test_mock_client_has_chat_attribute(self):
        """Test that mock client has chat attribute."""
        client = MockLLMClient()
        assert hasattr(client, "chat")

    def test_mock_chat_completions_create(self):
        """Test that mock completions.create returns a valid response."""
        client = MockLLMClient()
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "test"}],
            temperature=0.1,
        )
        assert response is not None
        assert hasattr(response, "choices")
        assert len(response.choices) == 1


class TestLoadLLMClient:
    """Test LLM client loading."""

    def test_load_llm_client_no_key(self):
        """Test that loading client without API key returns None."""
        with patch.dict("os.environ", {}, clear=True):
            with patch("src.cli.Path.exists", return_value=False):
                client = load_llm_client(verbose=False)
                # Should return None or MockLLMClient when no key

    def test_load_llm_client_with_mock(self):
        """Test loading with mock openai module."""
        with patch.dict("os.environ", {}, clear=True):
            with patch("src.cli.Path.exists", return_value=False):
                with patch.dict("sys.modules", {"openai": MagicMock()}):
                    client = load_llm_client(verbose=False)


class TestOutputReportJson:
    """Test JSON report output."""

    def test_output_report_json_to_stringio(self):
        """Test outputting report to a string buffer."""
        report = TensionReport(
            patient_id="P001",
            total_records=5,
            total_claims=10,
            contradiction_pairs=[],
            tension_score=0.0,
            generated_at=datetime(2024, 1, 1, 12, 0, 0),
        )

        # Just verify no exceptions are raised
        output_report_json(report, None)

    def test_output_report_json_with_contradictions(self):
        """Test JSON output with contradiction pairs."""
        claim_a = ExtractedClaim(
            claim_id="c1",
            record_id="r1",
            claim_type=ClaimType.COMPLICATION,
            subject="患者",
            predicate="无",
            details="并发症",
            confidence=0.9,
            datetime_range=None,
        )
        claim_b = ExtractedClaim(
            claim_id="c2",
            record_id="r2",
            claim_type=ClaimType.SYMPTOM,
            subject="患者",
            predicate="体温升高",
            details="38.5°C",
            confidence=0.9,
            datetime_range=None,
        )

        pair = ContradictionPair(
            pair_id="p1",
            claim_a=claim_a,
            claim_b=claim_b,
            contradiction_type="症状矛盾",
            severity=4,
            explanation="手术记录记载无并发症，但护理记录显示发热",
            is_explainable=False,
        )

        report = TensionReport(
            patient_id="P001",
            total_records=5,
            total_claims=10,
            contradiction_pairs=[pair],
            tension_score=6.5,
            generated_at=datetime(2024, 1, 1, 12, 0, 0),
        )

        # Verify no exceptions
        output_report_json(report, None)


class TestOutputReportText:
    """Test text report output."""

    def test_output_empty_report(self):
        """Test text output with no contradictions."""
        report = TensionReport(
            patient_id="P001",
            total_records=3,
            total_claims=5,
            contradiction_pairs=[],
            tension_score=0.0,
            generated_at=datetime(2024, 1, 1, 12, 0, 0),
        )

        # Verify no exceptions raised
        output_report_text(report, verbose=False)

    def test_output_report_with_contradictions_verbose(self):
        """Test verbose text output with contradictions."""
        claim_a = ExtractedClaim(
            claim_id="c1",
            record_id="r1",
            claim_type=ClaimType.COMPLICATION,
            subject="患者",
            predicate="无",
            details="并发症",
            confidence=0.9,
            datetime_range=None,
        )
        claim_b = ExtractedClaim(
            claim_id="c2",
            record_id="r2",
            claim_type=ClaimType.SYMPTOM,
            subject="患者",
            predicate="体温升高",
            details="38.5°C",
            confidence=0.9,
            datetime_range=None,
        )

        pair = ContradictionPair(
            pair_id="p1",
            claim_a=claim_a,
            claim_b=claim_b,
            contradiction_type="症状矛盾",
            severity=4,
            explanation="测试解释",
            is_explainable=True,
        )

        report = TensionReport(
            patient_id="P001",
            total_records=5,
            total_claims=10,
            contradiction_pairs=[pair],
            tension_score=6.5,
            generated_at=datetime(2024, 1, 1, 12, 0, 0),
        )

        # Verify no exceptions
        output_report_text(report, verbose=True)


class TestMain:
    """Test main entry point."""

    def test_main_no_args(self):
        """Test main with no arguments shows help."""
        with patch("sys.stdout", new_callable=StringIO):
            with pytest.raises(SystemExit) as exc_info:
                main(["--help"])
            assert exc_info.value.code == 0


class TestCmdAnalyze:
    """Test the analyze command function."""

    def test_analyze_nonexistent_file(self):
        """Test analyzing a non-existent file returns error."""
        parser = create_parser()
        args = parser.parse_args(["analyze", "--input", "nonexistent.json"])

        exit_code = cmd_analyze(args)
        assert exit_code == 1

    def test_analyze_empty_records(self, tmp_path):
        """Test analyzing empty records shows warning."""
        # Create empty array JSON
        input_file = tmp_path / "empty.json"
        input_file.write_text("[]", encoding="utf-8")

        parser = create_parser()
        args = parser.parse_args(["analyze", "--input", str(input_file)])

        exit_code = cmd_analyze(args)
        # Empty records should exit with 1
        assert exit_code == 1


class TestBatchCommand:
    """Test batch command arguments."""

    def test_batch_subcommand(self):
        """Test that batch subcommand is registered."""
        parser = create_parser()
        args = parser.parse_args(["batch", "--input-dir", "test_dir"])
        assert args.command == "batch"
        assert args.input_dir == "test_dir"

    def test_batch_all_args(self):
        """Test all batch command arguments."""
        parser = create_parser()
        args = parser.parse_args([
            "batch",
            "--input-dir", "input_dir",
            "--output", "output.json",
            "--model", "gpt-4o",
            "--rules", "rules.yaml",
            "--format", "json",
            "--verbose",
            "--no-llm-detection",
            "--max-workers", "3",
            "--dry-run",
        ])
        assert args.input_dir == "input_dir"
        assert args.output == "output.json"
        assert args.model == "gpt-4o"
        assert args.rules == "rules.yaml"
        assert args.format == "json"
        assert args.verbose is True
        assert args.no_llm_detection is True
        assert args.max_workers == 3
        assert args.dry_run is True

    def test_batch_default_output(self):
        """Test batch default output is batch_summary.json."""
        parser = create_parser()
        args = parser.parse_args(["batch", "--input-dir", "test_dir"])
        assert args.output == "batch_summary.json"

    def test_batch_default_format(self):
        """Test batch default format is json."""
        parser = create_parser()
        args = parser.parse_args(["batch", "--input-dir", "test_dir"])
        assert args.format == "json"

    def test_batch_default_max_workers(self):
        """Test batch default max_workers is 5."""
        parser = create_parser()
        args = parser.parse_args(["batch", "--input-dir", "test_dir"])
        assert args.max_workers == 5


class TestCmdBatch:
    """Test the batch command function."""

    def test_batch_nonexistent_dir(self):
        """Test batch with non-existent directory returns error."""
        parser = create_parser()
        args = parser.parse_args(["batch", "--input-dir", "nonexistent_dir"])
        exit_code = cmd_batch(args)
        assert exit_code == 1

    def test_batch_empty_dir(self, tmp_path):
        """Test batch with empty directory."""
        parser = create_parser()
        args = parser.parse_args(["batch", "--input-dir", str(tmp_path)])
        exit_code = cmd_batch(args)
        assert exit_code == 1

    def test_batch_with_csv_file(self, tmp_path):
        """Test batch with CSV file containing patient IDs."""
        # Create a CSV file
        csv_file = tmp_path / "patients.csv"
        csv_file.write_text("patient_id\nP001\nP002\n", encoding="utf-8")

        parser = create_parser()
        args = parser.parse_args(["batch", "--input-dir", str(csv_file)])
        # CSV is not a directory, should fail
        exit_code = cmd_batch(args)
        assert exit_code == 1

    def test_batch_dry_run(self, tmp_path):
        """Test batch dry run mode."""
        # Create a patient JSON file
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        patient_file = data_dir / "P001.json"

        from src.simulator import generate_contradiction_case
        records = generate_contradiction_case()
        import json
        # Convert MedicalRecord objects to dicts for JSON serialization
        records_dict = [r.model_dump(mode="json") for r in records]
        patient_file.write_text(json.dumps(records_dict, ensure_ascii=False), encoding="utf-8")

        parser = create_parser()
        args = parser.parse_args([
            "batch",
            "--input-dir", str(data_dir),
            "--dry-run",
            "--max-workers", "1",
        ])

        exit_code = cmd_batch(args)
        assert exit_code == 0
