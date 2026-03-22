"""Unit tests for the simulator module."""

import json
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from src.models import MedicalRecord, RecordType
from src.simulator import (
    generate_claim_id,
    generate_patient_records,
    generate_record_id,
    load_from_json,
    save_to_json,
    generate_contradiction_case,
)


class TestIdGeneration:
    """Test ID generation functions."""

    def test_generate_record_id_format(self):
        """Test that record IDs follow the expected format."""
        record_id = generate_record_id()
        assert record_id.startswith("REC-")
        assert len(record_id) == 12  # REC- + 8 hex chars

    def test_generate_record_id_uniqueness(self):
        """Test that generated record IDs are unique."""
        ids = [generate_record_id() for _ in range(100)]
        assert len(set(ids)) == 100

    def test_generate_claim_id_format(self):
        """Test that claim IDs follow the expected format."""
        claim_id = generate_claim_id()
        assert claim_id.startswith("CLM-")
        assert len(claim_id) == 12  # CLM- + 8 hex chars


class TestGeneratePatientRecords:
    """Test generate_patient_records function."""

    def test_returns_list_of_records(self):
        """Test that function returns a list of MedicalRecord objects."""
        records = generate_patient_records("TEST-P001", n_days=3)
        assert isinstance(records, list)
        assert len(records) > 0
        assert all(isinstance(r, MedicalRecord) for r in records)

    def test_patient_id_is_set(self):
        """Test that all records have the correct patient_id."""
        records = generate_patient_records("TEST-P002", n_days=3)
        assert all(r.patient_id == "TEST-P002" for r in records)

    def test_records_within_time_range(self):
        """Test that records are within the specified number of days."""
        n_days = 5
        records = generate_patient_records("TEST-P003", n_days=n_days)
        now = datetime.now()
        earliest = now - timedelta(days=n_days + 1)
        for r in records:
            assert r.record_datetime >= earliest
            assert r.record_datetime <= now

    def test_records_sorted_by_datetime(self):
        """Test that records are sorted by datetime."""
        records = generate_patient_records("TEST-P004", n_days=3)
        for i in range(len(records) - 1):
            assert records[i].record_datetime <= records[i + 1].record_datetime

    def test_multiple_record_types(self):
        """Test that generated records include multiple record types."""
        records = generate_patient_records("TEST-P005", n_days=5)
        record_types = set(r.record_type for r in records)
        assert len(record_types) > 1


class TestGenerateContradictionCase:
    """Test generate_contradiction_case function."""

    def test_returns_list_of_records(self):
        """Test that function returns a list of MedicalRecord objects."""
        records = generate_contradiction_case()
        assert isinstance(records, list)
        assert len(records) > 0

    def test_has_surgery_record(self):
        """Test that contradiction case includes a surgery record."""
        records = generate_contradiction_case()
        record_types = [r.record_type for r in records]
        assert RecordType.OPERATIVE_NOTE in record_types

    def test_has_nursing_records(self):
        """Test that contradiction case includes nursing records."""
        records = generate_contradiction_case()
        record_types = [r.record_type for r in records]
        assert RecordType.NURSING_RECORD in record_types

    def test_has_pre_and_post_records(self):
        """Test that case has both pre-surgery and post-surgery records."""
        records = generate_contradiction_case()
        record_types = [r.record_type for r in records]
        assert RecordType.PROGRESS_NOTE in record_types
        assert RecordType.DISCHARGE_SUMMARY in record_types

    def test_contradiction_patient_id(self):
        """Test that contradiction case uses specific patient ID."""
        records = generate_contradiction_case()
        assert all(r.patient_id == "CONTRA-P001" for r in records)


class TestSaveLoadJson:
    """Test save_to_json and load_from_json functions."""

    def test_save_and_load(self):
        """Test that records can be saved and loaded correctly."""
        original_records = generate_patient_records("TEST-P006", n_days=2)

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            filepath = f.name

        try:
            save_to_json(original_records, filepath)
            loaded_records = load_from_json(filepath)

            assert len(loaded_records) == len(original_records)
            for loaded, original in zip(loaded_records, original_records):
                assert loaded.record_id == original.record_id
                assert loaded.patient_id == original.patient_id
                assert loaded.record_type == original.record_type
                assert loaded.author == original.author
                assert loaded.content == original.content
        finally:
            Path(filepath).unlink(missing_ok=True)

    def test_load_preserves_datetime(self):
        """Test that datetime is preserved after save/load."""
        records = generate_patient_records("TEST-P007", n_days=1)

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            filepath = f.name

        try:
            save_to_json(records, filepath)
            loaded_records = load_from_json(filepath)

            for loaded, original in zip(loaded_records, records):
                assert loaded.record_datetime == original.record_datetime
        finally:
            Path(filepath).unlink(missing_ok=True)

    def test_contradiction_case_save_load(self):
        """Test saving and loading contradiction case."""
        original_records = generate_contradiction_case()

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            filepath = f.name

        try:
            save_to_json(original_records, filepath)
            loaded_records = load_from_json(filepath)

            assert len(loaded_records) == len(original_records)
            assert loaded_records[0].patient_id == "CONTRA-P001"
        finally:
            Path(filepath).unlink(missing_ok=True)


class TestRecordContent:
    """Test that generated records have realistic content."""

    def test_record_has_content(self):
        """Test that all records have non-empty content."""
        records = generate_patient_records("TEST-P008", n_days=3)
        for r in records:
            assert r.content
            assert len(r.content) > 10

    def test_record_has_author(self):
        """Test that all records have an author."""
        records = generate_patient_records("TEST-P009", n_days=3)
        for r in records:
            assert r.author
            assert len(r.author) > 0

    def test_operative_note_content_keywords(self):
        """Test that operative notes contain surgical keywords."""
        records = generate_patient_records("TEST-P010", n_days=5)
        operative_records = [
            r for r in records if r.record_type == RecordType.OPERATIVE_NOTE
        ]
        if operative_records:
            for r in operative_records:
                # Should contain some surgical terminology
                content = r.content
                has_surgical_word = any(
                    word in content
                    for word in ["手术", "麻醉", "切口", "缝合", "止血"]
                )
                assert has_surgical_word, f"Content lacks surgical keywords: {content[:50]}"

    def test_nursing_record_content_keywords(self):
        """Test that nursing records contain nursing-related keywords."""
        records = generate_patient_records("TEST-P011", n_days=5)
        nursing_records = [
            r for r in records if r.record_type == RecordType.NURSING_RECORD
        ]
        if nursing_records:
            for r in nursing_records:
                content = r.content
                has_nursing_word = any(
                    word in content for word in ["患者", "术后", "切口", "血压", "体温"]
                )
                assert has_nursing_word, f"Content lacks nursing keywords: {content[:50]}"
