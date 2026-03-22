"""Tests for EMR adapter module."""

import csv

import pytest

from src.emr_adapter import (
    CSVEMRAdapter,
    EMRAdapterError,
    MockEMRAdapter,
    create_emr_adapter,
)
from src.models import RecordType


class TestMockEMRAdapter:
    """Tests for MockEMRAdapter."""

    def test_load_patient_records_from_json(self, tmp_path):
        """Test loading records from JSON file via MockEMRAdapter."""
        # Create a test data directory and file
        data_dir = tmp_path / "data"
        data_dir.mkdir()

        patient_file = data_dir / "patient_p001.json"
        patient_file.write_text(
            '[{"record_id": "R001", "patient_id": "P001", '
            '"record_type": "OPERATIVE_NOTE", "author": "张三", '
            '"record_datetime": "2024-01-15T10:30:00", '
            '"content": "手术记录内容"}]',
            encoding="utf-8",
        )

        adapter = MockEMRAdapter(data_dir=str(data_dir))
        records = adapter.load_patient_records("P001")

        assert len(records) == 1
        assert records[0].record_id == "R001"
        assert records[0].patient_id == "P001"
        assert records[0].record_type == RecordType.OPERATIVE_NOTE
        assert records[0].author == "张三"

    def test_load_patient_records_not_found(self, tmp_path):
        """Test error when patient file not found."""
        data_dir = tmp_path / "data"
        data_dir.mkdir()

        adapter = MockEMRAdapter(data_dir=str(data_dir))

        with pytest.raises(EMRAdapterError, match="No data file found"):
            adapter.load_patient_records("P999")

    def test_cache_works(self, tmp_path):
        """Test that MockEMRAdapter caches records."""
        data_dir = tmp_path / "data"
        data_dir.mkdir()

        patient_file = data_dir / "patient_p001.json"
        patient_file.write_text(
            '[{"record_id": "R001", "patient_id": "P001", '
            '"record_type": "OPERATIVE_NOTE", "author": "张三", '
            '"record_datetime": "2024-01-15T10:30:00", '
            '"content": "手术记录内容"}]',
            encoding="utf-8",
        )

        adapter = MockEMRAdapter(data_dir=str(data_dir))

        # First call - should read from file
        records1 = adapter.load_patient_records("P001")

        # Modify the file
        patient_file.write_text(
            '[{"record_id": "R001", "patient_id": "P001", '
            '"record_type": "NURSING_RECORD", "author": "修改后", '
            '"record_datetime": "2024-01-15T10:30:00", '
            '"content": "修改后的内容"}]',
            encoding="utf-8",
        )

        # Second call - should return cached result
        records2 = adapter.load_patient_records("P001")

        assert records1[0].content == records2[0].content


class TestCSVEMRAdapter:
    """Tests for CSVEMRAdapter."""

    def test_load_patient_records_from_csv(self, tmp_path):
        """Test loading records from CSV file."""
        csv_file = tmp_path / "records.csv"

        with open(csv_file, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["record_id", "patient_id", "record_type", "author", "record_datetime", "content"]
            )
            writer.writerow(
                ["R001", "P001", "OPERATIVE_NOTE", "张三", "2024-01-15 10:30:00", "手术记录内容"]
            )
            writer.writerow(
                ["R002", "P001", "NURSING_RECORD", "李四", "2024-01-16 08:00:00", "护理记录内容"]
            )
            writer.writerow(
                ["R003", "P002", "PROGRESS_NOTE", "王五", "2024-01-17 09:00:00", "P002的病程记录"]
            )

        adapter = CSVEMRAdapter(csv_path=str(csv_file))
        records = adapter.load_patient_records("P001")

        assert len(records) == 2
        assert all(r.patient_id == "P001" for r in records)

        # Check record types
        record_types = {r.record_type for r in records}
        assert RecordType.OPERATIVE_NOTE in record_types
        assert RecordType.NURSING_RECORD in record_types

    def test_load_patient_not_found(self, tmp_path):
        """Test empty result when patient not in CSV."""
        csv_file = tmp_path / "records.csv"

        with open(csv_file, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["record_id", "patient_id", "record_type", "author", "record_datetime", "content"]
            )
            writer.writerow(
                ["R001", "P001", "OPERATIVE_NOTE", "张三", "2024-01-15 10:30:00", "内容"]
            )

        adapter = CSVEMRAdapter(csv_path=str(csv_file))
        records = adapter.load_patient_records("P999")

        assert len(records) == 0

    def test_csv_file_not_found(self, tmp_path):
        """Test error when CSV file does not exist."""
        adapter = CSVEMRAdapter(csv_path=str(tmp_path / "nonexistent.csv"))

        with pytest.raises(EMRAdapterError, match="CSV file not found"):
            adapter.load_patient_records("P001")

    def test_invalid_record_type_defaults_to_other(self, tmp_path):
        """Test that invalid record_type defaults to OTHER."""
        csv_file = tmp_path / "records.csv"

        with open(csv_file, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["record_id", "patient_id", "record_type", "author", "record_datetime", "content"]
            )
            writer.writerow(
                ["R001", "P001", "INVALID_TYPE", "张三", "2024-01-15 10:30:00", "内容"]
            )

        adapter = CSVEMRAdapter(csv_path=str(csv_file))
        records = adapter.load_patient_records("P001")

        assert len(records) == 1
        assert records[0].record_type == RecordType.OTHER


class TestCreateAdapterFactory:
    """Tests for the adapter factory function."""

    def test_create_mock_adapter(self, tmp_path):
        """Test creating mock adapter via factory."""
        data_dir = tmp_path / "data"
        data_dir.mkdir()

        adapter = create_emr_adapter("mock", data_dir=str(data_dir))

        assert isinstance(adapter, MockEMRAdapter)

    def test_create_csv_adapter(self, tmp_path):
        """Test creating CSV adapter via factory."""
        csv_file = tmp_path / "records.csv"
        csv_file.write_text("")

        adapter = create_emr_adapter("csv", csv_path=str(csv_file))

        assert isinstance(adapter, CSVEMRAdapter)

    def test_create_adapter_unknown_type(self):
        """Test error when creating unknown adapter type."""
        with pytest.raises(EMRAdapterError, match="Unknown adapter type"):
            create_emr_adapter("unknown")

    def test_create_csv_adapter_without_path(self):
        """Test error when CSV adapter missing csv_path."""
        with pytest.raises(EMRAdapterError, match="CSV adapter requires"):
            create_emr_adapter("csv")
