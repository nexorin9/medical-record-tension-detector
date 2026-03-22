"""EMR (Electronic Medical Record) adapter system.

This module provides a pluggable adapter architecture for loading medical records
from various data sources (JSON files, CSV files, real EMR systems, etc.).

All data processing is performed locally - no data is uploaded to external services.
"""

from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path

from .models import MedicalRecord, RecordType


class EMRAdapter(ABC):
    """Abstract base class for EMR data adapters.

    Implement this class to create adapters for different EMR systems or data sources.

    Example:
        ```python
        class MyEMRAdapter(EMRAdapter):
            def load_patient_records(self, patient_id: str) -> list[MedicalRecord]:
                # Fetch records from your EMR system
                ...
        ```
    """

    @abstractmethod
    def load_patient_records(self, patient_id: str) -> list[MedicalRecord]:
        """Load all medical records for a specific patient.

        Args:
            patient_id: The unique identifier of the patient

        Returns:
            List of MedicalRecord objects for the patient

        Raises:
            EMRAdapterError: If loading fails
        """
        ...

    def close(self) -> None:
        """Close any resources held by the adapter.

        Override this method if your adapter opens files, connections, etc.
        """
        pass


class MockEMRAdapter(EMRAdapter):
    """EMR adapter that loads records from local JSON files.

    This adapter reads patient records from JSON files in a directory.
    Each file can contain records for one or more patients.

    Directory structure:
        data/
            patient_P001.json  # Records for patient P001
            patient_P002.json  # Records for patient P002
    """

    def __init__(self, data_dir: str = "data"):
        """Initialize the Mock EMR adapter.

        Args:
            data_dir: Directory containing patient JSON files
        """
        self.data_dir = Path(data_dir)
        self._records_cache: dict[str, list[MedicalRecord]] = {}

    def load_patient_records(self, patient_id: str) -> list[MedicalRecord]:
        """Load patient records from JSON file.

        Args:
            patient_id: Patient identifier

        Returns:
            List of MedicalRecord objects

        Raises:
            EMRAdapterError: If file not found or parsing fails
        """
        # Check cache
        if patient_id in self._records_cache:
            return self._records_cache[patient_id]

        from .simulator import load_from_json

        # Try to find patient file
        possible_files = [
            self.data_dir / f"patient_{patient_id.lower()}.json",
            self.data_dir / f"{patient_id}.json",
            self.data_dir / patient_id / f"{patient_id}.json",
        ]

        records = None
        for file_path in possible_files:
            if file_path.exists():
                try:
                    records = load_from_json(file_path)
                    records = [r for r in records if r.patient_id == patient_id]
                    break
                except Exception as e:
                    raise EMRAdapterError(f"Failed to load records from {file_path}: {e}")

        if records is None:
            raise EMRAdapterError(f"No data file found for patient {patient_id}")

        # Cache the results
        self._records_cache[patient_id] = records
        return records


class CSVEMRAdapter(EMRAdapter):
    """EMR adapter that loads records from CSV files.

    This adapter reads medical record text from CSV files. Each row represents
    a single medical record entry.

    CSV format:
        record_id,patient_id,record_type,author,record_datetime,content
        R001,P001,OPERATIVE_NOTE,张三,2024-01-15 10:30:00,"手术记录内容..."

    record_type values: OPERATIVE_NOTE, NURSING_RECORD, PROGRESS_NOTE,
                        DISCHARGE_SUMMARY, ORDER, LAB_RESULT, OTHER
    """

    def __init__(self, csv_path: str):
        """Initialize the CSV EMR adapter.

        Args:
            csv_path: Path to the CSV file containing medical records
        """
        self.csv_path = Path(csv_path)
        self._records_cache: dict[str, list[MedicalRecord]] = {}

    def load_patient_records(self, patient_id: str) -> list[MedicalRecord]:
        """Load patient records from CSV file.

        Args:
            patient_id: Patient identifier

        Returns:
            List of MedicalRecord objects

        Raises:
            EMRAdapterError: If CSV file not found or parsing fails
        """
        import csv

        if patient_id in self._records_cache:
            return self._records_cache[patient_id]

        if not self.csv_path.exists():
            raise EMRAdapterError(f"CSV file not found: {self.csv_path}")

        records = []
        try:
            with open(self.csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row.get("patient_id") != patient_id:
                        continue

                    record_id = row.get("record_id", "")
                    record_type_str = row.get("record_type", "OTHER")
                    author = row.get("author", "")
                    datetime_str = row.get("record_datetime", "")
                    content = row.get("content", "")

                    # Parse record type
                    try:
                        record_type = RecordType(record_type_str)
                    except ValueError:
                        record_type = RecordType.OTHER

                    # Parse datetime
                    try:
                        record_datetime = datetime.strptime(datetime_str, "%Y-%m-%d %H:%M:%S")
                    except ValueError:
                        try:
                            record_datetime = datetime.strptime(datetime_str, "%Y-%m-%d")
                        except ValueError:
                            record_datetime = datetime.now()

                    record = MedicalRecord(
                        record_id=record_id,
                        patient_id=patient_id,
                        record_type=record_type,
                        author=author,
                        record_datetime=record_datetime,
                        content=content,
                    )
                    records.append(record)

        except Exception as e:
            raise EMRAdapterError(f"Failed to parse CSV file: {e}")

        self._records_cache[patient_id] = records
        return records


class EMRAdapterError(Exception):
    """Exception raised when EMR adapter fails to load records."""
    pass


def create_emr_adapter(adapter_type: str, **kwargs) -> EMRAdapter:
    """Factory function to create an EMR adapter by type.

    Args:
        adapter_type: Type of adapter ("mock", "csv", or full class path)
        **kwargs: Arguments passed to the adapter constructor

    Returns:
        An instance of EMRAdapter

    Raises:
        EMRAdapterError: If adapter type is unknown
    """
    adapter_type = adapter_type.lower()

    if adapter_type == "mock":
        return MockEMRAdapter(**kwargs)
    elif adapter_type == "csv":
        if "csv_path" not in kwargs:
            raise EMRAdapterError("CSV adapter requires 'csv_path' parameter")
        return CSVEMRAdapter(**kwargs)
    else:
        raise EMRAdapterError(f"Unknown adapter type: {adapter_type}. Available types: mock, csv")
