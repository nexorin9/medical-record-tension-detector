"""Unit tests for data models."""

import json
from datetime import datetime
from src.models import (
    ClaimType,
    RecordType,
    DateTimeRange,
    MedicalRecord,
    ExtractedClaim,
    ContradictionPair,
    TensionReport,
)


def test_claim_type_enum():
    """Test ClaimType enum values."""
    assert ClaimType.SYMPTOM.value == "SYMPTOM"
    assert ClaimType.DIAGNOSIS.value == "DIAGNOSIS"
    assert ClaimType.SURGERY.value == "SURGERY"
    assert ClaimType.COMPLICATION.value == "COMPLICATION"
    assert ClaimType.NURSING_EVENT.value == "NURSING_EVENT"
    assert ClaimType.DISCHARGE_STATUS.value == "DISCHARGE_STATUS"
    assert ClaimType.OTHER.value == "OTHER"


def test_record_type_enum():
    """Test RecordType enum values."""
    assert RecordType.OPERATIVE_NOTE.value == "OPERATIVE_NOTE"
    assert RecordType.NURSING_RECORD.value == "NURSING_RECORD"
    assert RecordType.PROGRESS_NOTE.value == "PROGRESS_NOTE"
    assert RecordType.DISCHARGE_SUMMARY.value == "DISCHARGE_SUMMARY"
    assert RecordType.ORDER.value == "ORDER"
    assert RecordType.LAB_RESULT.value == "LAB_RESULT"
    assert RecordType.OTHER.value == "OTHER"


def test_datetime_range():
    """Test DateTimeRange model."""
    now = datetime(2024, 1, 15, 10, 30, 0)
    dt_range = DateTimeRange(start=now)
    assert dt_range.start == now
    assert dt_range.end is None

    end = datetime(2024, 1, 15, 11, 0, 0)
    dt_range_with_end = DateTimeRange(start=now, end=end)
    assert dt_range_with_end.start == now
    assert dt_range_with_end.end == end


def test_medical_record_serialization():
    """Test MedicalRecord serialization and deserialization."""
    record = MedicalRecord(
        record_id="REC001",
        patient_id="PAT001",
        record_type=RecordType.OPERATIVE_NOTE,
        author="Dr. Smith",
        record_datetime=datetime(2024, 1, 15, 10, 30, 0),
        content="Patient underwent appendectomy. No complications observed.",
    )

    # Test to_dict
    data = record.model_dump()
    assert data["record_id"] == "REC001"
    assert data["patient_id"] == "PAT001"
    assert data["record_type"] == RecordType.OPERATIVE_NOTE
    assert data["author"] == "Dr. Smith"
    assert data["content"] == "Patient underwent appendectomy. No complications observed."

    # Test from_dict
    record2 = MedicalRecord(**data)
    assert record2.record_id == record.record_id
    assert record2.patient_id == record.patient_id
    assert record2.record_type == record.record_type
    assert record2.author == record.author
    assert record2.record_datetime == record.record_datetime
    assert record2.content == record.content


def test_extracted_claim_serialization():
    """Test ExtractedClaim serialization and deserialization."""
    claim = ExtractedClaim(
        claim_id="CLM001",
        record_id="REC001",
        claim_type=ClaimType.COMPLICATION,
        subject="patient",
        predicate="has no",
        details="complications",
        confidence=0.95,
        datetime_range=DateTimeRange(
            start=datetime(2024, 1, 15, 10, 30, 0),
            end=datetime(2024, 1, 15, 11, 0, 0)
        ),
    )

    # Test to_dict
    data = claim.model_dump()
    assert data["claim_id"] == "CLM001"
    assert data["record_id"] == "REC001"
    assert data["claim_type"] == ClaimType.COMPLICATION
    assert data["subject"] == "patient"
    assert data["predicate"] == "has no"
    assert data["details"] == "complications"
    assert data["confidence"] == 0.95

    # Test from_dict
    claim2 = ExtractedClaim(**data)
    assert claim2.claim_id == claim.claim_id
    assert claim2.record_id == claim.record_id
    assert claim2.claim_type == claim.claim_type
    assert claim2.subject == claim.subject
    assert claim2.predicate == claim.predicate
    assert claim2.confidence == claim.confidence
    assert claim2.datetime_range.start == claim.datetime_range.start


def test_contradiction_pair_serialization():
    """Test ContradictionPair serialization and deserialization."""
    claim_a = ExtractedClaim(
        claim_id="CLM001",
        record_id="REC001",
        claim_type=ClaimType.COMPLICATION,
        subject="patient",
        predicate="has no",
        details="complications",
        confidence=0.95,
    )

    claim_b = ExtractedClaim(
        claim_id="CLM002",
        record_id="REC002",
        claim_type=ClaimType.NURSING_EVENT,
        subject="patient",
        predicate="has",
        details="fever 38.5C",
        confidence=0.90,
    )

    pair = ContradictionPair(
        pair_id="PAIR001",
        claim_a=claim_a,
        claim_b=claim_b,
        contradiction_type="complication_denial_vs_actual",
        severity=4,
        explanation="Surgery record states no complications but nursing record shows fever",
        is_explainable=False,
    )

    # Test to_dict
    data = pair.model_dump()
    assert data["pair_id"] == "PAIR001"
    assert data["claim_a"]["claim_id"] == "CLM001"
    assert data["claim_b"]["claim_id"] == "CLM002"
    assert data["severity"] == 4
    assert data["is_explainable"] is False

    # Test from_dict
    pair2 = ContradictionPair(**data)
    assert pair2.pair_id == pair.pair_id
    assert pair2.claim_a.claim_id == claim_a.claim_id
    assert pair2.claim_b.claim_id == claim_b.claim_id
    assert pair2.severity == pair.severity


def test_tension_report_serialization():
    """Test TensionReport serialization and deserialization."""
    report = TensionReport(
        patient_id="PAT001",
        total_records=5,
        total_claims=20,
        contradiction_pairs=[],
        tension_score=3.5,
    )

    # Test to_dict
    data = report.model_dump()
    assert data["patient_id"] == "PAT001"
    assert data["total_records"] == 5
    assert data["total_claims"] == 20
    assert data["tension_score"] == 3.5
    assert data["generated_at"] is not None

    # Test from_dict
    report2 = TensionReport(**data)
    assert report2.patient_id == report.patient_id
    assert report2.total_records == report.total_records
    assert report2.total_claims == report.total_claims
    assert report2.tension_score == report.tension_score


def test_tension_report_with_contradictions():
    """Test TensionReport with contradiction pairs."""
    claim_a = ExtractedClaim(
        claim_id="CLM001",
        record_id="REC001",
        claim_type=ClaimType.COMPLICATION,
        subject="patient",
        predicate="has no",
        details="complications",
        confidence=0.95,
    )

    claim_b = ExtractedClaim(
        claim_id="CLM002",
        record_id="REC002",
        claim_type=ClaimType.NURSING_EVENT,
        subject="patient",
        predicate="has",
        details="fever 38.5C",
        confidence=0.90,
    )

    pair = ContradictionPair(
        pair_id="PAIR001",
        claim_a=claim_a,
        claim_b=claim_b,
        contradiction_type="complication_denial_vs_actual",
        severity=4,
        explanation="Surgery record states no complications but nursing record shows fever",
        is_explainable=False,
    )

    report = TensionReport(
        patient_id="PAT001",
        total_records=5,
        total_claims=20,
        contradiction_pairs=[pair],
        tension_score=5.2,
    )

    # Test serialization with nested objects
    data = report.model_dump()
    assert len(data["contradiction_pairs"]) == 1
    assert data["contradiction_pairs"][0]["pair_id"] == "PAIR001"

    # Test deserialization
    report2 = TensionReport(**data)
    assert len(report2.contradiction_pairs) == 1
    assert report2.contradiction_pairs[0].claim_a.claim_id == "CLM001"


def test_json_serialization():
    """Test JSON serialization for all models."""
    record = MedicalRecord(
        record_id="REC001",
        patient_id="PAT001",
        record_type=RecordType.PROGRESS_NOTE,
        author="Dr. Wang",
        record_datetime=datetime(2024, 1, 15, 14, 0, 0),
        content="Patient recovering well. Vital signs stable.",
    )

    # Test JSON encoding/decoding
    json_str = record.model_dump_json()
    record_decoded = MedicalRecord.model_validate_json(json_str)
    assert record_decoded.record_id == record.record_id
    assert record_decoded.patient_id == record.patient_id


def test_claim_confidence_validation():
    """Test confidence score validation."""
    # Valid confidence
    claim = ExtractedClaim(
        claim_id="CLM001",
        record_id="REC001",
        claim_type=ClaimType.DIAGNOSIS,
        subject="patient",
        predicate="diagnosed with",
        details="diabetes",
        confidence=0.85,
    )
    assert claim.confidence == 0.85


def test_severity_validation():
    """Test severity level validation (1-5)."""
    claim_a = ExtractedClaim(
        claim_id="CLM001",
        record_id="REC001",
        claim_type=ClaimType.COMPLICATION,
        subject="patient",
        predicate="has",
        details="condition",
        confidence=0.9,
    )

    claim_b = ExtractedClaim(
        claim_id="CLM002",
        record_id="REC002",
        claim_type=ClaimType.COMPLICATION,
        subject="patient",
        predicate="has not",
        details="condition",
        confidence=0.9,
    )

    # Valid severity
    pair = ContradictionPair(
        pair_id="PAIR001",
        claim_a=claim_a,
        claim_b=claim_b,
        contradiction_type="test",
        severity=3,
        explanation="test explanation",
        is_explainable=False,
    )
    assert pair.severity == 3
