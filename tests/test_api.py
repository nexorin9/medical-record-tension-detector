"""Tests for the FastAPI Web service."""

import json
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.api import (
    app,
    analyze_patient,
    analyze_batch,
    get_patient_records,
    list_rules,
    create_rule,
    update_rule,
    delete_rule,
    health_check,
)
from src.models import (
    ClaimType,
    ContradictionPair,
    ExtractedClaim,
    MedicalRecord,
    RecordType,
    TensionReport,
)


# ---------------------------------------------------------------------------
# Test Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def client():
    """Create a test client for the FastAPI app."""
    return TestClient(app)


@pytest.fixture
def sample_records():
    """Create sample medical records for testing."""
    return [
        MedicalRecord(
            record_id="R001",
            patient_id="P001",
            record_type=RecordType.OPERATIVE_NOTE,
            author="Dr. Smith",
            record_datetime=datetime(2024, 1, 15, 9, 0),
            content="腹腔镜胆囊切除术，手术经过顺利，无并发症。",
        ),
        MedicalRecord(
            record_id="R002",
            patient_id="P001",
            record_type=RecordType.NURSING_RECORD,
            author="Nurse Wang",
            record_datetime=datetime(2024, 1, 15, 14, 0),
            content="患者术后发热，体温38.5°C，切口无明显红肿。",
        ),
    ]


@pytest.fixture
def sample_claims():
    """Create sample extracted claims for testing."""
    return [
        ExtractedClaim(
            claim_id="C001",
            record_id="R001",
            claim_type=ClaimType.COMPLICATION,
            subject="患者",
            predicate="无并发症",
            details="手术经过顺利，未见并发症",
            confidence=0.95,
        ),
        ExtractedClaim(
            claim_id="C002",
            record_id="R002",
            claim_type=ClaimType.SYMPTOM,
            subject="患者",
            predicate="发热",
            details="体温38.5°C",
            confidence=0.90,
        ),
    ]


@pytest.fixture
def mock_tension_report():
    """Create a mock tension report."""
    claim_a = ExtractedClaim(
        claim_id="C001",
        record_id="R001",
        claim_type=ClaimType.COMPLICATION,
        subject="患者",
        predicate="无并发症",
        details="手术经过顺利",
        confidence=0.95,
    )
    claim_b = ExtractedClaim(
        claim_id="C002",
        record_id="R002",
        claim_type=ClaimType.SYMPTOM,
        subject="患者",
        predicate="发热",
        details="体温38.5°C",
        confidence=0.90,
    )
    contradiction = ContradictionPair(
        pair_id="P001",
        claim_a=claim_a,
        claim_b=claim_b,
        contradiction_type="症状矛盾",
        severity=4,
        explanation="手术记录记载无并发症，但护理记录显示发热",
        is_explainable=False,
    )
    return TensionReport(
        patient_id="P001",
        total_records=2,
        total_claims=2,
        contradiction_pairs=[contradiction],
        tension_score=4.0,
        generated_at=datetime.now(),
    )


# ---------------------------------------------------------------------------
# Health Check Tests
# ---------------------------------------------------------------------------

class TestHealthCheck:
    """Tests for the health check endpoint."""

    def test_health_check_returns_ok(self, client):
        """Test that health check returns status ok."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "timestamp" in data
        assert "version" in data

    def test_health_check_includes_version(self, client):
        """Test that health check includes version info."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["version"] == "1.0.0"


# ---------------------------------------------------------------------------
# Analyze Endpoint Tests
# ---------------------------------------------------------------------------

class TestAnalyzeEndpoint:
    """Tests for the POST /analyze endpoint."""

    def test_analyze_returns_tension_report(self, client, sample_records, mock_tension_report):
        """Test that analyze endpoint returns a tension report."""
        with patch("src.api.run_analysis_pipeline", return_value=mock_tension_report):
            response = client.post(
                "/analyze",
                json={
                    "patient_id": "P001",
                    "records": [r.model_dump(mode="json") for r in sample_records],
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert data["patient_id"] == "P001"
        assert data["total_records"] == 2
        assert "tension_score" in data
        assert "contradiction_pairs" in data

    def test_analyze_with_empty_records(self, client):
        """Test analyze with empty records list."""
        with patch("src.api.run_analysis_pipeline") as mock_pipeline:
            mock_pipeline.return_value = TensionReport(
                patient_id="P001",
                total_records=0,
                total_claims=0,
                contradiction_pairs=[],
                tension_score=0.0,
            )
            response = client.post(
                "/analyze",
                json={
                    "patient_id": "P001",
                    "records": [],
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert data["total_records"] == 0
        assert data["tension_score"] == 0.0

    def test_analyze_with_invalid_records(self, client):
        """Test analyze with invalid record data."""
        response = client.post(
            "/analyze",
            json={
                "patient_id": "P001",
                "records": [{"invalid": "data"}],
            },
        )

        # FastAPI/Pydantic returns 422 for validation errors (invalid record data)
        assert response.status_code == 422

    def test_analyze_with_custom_config(self, client, sample_records, mock_tension_report):
        """Test analyze with custom LLM config."""
        with patch("src.api.run_analysis_pipeline", return_value=mock_tension_report):
            response = client.post(
                "/analyze",
                json={
                    "patient_id": "P001",
                    "records": [r.model_dump(mode="json") for r in sample_records],
                    "llm_model": "gpt-4o",
                    "llm_temperature": 0.2,
                    "enable_llm_detection": True,
                    "time_window_hours": 48,
                },
            )

        assert response.status_code == 200


# ---------------------------------------------------------------------------
# Batch Analyze Endpoint Tests
# ---------------------------------------------------------------------------

class TestBatchAnalyzeEndpoint:
    """Tests for the POST /analyze/batch endpoint."""

    def test_batch_analyze_returns_summary(self, client, sample_records):
        """Test that batch analyze returns a batch summary."""
        with patch("src.api.run_analysis_pipeline") as mock_pipeline:
            mock_pipeline.return_value = TensionReport(
                patient_id="P001",
                total_records=2,
                total_claims=2,
                contradiction_pairs=[],
                tension_score=2.5,
            )
            response = client.post(
                "/analyze/batch",
                json={
                    "patients": [
                        {
                            "patient_id": "P001",
                            "records": [r.model_dump(mode="json") for r in sample_records],
                        },
                    ],
                    "max_workers": 2,
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert data["total_patients"] == 1
        assert "patients" in data
        assert "generated_at" in data

    def test_batch_analyze_multiple_patients(self, client, sample_records):
        """Test batch analyze with multiple patients."""
        with patch("src.api.run_analysis_pipeline") as mock_pipeline:
            mock_pipeline.return_value = TensionReport(
                patient_id="P001",
                total_records=2,
                total_claims=2,
                contradiction_pairs=[],
                tension_score=2.5,
            )
            response = client.post(
                "/analyze/batch",
                json={
                    "patients": [
                        {
                            "patient_id": "P001",
                            "records": [r.model_dump(mode="json") for r in sample_records],
                        },
                        {
                            "patient_id": "P002",
                            "records": [r.model_dump(mode="json") for r in sample_records],
                        },
                    ],
                    "max_workers": 2,
                },
            )

        assert response.status_code == 200
        data = response.json()
        assert data["total_patients"] == 2


# ---------------------------------------------------------------------------
# Patient Records Endpoint Tests
# ---------------------------------------------------------------------------

class TestPatientRecordsEndpoint:
    """Tests for the GET /patients/{patient_id}/records endpoint."""

    def test_get_patient_records_returns_list(self, client):
        """Test that patient records endpoint returns a list."""
        response = client.get("/patients/P001/records")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)

    def test_get_patient_records_for_unknown_patient(self, client):
        """Test that unknown patient returns empty list."""
        response = client.get("/patients/UNKNOWN/records")
        assert response.status_code == 200
        data = response.json()
        assert data == []


# ---------------------------------------------------------------------------
# Contradiction Rules CRUD Tests
# ---------------------------------------------------------------------------

class TestRulesEndpoints:
    """Tests for the contradiction rules CRUD endpoints."""

    def test_list_rules_returns_list(self, client):
        """Test that list rules returns a list."""
        response = client.get("/contradiction-rules")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)

    def test_list_rules_enabled_only(self, client):
        """Test list rules with enabled_only filter."""
        response = client.get("/contradiction-rules?enabled_only=true")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        for rule in data:
            assert rule["enabled"] is True

    def test_create_rule(self, client):
        """Test creating a new rule."""
        rule_data = {
            "name": "Test Rule",
            "pattern_a": r"无并发症",
            "pattern_b": r"发热",
            "contradiction_type": "test",
            "severity": 3,
            "description": "Test rule description",
            "enabled": True,
        }
        response = client.post("/contradiction-rules", json=rule_data)
        assert response.status_code == 201
        data = response.json()
        assert data["name"] == "Test Rule"
        assert "rule_id" in data

    def test_create_rule_with_claim_types(self, client):
        """Test creating a rule with specific claim types."""
        rule_data = {
            "name": "Complication vs Symptom",
            "pattern_a": r"无并发症",
            "pattern_b": r"发热",
            "claim_type_a": "COMPLICATION",
            "claim_type_b": "SYMPTOM",
            "contradiction_type": "semantic",
            "severity": 4,
        }
        response = client.post("/contradiction-rules", json=rule_data)
        assert response.status_code == 201
        data = response.json()
        assert data["claim_type_a"] == "COMPLICATION"
        assert data["claim_type_b"] == "SYMPTOM"

    def test_create_rule_invalid_claim_type(self, client):
        """Test creating a rule with invalid claim type."""
        rule_data = {
            "name": "Invalid Rule",
            "pattern_a": r"test",
            "pattern_b": r"test",
            "claim_type_a": "INVALID_TYPE",
        }
        response = client.post("/contradiction-rules", json=rule_data)
        assert response.status_code == 400

    def test_update_rule(self, client):
        """Test updating an existing rule."""
        # First create a rule
        rule_data = {
            "name": "Update Test",
            "pattern_a": r"test",
            "pattern_b": r"test",
            "severity": 3,
        }
        create_response = client.post("/contradiction-rules", json=rule_data)
        assert create_response.status_code == 201
        rule_id = create_response.json()["rule_id"]

        # Update the rule
        update_data = {
            "name": "Updated Rule",
            "pattern_a": r"updated",
            "pattern_b": r"updated",
            "severity": 4,
        }
        response = client.put(f"/contradiction-rules/{rule_id}", json=update_data)
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "Updated Rule"
        assert data["severity"] == 4

    def test_update_nonexistent_rule(self, client):
        """Test updating a rule that doesn't exist."""
        update_data = {
            "name": "Nonexistent",
            "pattern_a": r"test",
            "pattern_b": r"test",
            "severity": 3,
        }
        response = client.put("/contradiction-rules/NONEXISTENT", json=update_data)
        assert response.status_code == 404

    def test_delete_rule(self, client):
        """Test deleting a rule."""
        # First create a rule
        rule_data = {
            "name": "Delete Test",
            "pattern_a": r"test",
            "pattern_b": r"test",
            "severity": 3,
        }
        create_response = client.post("/contradiction-rules", json=rule_data)
        assert create_response.status_code == 201
        rule_id = create_response.json()["rule_id"]

        # Delete the rule
        response = client.delete(f"/contradiction-rules/{rule_id}")
        assert response.status_code == 204

    def test_delete_builtin_rule_forbidden(self, client):
        """Test that deleting a built-in rule is forbidden."""
        response = client.delete("/contradiction-rules/R001")
        assert response.status_code == 403

    def test_delete_nonexistent_rule(self, client):
        """Test deleting a rule that doesn't exist."""
        response = client.delete("/contradiction-rules/NONEXISTENT")
        assert response.status_code == 404


# ---------------------------------------------------------------------------
# SSE Stream Endpoint Tests
# ---------------------------------------------------------------------------

class TestAnalyzeStreamEndpoint:
    """Tests for the GET /analyze/stream endpoint."""

    def test_analyze_stream_returns_sse(self, client, sample_records):
        """Test that stream endpoint returns SSE format."""
        records_json = json.dumps([r.model_dump(mode="json") for r in sample_records])
        with patch("src.api.run_analysis_pipeline") as mock_pipeline:
            mock_pipeline.return_value = TensionReport(
                patient_id="P001",
                total_records=2,
                total_claims=2,
                contradiction_pairs=[],
                tension_score=2.5,
            )
            response = client.get(
                f"/analyze/stream?patient_id=P001&records_json={records_json}",
            )

        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]

    def test_analyze_stream_invalid_json(self, client):
        """Test stream endpoint with invalid JSON."""
        response = client.get(
            "/analyze/stream?patient_id=P001&records_json=invalid",
        )
        assert response.status_code == 400


# ---------------------------------------------------------------------------
# OpenAPI Schema Tests
# ---------------------------------------------------------------------------

class TestOpenAPISchema:
    """Tests for OpenAPI documentation."""

    def test_openapi_schema_available(self, client):
        """Test that OpenAPI schema is available."""
        response = client.get("/openapi.json")
        assert response.status_code == 200
        data = response.json()
        assert "paths" in data
        assert "/analyze" in data["paths"]
        assert "/health" in data["paths"]
        assert "/contradiction-rules" in data["paths"]

    def test_docs_endpoint_available(self, client):
        """Test that Swagger UI docs endpoint is available."""
        response = client.get("/docs")
        assert response.status_code == 200

    def test_redoc_endpoint_available(self, client):
        """Test that ReDoc endpoint is available."""
        response = client.get("/redoc")
        assert response.status_code == 200


# ---------------------------------------------------------------------------
# CORS Tests
# ---------------------------------------------------------------------------

class TestCORS:
    """Tests for CORS configuration."""

    def test_cors_headers_present(self, client):
        """Test that CORS headers are present."""
        response = client.options(
            "/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
            },
        )
        # CORS preflight should return 200
        assert response.status_code == 200


# ---------------------------------------------------------------------------
# Error Handling Tests
# ---------------------------------------------------------------------------

class TestErrorHandling:
    """Tests for error handling."""

    def test_invalid_json_body(self, client):
        """Test handling of invalid JSON body."""
        response = client.post(
            "/analyze",
            content="not valid json",
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 422

    def test_missing_required_fields(self, client):
        """Test handling of missing required fields."""
        response = client.post(
            "/analyze",
            json={"patient_id": "P001"},  # missing records
        )
        assert response.status_code == 422
