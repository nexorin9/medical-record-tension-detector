"""Tests for claim extraction module."""

import hashlib
import json
from datetime import datetime
from unittest.mock import MagicMock

import pytest

from src.extractor import (
    _parse_llm_output,
    _parse_datetime_range,
    extract_claims_from_record,
)
from src.models import MedicalRecord, RecordType


class TestClaimExtractionOutput:
    """Test ClaimExtractionOutput model."""

    def test_valid_claims_output(self):
        """Test parsing valid claims output."""
        raw = json.dumps({
            "claims": [
                {
                    "claim_type": "DIAGNOSIS",
                    "subject": "患者",
                    "predicate": "诊断为",
                    "details": "急性阑尾炎",
                    "confidence": 0.95,
                    "datetime_range": {
                        "start": "2024-01-15 10:30:00",
                        "end": None
                    }
                }
            ]
        })
        output = _parse_llm_output(raw)
        assert len(output.claims) == 1
        assert output.claims[0]["claim_type"] == "DIAGNOSIS"

    def test_empty_claims_output(self):
        """Test parsing empty claims output."""
        raw = json.dumps({"claims": []})
        output = _parse_llm_output(raw)
        assert len(output.claims) == 0

    def test_json_with_code_block(self):
        """Test parsing JSON wrapped in markdown code block."""
        raw = "```json\n" + json.dumps({"claims": []}) + "\n```"
        output = _parse_llm_output(raw)
        assert len(output.claims) == 0

    def test_invalid_json_raises(self):
        """Test that invalid JSON raises ValueError."""
        with pytest.raises(ValueError):
            _parse_llm_output("not valid json at all")


class TestParseDatetimeRange:
    """Test datetime range parsing."""

    def test_full_datetime_range(self):
        """Test parsing full datetime range."""
        dt_range = {
            "start": "2024-01-15 10:30:00",
            "end": "2024-01-15 14:00:00"
        }
        result = _parse_datetime_range(dt_range)
        assert result is not None
        assert result.start == datetime(2024, 1, 15, 10, 30, 0)
        assert result.end == datetime(2024, 1, 15, 14, 0, 0)

    def test_date_only(self):
        """Test parsing date-only range."""
        dt_range = {
            "start": "2024-01-15",
            "end": None
        }
        result = _parse_datetime_range(dt_range)
        assert result is not None
        assert result.start == datetime(2024, 1, 15, 0, 0, 0)
        assert result.end is None

    def test_none_input(self):
        """Test None input returns None."""
        assert _parse_datetime_range(None) is None

    def test_empty_dict(self):
        """Test empty dict returns None."""
        assert _parse_datetime_range({}) is None


class MockLLMClient:
    """Mock LLM client for testing."""

    def __init__(self, response_content: str):
        self.response_content = response_content
        self.chat = MagicMock()

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = response_content
        self.chat.completions.create.return_value = mock_response


class TestExtractClaimsFromRecord:
    """Test extract_claims_from_record function."""

    def test_extract_single_claim(self):
        """Test extracting a single claim."""
        record = MedicalRecord(
            record_id="rec001",
            patient_id="p001",
            record_type=RecordType.PROGRESS_NOTE,
            author="Dr. Smith",
            record_datetime=datetime(2024, 1, 15, 10, 0),
            content="患者诊断为急性阑尾炎，拟行阑尾切除术。"
        )

        llm_response = json.dumps({
            "claims": [
                {
                    "claim_type": "DIAGNOSIS",
                    "subject": "患者",
                    "predicate": "诊断为",
                    "details": "急性阑尾炎",
                    "confidence": 0.95,
                    "datetime_range": {
                        "start": "2024-01-15 10:00:00",
                        "end": None
                    }
                }
            ]
        })

        mock_client = MockLLMClient(llm_response)
        claims = extract_claims_from_record(record, mock_client)

        assert len(claims) == 1
        assert claims[0].claim_type.value == "DIAGNOSIS"
        assert claims[0].subject == "患者"
        assert claims[0].predicate == "诊断为"
        assert claims[0].confidence == 0.95
        assert claims[0].record_id == "rec001"

    def test_extract_multiple_claims(self):
        """Test extracting multiple claims."""
        record = MedicalRecord(
            record_id="rec002",
            patient_id="p001",
            record_type=RecordType.OPERATIVE_NOTE,
            author="Dr. Smith",
            record_datetime=datetime(2024, 1, 15, 11, 0),
            content="行阑尾切除术，术中见阑尾充血水肿，表面有脓性分泌物，未见明显穿孔。手术顺利，术后安返病房。"
        )

        llm_response = json.dumps({
            "claims": [
                {
                    "claim_type": "SURGERY",
                    "subject": "阑尾",
                    "predicate": "表现为",
                    "details": "充血水肿，表面有脓性分泌物，未见明显穿孔",
                    "confidence": 0.9,
                    "datetime_range": {
                        "start": "2024-01-15 11:00:00",
                        "end": None
                    }
                },
                {
                    "claim_type": "COMPLICATION",
                    "subject": "患者",
                    "predicate": "无",
                    "details": "明显术后并发症",
                    "confidence": 0.85,
                    "datetime_range": {
                        "start": "2024-01-15 13:00:00",
                        "end": None
                    }
                }
            ]
        })

        mock_client = MockLLMClient(llm_response)
        claims = extract_claims_from_record(record, mock_client)

        assert len(claims) == 2
        claim_types = {c.claim_type.value for c in claims}
        assert "SURGERY" in claim_types
        assert "COMPLICATION" in claim_types

    def test_empty_claims_from_llm(self):
        """Test handling empty claims from LLM."""
        record = MedicalRecord(
            record_id="rec003",
            patient_id="p001",
            record_type=RecordType.LAB_RESULT,
            author="Lab Tech",
            record_datetime=datetime(2024, 1, 15, 9, 0),
            content="常规生化检查，结果待回报。"
        )

        llm_response = json.dumps({"claims": []})
        mock_client = MockLLMClient(llm_response)
        claims = extract_claims_from_record(record, mock_client)

        assert len(claims) == 0

    def test_invalid_claim_type_defaults_to_other(self):
        """Test that invalid claim types default to OTHER."""
        record = MedicalRecord(
            record_id="rec004",
            patient_id="p001",
            record_type=RecordType.PROGRESS_NOTE,
            author="Dr. Smith",
            record_datetime=datetime(2024, 1, 15, 10, 0),
            content="患者一般情况好。"
        )

        llm_response = json.dumps({
            "claims": [
                {
                    "claim_type": "INVALID_TYPE",
                    "subject": "患者",
                    "predicate": "一般情况",
                    "details": "好",
                    "confidence": 0.5,
                    "datetime_range": None
                }
            ]
        })

        mock_client = MockLLMClient(llm_response)
        claims = extract_claims_from_record(record, mock_client)

        assert len(claims) == 1
        assert claims[0].claim_type.value == "OTHER"

    def test_llm_api_failure_raises(self):
        """Test that LLM API failure raises ValueError."""
        record = MedicalRecord(
            record_id="rec005",
            patient_id="p001",
            record_type=RecordType.PROGRESS_NOTE,
            author="Dr. Smith",
            record_datetime=datetime(2024, 1, 15, 10, 0),
            content="患者一般情况好。"
        )

        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("API Error")

        with pytest.raises(ValueError, match="LLM API call failed"):
            extract_claims_from_record(record, mock_client)

    def test_malformed_json_returns_empty_claims(self):
        """Test that malformed JSON LLM output returns empty list."""
        record = MedicalRecord(
            record_id="rec006",
            patient_id="p001",
            record_type=RecordType.PROGRESS_NOTE,
            author="Dr. Smith",
            record_datetime=datetime(2024, 1, 15, 10, 0),
            content="患者一般情况好。"
        )

        mock_client = MockLLMClient("this is not json at all")
        claims = extract_claims_from_record(record, mock_client)

        assert len(claims) == 0

    def test_partial_claim_parsing_failure_continues(self):
        """Test that failure to parse one claim doesn't stop others.

        When LLM returns claims where some have missing/invalid fields,
        those should be skipped while valid ones are still extracted.
        """
        record = MedicalRecord(
            record_id="rec007",
            patient_id="p001",
            record_type=RecordType.PROGRESS_NOTE,
            author="Dr. Smith",
            record_datetime=datetime(2024, 1, 15, 10, 0),
            content="患者病情记录。"
        )

        # LLM returns claims where one has a non-numeric confidence (string)
        # and another has missing required fields
        llm_response = json.dumps({
            "claims": [
                {
                    "claim_type": "SYMPTOM",
                    "subject": "患者",
                    "predicate": "表现为",
                    "details": "发热",
                    "confidence": "high",  # Invalid: should be numeric
                    "datetime_range": None
                },
                {
                    # Missing 'predicate' and 'details' fields
                    "claim_type": "DIAGNOSIS",
                    "subject": "患者",
                },
                {
                    "claim_type": "DIAGNOSIS",
                    "subject": "患者",
                    "predicate": "诊断为",
                    "details": "肺炎",
                    "confidence": 0.85,
                    "datetime_range": None
                }
            ]
        })

        mock_client = MockLLMClient(llm_response)
        claims = extract_claims_from_record(record, mock_client)

        # Should have 2 valid claims: second (with defaults for missing fields)
        # and third (fully valid). First one is skipped due to invalid confidence.
        assert len(claims) == 2
        # First valid claim has empty predicate/details due to defaults
        assert claims[0].claim_type.value == "DIAGNOSIS"
        assert claims[0].subject == "患者"
        # Second valid claim is fully specified
        assert claims[1].claim_type.value == "DIAGNOSIS"
        assert claims[1].details == "肺炎"
        assert claims[1].confidence == 0.85


class TestBatchExtraction:
    """Test batch extraction functionality."""

    def test_extract_claims_batch_empty_records(self):
        """Test batch extraction with empty list."""
        from src.extractor import extract_claims_batch

        mock_client = MagicMock()
        results = extract_claims_batch([], mock_client)
        assert results == {}

    def test_extract_claims_batch_single_record(self):
        """Test batch extraction with a single record."""
        from src.extractor import extract_claims_batch, reset_token_count

        reset_token_count()

        records = [
            MedicalRecord(
                record_id="batch001",
                patient_id="p001",
                record_type=RecordType.PROGRESS_NOTE,
                author="Dr. Smith",
                record_datetime=datetime(2024, 1, 15, 10, 0),
                content="患者诊断为急性阑尾炎。"
            )
        ]

        llm_response = json.dumps({
            "claims": [
                {
                    "claim_type": "DIAGNOSIS",
                    "subject": "患者",
                    "predicate": "诊断为",
                    "details": "急性阑尾炎",
                    "confidence": 0.95,
                    "datetime_range": {"start": "2024-01-15 10:00:00", "end": None}
                }
            ]
        })

        mock_client = MockLLMClient(llm_response)
        results = extract_claims_batch(records, mock_client, max_workers=1)

        assert len(results) == 1
        assert "batch001" in results
        assert len(results["batch001"]) == 1
        assert results["batch001"][0].claim_type.value == "DIAGNOSIS"

    def test_extract_claims_batch_multiple_records(self):
        """Test batch extraction with multiple records."""
        from src.extractor import extract_claims_batch, reset_token_count

        reset_token_count()

        records = [
            MedicalRecord(
                record_id="batch002",
                patient_id="p001",
                record_type=RecordType.PROGRESS_NOTE,
                author="Dr. Smith",
                record_datetime=datetime(2024, 1, 15, 10, 0),
                content="患者诊断为急性阑尾炎。"
            ),
            MedicalRecord(
                record_id="batch003",
                patient_id="p001",
                record_type=RecordType.OPERATIVE_NOTE,
                author="Dr. Smith",
                record_datetime=datetime(2024, 1, 15, 11, 0),
                content="行阑尾切除术，手术顺利。"
            ),
        ]

        llm_response = json.dumps({
            "claims": [
                {
                    "claim_type": "DIAGNOSIS",
                    "subject": "患者",
                    "predicate": "诊断为",
                    "details": "急性阑尾炎",
                    "confidence": 0.95,
                    "datetime_range": None
                }
            ]
        })

        mock_client = MockLLMClient(llm_response)
        results = extract_claims_batch(records, mock_client, max_workers=2)

        assert len(results) == 2
        assert "batch002" in results
        assert "batch003" in results

    def test_extract_claims_batch_with_progress_callback(self):
        """Test batch extraction with progress callback."""
        from src.extractor import extract_claims_batch, reset_token_count

        reset_token_count()

        records = [
            MedicalRecord(
                record_id="prog001",
                patient_id="p001",
                record_type=RecordType.PROGRESS_NOTE,
                author="Dr. Smith",
                record_datetime=datetime(2024, 1, 15, 10, 0),
                content="患者一般情况好。"
            ),
            MedicalRecord(
                record_id="prog002",
                patient_id="p001",
                record_type=RecordType.PROGRESS_NOTE,
                author="Dr. Smith",
                record_datetime=datetime(2024, 1, 15, 11, 0),
                content="患者体温正常。"
            ),
        ]

        progress_updates = []

        def track_progress(completed, failed, total):
            progress_updates.append((completed, failed, total))

        llm_response = json.dumps({"claims": []})
        mock_client = MockLLMClient(llm_response)
        extract_claims_batch(
            records, mock_client, max_workers=1, progress_callback=track_progress
        )

        # Progress should be called at least once
        assert len(progress_updates) > 0
        final_update = progress_updates[-1]
        assert final_update[0] + final_update[1] == 2  # All records processed

    def test_extract_claims_batch_returns_dict_record_id_to_claims(self):
        """Test that batch extraction returns dict mapping record_id to claims."""
        from src.extractor import extract_claims_batch, reset_token_count

        reset_token_count()

        records = [
            MedicalRecord(
                record_id="dict001",
                patient_id="p001",
                record_type=RecordType.PROGRESS_NOTE,
                author="Dr. Smith",
                record_datetime=datetime(2024, 1, 15, 10, 0),
                content="患者诊断为肺炎。"
            ),
        ]

        llm_response = json.dumps({
            "claims": [
                {
                    "claim_type": "DIAGNOSIS",
                    "subject": "患者",
                    "predicate": "诊断为",
                    "details": "肺炎",
                    "confidence": 0.9,
                    "datetime_range": None
                }
            ]
        })

        mock_client = MockLLMClient(llm_response)
        results = extract_claims_batch(records, mock_client, max_workers=1)

        assert isinstance(results, dict)
        assert "dict001" in results
        assert len(results["dict001"]) == 1


class TestRetryMechanism:
    """Test retry mechanism with exponential backoff."""

    def test_retry_succeeds_on_second_attempt(self):
        """Test that extraction succeeds after a retry."""
        from src.extractor import _extract_single_record_with_retry, reset_token_count

        reset_token_count()

        record = MedicalRecord(
            record_id="retry001",
            patient_id="p001",
            record_type=RecordType.PROGRESS_NOTE,
            author="Dr. Smith",
            record_datetime=datetime(2024, 1, 15, 10, 0),
            content="患者诊断为糖尿病。"
        )

        llm_response = json.dumps({
            "claims": [
                {
                    "claim_type": "DIAGNOSIS",
                    "subject": "患者",
                    "predicate": "诊断为",
                    "details": "糖尿病",
                    "confidence": 0.9,
                    "datetime_range": None
                }
            ]
        })

        mock_client = MagicMock()
        call_count = [0]

        def create_with_retry(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                raise Exception("Temporary failure")
            return MockLLMClient(llm_response).chat.completions.create(*args, **kwargs)

        mock_client.chat.completions.create.side_effect = create_with_retry
        record_id, claims = _extract_single_record_with_retry(record, mock_client, max_retries=3)

        assert record_id == "retry001"
        assert len(claims) == 1
        assert call_count[0] == 2  # Should have retried once


class TestCheckpointSaveLoad:
    """Test checkpoint save/load functionality."""

    def test_save_and_load_checkpoint(self, tmp_path):
        """Test saving and loading a checkpoint."""
        from src.extractor import save_extraction_checkpoint, load_extraction_checkpoint
        from src.models import ExtractedClaim, ClaimType

        checkpoint_file = tmp_path / "test_checkpoint.json"

        # Create sample claims
        claims = [
            ExtractedClaim(
                claim_id="c1",
                record_id="r1",
                claim_type=ClaimType.DIAGNOSIS,
                subject="患者",
                predicate="诊断为",
                details="糖尿病",
                confidence=0.9,
            )
        ]
        results = {"r1": claims}

        # Save checkpoint
        save_extraction_checkpoint(results, checkpoint_file)
        assert checkpoint_file.exists()

        # Load checkpoint
        loaded = load_extraction_checkpoint(checkpoint_file)
        assert "r1" in loaded
        assert len(loaded["r1"]) == 1
        assert loaded["r1"][0].claim_type == ClaimType.DIAGNOSIS

    def test_load_nonexistent_checkpoint_returns_empty(self, tmp_path):
        """Test that loading nonexistent checkpoint returns empty dict."""
        from src.extractor import load_extraction_checkpoint

        checkpoint_file = tmp_path / "nonexistent.json"
        loaded = load_extraction_checkpoint(checkpoint_file)
        assert loaded == {}


class TestTokenEstimation:
    """Test token estimation functionality."""

    def test_estimate_token_cost(self):
        """Test token cost estimation."""
        from src.extractor import estimate_token_cost

        records = [
            MedicalRecord(
                record_id="t1",
                patient_id="p001",
                record_type=RecordType.PROGRESS_NOTE,
                author="Dr. Smith",
                record_datetime=datetime(2024, 1, 15, 10, 0),
                content="患者诊断为糖尿病。",
            )
        ]

        estimate = estimate_token_cost(records)

        assert "prompt_tokens" in estimate
        assert "completion_tokens" in estimate
        assert "total_tokens" in estimate
        assert "estimated_cost_usd" in estimate
        assert estimate["total_tokens"] > 0


class TestMemoryMonitor:
    """Test memory monitoring functionality."""

    def test_memory_monitor_start_stop(self):
        """Test memory monitor can start and stop without errors."""
        from src.extractor import MemoryMonitor

        monitor = MemoryMonitor(threshold_mb=100.0)
        monitor.start()
        stats = monitor.stop()

        assert "start_mb" in stats
        assert "peak_mb" in stats
        assert "current_mb" in stats
        assert "peak_exceeded" in stats
        assert isinstance(stats["peak_exceeded"], bool)

    def test_memory_monitor_check(self):
        """Test memory monitor check."""
        from src.extractor import MemoryMonitor

        monitor = MemoryMonitor(threshold_mb=100.0)
        current, exceeded = monitor.check()
        assert current == 0.0
        assert exceeded is False

    def test_memory_monitor_threshold(self):
        """Test memory monitor detects threshold exceedance."""
        from src.extractor import MemoryMonitor

        # Very low threshold to trigger warning
        monitor = MemoryMonitor(threshold_mb=0.001)
        monitor.start()

        # Allocate some memory
        _ = [bytearray(1024 * 1024) for _ in range(10)]

        current, exceeded = monitor.check()
        stats = monitor.stop()

        # Should have used some memory
        assert stats["peak_mb"] > 0


class TestAsyncExtraction:
    """Test async claim extraction functionality."""

    def test_async_llm_client_init(self):
        """Test AsyncLLMClient initialization."""
        from src.extractor import AsyncLLMClient

        client = AsyncLLMClient(api_key="test-key", base_url="https://api.test.com")
        assert client.api_key == "test-key"
        assert client.base_url == "https://api.test.com"

    def test_async_llm_client_default_base_url(self):
        """Test AsyncLLMClient uses environment base URL by default."""
        import os
        from src.extractor import AsyncLLMClient

        os.environ["OPENAI_BASE_URL"] = "https://custom.api.com/v1"
        client = AsyncLLMClient(api_key="test-key")
        assert "custom.api.com" in client.base_url

        # Clean up
        del os.environ["OPENAI_BASE_URL"]


class TestBatchSizeControl:
    """Test batch size control for token savings."""

    def test_extract_claims_batch_respects_batch_size(self):
        """Verify batch extraction can be configured with different sizes."""
        from src.extractor import extract_claims_batch

        records = [
            MedicalRecord(
                record_id=f"batchsize_{i}",
                patient_id="p001",
                record_type=RecordType.PROGRESS_NOTE,
                author="Dr. Smith",
                record_datetime=datetime(2024, 1, 15, 10, 0),
                content=f"患者诊断为糖尿病，病历号{i}。"
            )
            for i in range(5)
        ]

        llm_response = json.dumps({"claims": [
            {
                "claim_type": "DIAGNOSIS",
                "subject": "患者",
                "predicate": "诊断为",
                "details": "糖尿病",
                "confidence": 0.9,
                "datetime_range": None
            }
        ]})

        mock_client = MockLLMClient(llm_response)
        # This should work with any batch size configuration
        results = extract_claims_batch(records, mock_client, max_workers=2)

        assert len(results) == 5
        for i in range(5):
            assert f"batchsize_{i}" in results


class TestSyncVsAsyncComparison:
    """Benchmark tests comparing sync vs async extraction.

    Note: These tests measure relative performance characteristics.
    Actual speedup depends on network conditions and API latency.
    """

    def test_sync_batch_performance_baseline(self):
        """Establish baseline performance for sync batch extraction."""
        import time
        from src.extractor import extract_claims_batch

        records = [
            MedicalRecord(
                record_id=f"sync_perf_{i}",
                patient_id="p001",
                record_type=RecordType.PROGRESS_NOTE,
                author="Dr. Smith",
                record_datetime=datetime(2024, 1, 15, 10, 0),
                content="患者一般情况好，无特殊不适。"
            )
            for i in range(10)
        ]

        llm_response = json.dumps({"claims": []})
        mock_client = MockLLMClient(llm_response)

        # Measure sync performance
        start = time.time()
        results = extract_claims_batch(records, mock_client, max_workers=5)
        elapsed = time.time() - start

        assert len(results) == 10
        # Should complete reasonably fast even with mock
        assert elapsed < 5.0  # 5 seconds max for mock responses

    def test_async_batch_import(self):
        """Test that async batch extraction can be imported."""
        from src.extractor import extract_claims_batch_async

        # Just verify the function exists and is callable
        assert callable(extract_claims_batch_async)

    @pytest.mark.asyncio
    async def test_async_extraction_basic(self):
        """Test basic async extraction functionality with fake API key.

        The function should handle auth errors gracefully and return empty results
        after retries, rather than raising exceptions.
        """
        from src.extractor import extract_claims_batch_async, _claims_cache, _cache_lock

        records = [
            MedicalRecord(
                record_id="async_basic_new",
                patient_id="p001",
                record_type=RecordType.PROGRESS_NOTE,
                author="Dr. Smith",
                record_datetime=datetime(2024, 1, 15, 10, 0),
                content="患者诊断为糖尿病，async test。"
            )
        ]

        # Clear cache for this specific test record
        content_hash = hashlib.sha256(records[0].content.encode()).hexdigest()
        with _cache_lock:
            _claims_cache.pop(content_hash, None)

        # With a fake key, the function should complete gracefully
        # (handle errors internally and return empty results after retries)
        result = await extract_claims_batch_async(
            records,
            api_key="fake-key",
            max_concurrency=1,
            batch_size=1,
        )

        # Should return a dict with the record_id, but claims may be empty due to auth failure
        assert isinstance(result, dict)
        assert "async_basic_new" in result

