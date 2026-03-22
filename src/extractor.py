"""LLM-based claim extraction from medical records."""

import asyncio
import hashlib
import json
import logging
import time
import tracemalloc
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Optional

import pydantic

from .models import (
    ClaimType,
    DateTimeRange,
    ExtractedClaim,
    MedicalRecord,
)
from .prompts import CLAIM_EXTRACTION_SYSTEM_PROMPT, CLAIM_EXTRACTION_USER_PROMPT

logger = logging.getLogger(__name__)

# Global token counter and lock for thread-safe token tracking
_total_tokens = 0
_token_lock = Lock()

# Cache for claims: text hash -> list of claims (for deduplication)
_claims_cache: dict[str, list[ExtractedClaim]] = {}
_cache_lock = Lock()


def _get_content_hash(record: MedicalRecord) -> str:
    """Get SHA256 hash of record content for cache key."""
    return hashlib.sha256(record.content.encode()).hexdigest()


def _update_token_count(prompt_tokens: int, completion_tokens: int) -> None:
    """Thread-safe update of total token count."""
    global _total_tokens
    with _token_lock:
        _total_tokens += prompt_tokens + completion_tokens


def get_total_tokens() -> int:
    """Get total tokens used across all extractions."""
    global _total_tokens
    with _token_lock:
        return _total_tokens


def reset_token_count() -> None:
    """Reset token counter to zero."""
    global _total_tokens
    with _token_lock:
        _total_tokens = 0


class ClaimExtractionOutput(pydantic.BaseModel):
    """Pydantic model corresponding to LLM JSON output format."""
    claims: list[dict] = pydantic.Field(default_factory=list)


def _parse_llm_output(raw_text: str) -> ClaimExtractionOutput:
    """Parse LLM raw output into ClaimExtractionOutput.

    Args:
        raw_text: Raw text output from LLM

    Returns:
        ClaimExtractionOutput parsed from JSON

    Raises:
        ValueError: If JSON parsing fails
    """
    try:
        # Try to extract JSON from the response
        text = raw_text.strip()

        # Handle cases where LLM might add markdown code blocks
        if text.startswith("```json"):
            text = text[7:]
        elif text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]

        text = text.strip()

        data = json.loads(text)
        return ClaimExtractionOutput(**data)
    except json.JSONDecodeError as e:
        logger.warning(f"Failed to parse LLM output as JSON: {e}. Raw output: {raw_text[:200]}")
        raise ValueError(f"Invalid JSON output from LLM: {e}")


def _build_claim_extraction_messages(record: MedicalRecord) -> list[dict]:
    """Build messages for claim extraction prompt.

    Args:
        record: Medical record to extract claims from

    Returns:
        List of message dicts for LLM
    """
    user_prompt = CLAIM_EXTRACTION_USER_PROMPT.format(
        record_content=record.content
    )
    return [
        {"role": "system", "content": CLAIM_EXTRACTION_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def _parse_datetime_range(dt_range: Optional[dict]) -> Optional[DateTimeRange]:
    """Parse datetime range from dict to DateTimeRange model.

    Args:
        dt_range: Dict with start/end keys or None

    Returns:
        DateTimeRange object or None
    """
    if not dt_range:
        return None

    try:
        start_str = dt_range.get("start", "")
        end_str = dt_range.get("end", "")

        # Try parsing with time, fall back to date only
        for fmt in ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d"]:
            try:
                start = datetime.strptime(start_str, fmt)
                break
            except ValueError:
                continue
        else:
            start = datetime.now()

        end = None
        if end_str:
            for fmt in ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d"]:
                try:
                    end = datetime.strptime(end_str, fmt)
                    break
                except ValueError:
                    continue

        return DateTimeRange(start=start, end=end)
    except Exception:
        return None


def extract_claims_from_record(
    record: MedicalRecord,
    llm_client,
) -> list[ExtractedClaim]:
    """Extract claims from a single medical record using LLM.

    Args:
        record: MedicalRecord to extract claims from
        llm_client: LLM client with chat completion interface
            Expected to have a create method returning a response
            with .content attribute containing the response text

    Returns:
        List of ExtractedClaim objects

    Raises:
        ValueError: If LLM output cannot be parsed
    """
    start_time = time.time()
    messages = _build_claim_extraction_messages(record)

    logger.debug(f"Extracting claims from record {record.record_id}")

    try:
        response = llm_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.1,
            response_format={"type": "json_object"},
        )
        raw_output = response.choices[0].message.content
    except Exception as e:
        logger.error(f"LLM API call failed: {e}")
        raise ValueError(f"LLM API call failed: {e}")

    elapsed = time.time() - start_time
    logger.debug(f"LLM call completed in {elapsed:.2f}s")

    try:
        extraction_output = _parse_llm_output(raw_output)
    except ValueError:
        logger.warning(f"Failed to parse LLM output for record {record.record_id}")
        return []

    claims: list[ExtractedClaim] = []
    for i, claim_data in enumerate(extraction_output.claims):
        try:
            claim_type_str = claim_data.get("claim_type", "OTHER")
            # Map string to ClaimType enum
            try:
                claim_type = ClaimType(claim_type_str)
            except ValueError:
                claim_type = ClaimType.OTHER

            datetime_range = _parse_datetime_range(claim_data.get("datetime_range"))

            claim = ExtractedClaim(
                claim_id=f"{record.record_id}_claim_{i}_{uuid.uuid4().hex[:8]}",
                record_id=record.record_id,
                claim_type=claim_type,
                subject=claim_data.get("subject", ""),
                predicate=claim_data.get("predicate", ""),
                details=claim_data.get("details", ""),
                confidence=claim_data.get("confidence", 0.5),
                datetime_range=datetime_range,
            )
            claims.append(claim)
        except Exception as e:
            logger.warning(f"Failed to parse claim {i}: {e}, data: {claim_data}")
            continue

    logger.info(f"Extracted {len(claims)} claims from record {record.record_id} in {elapsed:.2f}s")
    return claims


def _extract_single_record_with_retry(
    record: MedicalRecord,
    llm_client,
    max_retries: int = 3,
    use_cache: bool = True,
) -> tuple[str, list[ExtractedClaim]]:
    """Extract claims from a single record with exponential backoff retry.

    Args:
        record: MedicalRecord to extract claims from
        llm_client: LLM client
        max_retries: Maximum number of retry attempts
        use_cache: Whether to use the claims cache

    Returns:
        Tuple of (record_id, list of ExtractedClaim)
    """
    # Check cache first if enabled
    if use_cache:
        content_hash = _get_content_hash(record)
        with _cache_lock:
            if content_hash in _claims_cache:
                logger.debug(f"Cache hit for record {record.record_id}")
                return record.record_id, _claims_cache[content_hash]

    # Retry loop with exponential backoff
    for attempt in range(max_retries):
        try:
            claims = extract_claims_from_record(record, llm_client)

            # Update cache if enabled
            if use_cache:
                content_hash = _get_content_hash(record)
                with _cache_lock:
                    _claims_cache[content_hash] = claims

            return record.record_id, claims
        except Exception as e:
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt  # Exponential backoff: 1s, 2s, 4s...
                logger.warning(
                    f"Attempt {attempt + 1}/{max_retries} failed for record "
                    f"{record.record_id}: {e}. Retrying in {wait_time}s..."
                )
                time.sleep(wait_time)
            else:
                logger.error(
                    f"All {max_retries} attempts failed for record {record.record_id}: {e}"
                )

    # Return empty claims after all retries failed
    return record.record_id, []


class ExtractionProgress:
    """Track progress of batch extraction."""

    def __init__(self, total: int):
        self.total = total
        self.completed = 0
        self.failed = 0
        self.lock = Lock()

    def increment_completed(self) -> None:
        with self.lock:
            self.completed += 1

    def increment_failed(self) -> None:
        with self.lock:
            self.failed += 1

    def get_progress(self) -> tuple[int, int, int]:
        with self.lock:
            return self.completed, self.failed, self.total


def extract_claims_batch(
    records: list[MedicalRecord],
    llm_client,
    max_workers: int = 5,
    max_retries: int = 3,
    use_cache: bool = True,
    progress_callback=None,
) -> dict[str, list[ExtractedClaim]]:
    """Extract claims from multiple medical records in parallel.

    Args:
        records: List of MedicalRecords to process
        llm_client: LLM client with chat completion interface
        max_workers: Maximum number of parallel workers
        max_retries: Maximum retry attempts per record
        use_cache: Whether to use claims cache for deduplication
        progress_callback: Optional callback(completed, failed, total) for progress updates

    Returns:
        Dict mapping record_id -> list of ExtractedClaim
    """
    if not records:
        return {}

    results: dict[str, list[ExtractedClaim]] = {}
    progress = ExtractionProgress(len(records))

    # Check for cached results and skip already-processed records
    remaining_records = []
    for record in records:
        if use_cache:
            content_hash = _get_content_hash(record)
            with _cache_lock:
                if content_hash in _claims_cache:
                    results[record.record_id] = _claims_cache[content_hash]
                    progress.increment_completed()
                    if progress_callback:
                        progress_callback(progress.completed, progress.failed, progress.total)
                    continue
        remaining_records.append(record)

    logger.info(
        f"Starting batch extraction: {len(remaining_records)} records to process "
        f"({len(results)} already cached)"
    )

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_record = {
            executor.submit(
                _extract_single_record_with_retry,
                record,
                llm_client,
                max_retries,
                use_cache,
            ): record
            for record in remaining_records
        }

        for future in as_completed(future_to_record):
            record = future_to_record[future]
            try:
                record_id, claims = future.result()
                results[record_id] = claims
                if claims:
                    progress.increment_completed()
                else:
                    progress.increment_failed()
            except Exception as e:
                logger.error(f"Unexpected error processing record {record.record_id}: {e}")
                results[record.record_id] = []
                progress.increment_failed()

            if progress_callback:
                progress_callback(progress.completed, progress.failed, progress.total)

    logger.info(
        f"Batch extraction completed: {progress.completed} succeeded, "
        f"{progress.failed} failed out of {progress.total} total"
    )

    return results


def _get_resume_file_path() -> Path:
    """Get path to the resume checkpoint file."""
    return Path("data") / ".extraction_checkpoint.json"


def save_extraction_checkpoint(
    results: dict[str, list[ExtractedClaim]],
    checkpoint_path: Optional[Path] = None,
) -> None:
    """Save extraction results to checkpoint file for resume capability.

    Args:
        results: Dict mapping record_id -> list of ExtractedClaim
        checkpoint_path: Optional custom path for checkpoint file
    """
    if checkpoint_path is None:
        checkpoint_path = _get_resume_file_path()

    # Convert to serializable format
    serializable_results = {}
    for record_id, claims in results.items():
        serializable_results[record_id] = [claim.model_dump(mode="json") for claim in claims]

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    with open(checkpoint_path, "w", encoding="utf-8") as f:
        json.dump(serializable_results, f, ensure_ascii=False, indent=2)

    logger.info(f"Saved checkpoint with {len(results)} records to {checkpoint_path}")


def load_extraction_checkpoint(
    checkpoint_path: Optional[Path] = None,
) -> dict[str, list[ExtractedClaim]]:
    """Load extraction results from checkpoint file.

    Args:
        checkpoint_path: Optional custom path for checkpoint file

    Returns:
        Dict mapping record_id -> list of ExtractedClaim, or empty dict if no checkpoint
    """
    if checkpoint_path is None:
        checkpoint_path = _get_resume_file_path()

    if not checkpoint_path.exists():
        logger.debug(f"No checkpoint file found at {checkpoint_path}")
        return {}

    try:
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        results = {}
        for record_id, claims_data in data.items():
            claims = []
            for claim_data in claims_data:
                # Handle datetime conversion
                if "datetime_range" in claim_data and claim_data["datetime_range"]:
                    dt_range = claim_data["datetime_range"]
                    if isinstance(dt_range.get("start"), str):
                        for fmt in ["%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"]:
                            try:
                                dt_range["start"] = datetime.strptime(dt_range["start"], fmt)
                                break
                            except ValueError:
                                continue
                        if isinstance(dt_range.get("end"), str):
                            for fmt in ["%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"]:
                                try:
                                    dt_range["end"] = datetime.strptime(dt_range["end"], fmt)
                                    break
                                except ValueError:
                                    continue
                try:
                    claims.append(ExtractedClaim(**claim_data))
                except Exception as e:
                    logger.warning(f"Failed to restore claim {claim_data.get('claim_id')}: {e}")
                    continue
            results[record_id] = claims

        logger.info(f"Loaded checkpoint with {len(results)} records from {checkpoint_path}")
        return results
    except Exception as e:
        logger.error(f"Failed to load checkpoint: {e}")
        return {}


def extract_claims_batch_with_resume(
    records: list[MedicalRecord],
    llm_client,
    max_workers: int = 5,
    max_retries: int = 3,
    checkpoint_path: Optional[Path] = None,
    progress_callback=None,
) -> dict[str, list[ExtractedClaim]]:
    """Extract claims from multiple records with resume capability.

    This function saves checkpoint after each record completion,
    allowing recovery if the process is interrupted.

    Args:
        records: List of MedicalRecords to process
        llm_client: LLM client
        max_workers: Maximum number of parallel workers
        max_retries: Maximum retry attempts per record
        checkpoint_path: Optional custom path for checkpoint file
        progress_callback: Optional callback for progress updates

    Returns:
        Dict mapping record_id -> list of ExtractedClaim
    """
    if checkpoint_path is None:
        checkpoint_path = _get_resume_file_path()

    # Try to load existing checkpoint
    results = load_extraction_checkpoint(checkpoint_path)
    if results:
        logger.info(f"Resuming from checkpoint: {len(results)} records already processed")

    # Determine which records still need processing
    processed_ids = set(results.keys())
    remaining_records = [r for r in records if r.record_id not in processed_ids]

    if not remaining_records:
        logger.info("All records already processed from checkpoint")
        return results

    progress = ExtractionProgress(len(records))

    # Update progress for already-completed records
    for _ in results.values():
        progress.increment_completed()
    if progress_callback:
        progress_callback(progress.completed, progress.failed, progress.total)

    def _process_and_checkpoint(record: MedicalRecord) -> tuple[str, list[ExtractedClaim]]:
        """Process a record and save checkpoint on success."""
        record_id, claims = _extract_single_record_with_retry(
            record, llm_client, max_retries, use_cache=False
        )
        # Save checkpoint after each successful record
        results[record_id] = claims
        save_extraction_checkpoint(results, checkpoint_path)
        return record_id, claims

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_record = {
            executor.submit(_process_and_checkpoint, record): record
            for record in remaining_records
        }

        for future in as_completed(future_to_record):
            record = future_to_record[future]
            try:
                record_id, claims = future.result()
                results[record_id] = claims
                if claims:
                    progress.increment_completed()
                else:
                    progress.increment_failed()
            except Exception as e:
                logger.error(f"Unexpected error processing record {record.record_id}: {e}")
                results[record.record_id] = []
                progress.increment_failed()

            if progress_callback:
                progress_callback(progress.completed, progress.failed, progress.total)

    logger.info(
        f"Batch extraction with resume completed: {progress.completed} succeeded, "
        f"{progress.failed} failed out of {progress.total} total"
    )

    return results


def estimate_token_cost(
    records: list[MedicalRecord],
    avg_prompt_tokens_per_record: int = 500,
    avg_completion_tokens_per_record: int = 300,
) -> dict[str, int]:
    """Estimate token usage for batch extraction.

    Args:
        records: List of records to process
        avg_prompt_tokens_per_record: Estimated prompt tokens per record
        avg_completion_tokens_per_record: Estimated completion tokens per record

    Returns:
        Dict with 'prompt_tokens', 'completion_tokens', 'total_tokens' estimates
    """
    n_records = len(records)
    prompt_tokens = n_records * avg_prompt_tokens_per_record
    completion_tokens = n_records * avg_completion_tokens_per_record

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "estimated_cost_usd": (prompt_tokens * 0.15 + completion_tokens * 0.60) / 1_000_000,
    }


# =============================================================================
# Async Extraction with httpx
# =============================================================================


class MemoryMonitor:
    """Monitor memory usage during batch processing to avoid OOM."""

    def __init__(self, threshold_mb: float = 500.0):
        """Initialize memory monitor.

        Args:
            threshold_mb: Memory threshold in MB. If exceeded, triggers warning.
        """
        self.threshold_bytes = threshold_mb * 1024 * 1024
        self.start_memory = 0
        self.peak_memory = 0
        self._enabled = False

    def start(self) -> None:
        """Start memory monitoring."""
        tracemalloc.start()
        self.start_memory, _ = tracemalloc.get_traced_memory()
        self._enabled = True
        logger.debug(f"Memory monitor started. Threshold: {self.threshold_bytes / 1024 / 1024:.1f} MB")

    def stop(self) -> dict[str, float]:
        """Stop memory monitoring and return statistics.

        Returns:
            Dict with memory statistics in MB
        """
        if not self._enabled:
            return {"start_mb": 0, "peak_mb": 0, "current_mb": 0, "peak_exceeded": False}

        current_memory, peak_memory = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        self._enabled = False
        stats = {
            "start_mb": self.start_memory / 1024 / 1024,
            "peak_mb": peak_memory / 1024 / 1024,
            "current_mb": current_memory / 1024 / 1024,
            "peak_exceeded": peak_memory > self.threshold_bytes,
        }
        logger.debug(
            f"Memory monitor stopped. Peak: {stats['peak_mb']:.1f} MB, "
            f"Current: {stats['current_mb']:.1f} MB"
        )
        return stats

    def check(self) -> tuple[float, bool]:
        """Check current memory usage.

        Returns:
            Tuple of (current_mb, is_exceeded)
        """
        if not self._enabled:
            return 0.0, False

        current_memory, peak_memory = tracemalloc.get_traced_memory()
        self.peak_memory = max(self.peak_memory, peak_memory)
        return current_memory / 1024 / 1024, peak_memory > self.threshold_bytes


class AsyncLLMClient:
    """Async wrapper for OpenAI LLM client using httpx."""

    def __init__(self, api_key: str, base_url: Optional[str] = None, timeout: float = 60.0):
        """Initialize async LLM client.

        Args:
            api_key: OpenAI API key
            base_url: Optional base URL for API proxy
            timeout: Request timeout in seconds
        """
        import os

        self.api_key = api_key
        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.timeout = timeout

    async def _make_request(self, messages: list[dict], model: str = "gpt-4o-mini") -> dict:
        """Make async HTTP request to LLM API.

        Args:
            messages: Chat messages
            model: Model name

        Returns:
            Response dict from LLM
        """
        import httpx

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        }

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            return response.json()

    async def extract_claims_async(
        self,
        record: MedicalRecord,
        model: str = "gpt-4o-mini",
    ) -> list[ExtractedClaim]:
        """Extract claims from a single record asynchronously.

        Args:
            record: Medical record to extract from
            model: LLM model name

        Returns:
            List of extracted claims
        """
        messages = _build_claim_extraction_messages(record)

        try:
            response_data = await self._make_request(messages, model=model)
            raw_output = response_data["choices"][0]["message"]["content"]
            extraction_output = _parse_llm_output(raw_output)

            claims: list[ExtractedClaim] = []
            for i, claim_data in enumerate(extraction_output.claims):
                try:
                    claim_type_str = claim_data.get("claim_type", "OTHER")
                    try:
                        claim_type = ClaimType(claim_type_str)
                    except ValueError:
                        claim_type = ClaimType.OTHER

                    datetime_range = _parse_datetime_range(claim_data.get("datetime_range"))

                    claim = ExtractedClaim(
                        claim_id=f"{record.record_id}_claim_{i}_{uuid.uuid4().hex[:8]}",
                        record_id=record.record_id,
                        claim_type=claim_type,
                        subject=claim_data.get("subject", ""),
                        predicate=claim_data.get("predicate", ""),
                        details=claim_data.get("details", ""),
                        confidence=claim_data.get("confidence", 0.5),
                        datetime_range=datetime_range,
                    )
                    claims.append(claim)
                except Exception as e:
                    logger.warning(f"Failed to parse claim {i}: {e}, data: {claim_data}")
                    continue

            return claims

        except Exception as e:
            logger.error(f"Async LLM extraction failed for {record.record_id}: {e}")
            raise ValueError(f"Async LLM extraction failed: {e}")


async def _extract_single_async(
    record: MedicalRecord,
    llm_client: AsyncLLMClient,
    semaphore: asyncio.Semaphore,
    max_retries: int = 3,
) -> tuple[str, list[ExtractedClaim]]:
    """Extract claims with semaphore control and retry.

    Args:
        record: Medical record
        llm_client: Async LLM client
        semaphore: Semaphore for concurrency control
        max_retries: Max retry attempts

    Returns:
        Tuple of (record_id, claims)
    """
    content_hash = _get_content_hash(record)

    # Check cache first
    with _cache_lock:
        if content_hash in _claims_cache:
            logger.debug(f"Cache hit for record {record.record_id}")
            return record.record_id, _claims_cache[content_hash]

    for attempt in range(max_retries):
        try:
            async with semaphore:
                claims = await llm_client.extract_claims_async(record)

            # Update cache
            with _cache_lock:
                _claims_cache[content_hash] = claims

            return record.record_id, claims
        except Exception as e:
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt
                logger.warning(
                    f"Attempt {attempt + 1}/{max_retries} failed for "
                    f"{record.record_id}: {e}. Retrying in {wait_time}s..."
                )
                await asyncio.sleep(wait_time)
            else:
                logger.error(f"All {max_retries} attempts failed for {record.record_id}: {e}")

    return record.record_id, []


async def extract_claims_batch_async(
    records: list[MedicalRecord],
    api_key: str,
    base_url: Optional[str] = None,
    max_concurrency: int = 10,
    batch_size: int = 1,
    max_retries: int = 3,
    memory_threshold_mb: float = 500.0,
    progress_callback=None,
) -> dict[str, list[ExtractedClaim]]:
    """Extract claims asynchronously with concurrency control.

    Args:
        records: List of MedicalRecords to process
        api_key: OpenAI API key
        base_url: Optional base URL for API proxy
        max_concurrency: Maximum concurrent LLM calls
        batch_size: Number of records per LLM call (for token savings)
        max_retries: Maximum retry attempts per record
        memory_threshold_mb: Memory threshold for OOM prevention
        progress_callback: Optional callback(completed, failed, total) for progress

    Returns:
        Dict mapping record_id -> list of ExtractedClaim
    """
    if not records:
        return {}

    # Check for cached results
    results: dict[str, list[ExtractedClaim]] = {}
    remaining_records: list[MedicalRecord] = []

    for record in records:
        content_hash = _get_content_hash(record)
        with _cache_lock:
            if content_hash in _claims_cache:
                results[record.record_id] = _claims_cache[content_hash]
                continue
        remaining_records.append(record)

    if not remaining_records:
        logger.info("All records found in cache")
        return results

    logger.info(
        f"Starting async batch extraction: {len(remaining_records)} records to process "
        f"({len(results)} cached), max_concurrency={max_concurrency}, batch_size={batch_size}"
    )

    # Start memory monitor
    mem_monitor = MemoryMonitor(threshold_mb=memory_threshold_mb)
    mem_monitor.start()

    llm_client = AsyncLLMClient(api_key, base_url=base_url)
    semaphore = asyncio.Semaphore(max_concurrency)

    completed = len(results)
    failed = 0
    total = len(records)

    try:
        # Process in batches
        for batch_start in range(0, len(remaining_records), batch_size):
            batch = remaining_records[batch_start:batch_start + batch_size]

            # Create tasks for the batch
            tasks = [
                _extract_single_async(record, llm_client, semaphore, max_retries)
                for record in batch
            ]

            batch_results = await asyncio.gather(*tasks, return_exceptions=True)

            for result in batch_results:
                if isinstance(result, Exception):
                    logger.error(f"Task failed with exception: {result}")
                    failed += 1
                else:
                    record_id, claims = result
                    results[record_id] = claims
                    if claims:
                        completed += 1
                    else:
                        failed += 1

                # Check memory
                current_mb, exceeded = mem_monitor.check()
                if exceeded:
                    logger.warning(
                        f"Memory threshold ({memory_threshold_mb} MB) exceeded: "
                        f"current={current_mb:.1f} MB. Consider reducing batch size."
                    )

                if progress_callback:
                    progress_callback(completed, failed, total)

    finally:
        mem_stats = mem_monitor.stop()
        if mem_stats["peak_exceeded"]:
            logger.warning(
                f"Memory usage peaked at {mem_stats['peak_mb']:.1f} MB "
                f"(threshold: {memory_threshold_mb} MB)"
            )

    logger.info(
        f"Async batch extraction completed: {completed} succeeded, "
        f"{failed} failed out of {total} total. "
        f"Peak memory: {mem_stats['peak_mb']:.1f} MB"
    )

    return results


def extract_claims_batch_sync(
    records: list[MedicalRecord],
    llm_client,
    max_workers: int = 5,
    max_retries: int = 3,
    use_cache: bool = True,
    progress_callback=None,
) -> dict[str, list[ExtractedClaim]]:
    """Synchronous wrapper for batch extraction (ThreadPoolExecutor).

    This is the same as extract_claims_batch but exposed separately for benchmarking.

    Args:
        records: List of MedicalRecords to process
        llm_client: LLM client with chat completion interface
        max_workers: Maximum number of parallel workers
        max_retries: Maximum retry attempts per record
        use_cache: Whether to use claims cache for deduplication
        progress_callback: Optional callback for progress updates

    Returns:
        Dict mapping record_id -> list of ExtractedClaim
    """
    return extract_claims_batch(
        records,
        llm_client,
        max_workers=max_workers,
        max_retries=max_retries,
        use_cache=use_cache,
        progress_callback=progress_callback,
    )
