"""Complete analysis pipeline for medical record tension detection.

This module orchestrates the full analysis workflow:
1. Claim extraction from medical records
2. Candidate pair generation
3. Rule-based contradiction detection
4. LLM-based contradiction detection (for remaining pairs)
5. Report aggregation
"""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .contradiction_engine import (
    CONTRADICTION_RULES,
    aggregate_tension_report,
    detect_llm_contradictions,
    detect_rule_contradictions,
    generate_candidate_pairs,
    load_rules_from_yaml,
    load_tension_thresholds,
)
from .extractor import extract_claims_batch
from .models import (
    ContradictionPair,
    ExtractedClaim,
    MedicalRecord,
    TensionReport,
)

logger = logging.getLogger(__name__)


@dataclass
class AnalysisConfig:
    """Configuration for the analysis pipeline.

    Attributes:
        llm_client: LLM client instance for API calls
        llm_model: Model name to use (e.g., "gpt-4o-mini")
        llm_temperature: Temperature for LLM generation (0.0-1.0)
        max_workers: Maximum parallel workers for claim extraction
        rules_file: Path to custom contradiction rules YAML file (optional)
        thresholds_file: Path to tension thresholds YAML file (optional)
        time_window_hours: Time window for candidate pair generation
        llm_confidence_threshold: Minimum confidence for LLM contradiction detection
        enable_llm_detection: Whether to use LLM for remaining contradictions after rules
        progress_callback: Optional callback for progress updates
        timeout_seconds: Maximum time for the entire pipeline (0 = no limit)
    """

    llm_client: any = field(default=None)
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.1
    max_workers: int = 5
    rules_file: Optional[str | Path] = None
    thresholds_file: Optional[str | Path] = None
    time_window_hours: int = 72
    llm_confidence_threshold: float = 0.7
    enable_llm_detection: bool = True
    progress_callback: Optional[callable] = None
    timeout_seconds: float = 0.0


class PipelineStatus:
    """Track the current status of the analysis pipeline."""

    def __init__(self, patient_id: str, progress_callback: Optional[callable] = None):
        self.patient_id = patient_id
        self.current_step: str = "initializing"
        self.records_processed: int = 0
        self.total_records: int = 0
        self.claims_extracted: int = 0
        self.candidate_pairs: int = 0
        self.rule_contradictions: int = 0
        self.llm_contradictions: int = 0
        self.start_time: float = time.time()
        self.step_start_time: float = time.time()
        self.error: Optional[str] = None
        self.progress_callback: Optional[callable] = progress_callback

    def set_step(self, step: str) -> None:
        """Update the current pipeline step."""
        elapsed = time.time() - self.step_start_time
        logger.info(f"[{self.patient_id}] Step '{self.current_step}' completed in {elapsed:.2f}s")
        self.current_step = step
        self.step_start_time = time.time()
        logger.info(f"[{self.patient_id}] Starting step: {step}")
        if self.progress_callback:
            self.progress_callback(self)

    def get_elapsed_time(self) -> float:
        """Get total elapsed time since pipeline start."""
        return time.time() - self.start_time

    def to_dict(self) -> dict:
        """Convert status to dictionary for reporting."""
        return {
            "patient_id": self.patient_id,
            "current_step": self.current_step,
            "records_processed": self.records_processed,
            "total_records": self.total_records,
            "claims_extracted": self.claims_extracted,
            "candidate_pairs": self.candidate_pairs,
            "rule_contradictions": self.rule_contradictions,
            "llm_contradictions": self.llm_contradictions,
            "total_contradictions": self.rule_contradictions + self.llm_contradictions,
            "elapsed_seconds": round(self.get_elapsed_time(), 2),
        }


def run_analysis_pipeline(
    patient_id: str,
    records: list[MedicalRecord],
    config: AnalysisConfig,
) -> TensionReport:
    """Run the complete analysis pipeline for a patient.

    Pipeline steps:
        1. Claim extraction from medical records
        2. Candidate pair generation
        3. Rule-based contradiction detection
        4. LLM-based contradiction detection (for remaining pairs)
        5. Report aggregation

    Args:
        patient_id: Patient identifier
        records: List of MedicalRecord objects to analyze
        config: AnalysisConfig with pipeline settings

    Returns:
        TensionReport with aggregated analysis results

    Raises:
        ValueError: If no records provided or LLM client not available when needed
        TimeoutError: If pipeline exceeds timeout_seconds
    """
    status = PipelineStatus(patient_id, progress_callback=config.progress_callback)

    # Handle edge case: no records
    if not records:
        logger.warning(f"[{patient_id}] No records provided, returning empty report")
        return TensionReport(
            patient_id=patient_id,
            total_records=0,
            total_claims=0,
            contradiction_pairs=[],
            tension_score=0.0,
        )

    status.total_records = len(records)

    # Step 1: Claim extraction
    status.set_step("claim_extraction")
    logger.info(f"[{patient_id}] Starting claim extraction for {len(records)} records")

    try:
        claims_dict = extract_claims_batch(
            records,
            config.llm_client,
            max_workers=config.max_workers,
            progress_callback=None,
        )
    except Exception as e:
        logger.error(f"[{patient_id}] Claim extraction failed: {e}")
        status.error = str(e)
        # Return empty report on complete failure
        return TensionReport(
            patient_id=patient_id,
            total_records=len(records),
            total_claims=0,
            contradiction_pairs=[],
            tension_score=0.0,
        )

    # Flatten claims from dict to list
    all_claims: list[ExtractedClaim] = []
    for record_claims in claims_dict.values():
        all_claims.extend(record_claims)

    status.claims_extracted = len(all_claims)
    status.records_processed = len(records)
    logger.info(f"[{patient_id}] Extracted {len(all_claims)} claims from {len(records)} records")

    if status.progress_callback:
        status.progress_callback(status)

    # Handle edge case: no claims extracted
    if not all_claims:
        logger.warning(f"[{patient_id}] No claims extracted, returning empty report")
        return aggregate_tension_report(patient_id, records, all_claims, [])

    # Step 2: Candidate pair generation
    status.set_step("candidate_pair_generation")
    logger.info(f"[{patient_id}] Generating candidate pairs from {len(all_claims)} claims")

    try:
        rules = CONTRADICTION_RULES
        if config.rules_file:
            rules = load_rules_from_yaml(config.rules_file)

        candidate_pairs = generate_candidate_pairs(
            all_claims,
            time_window_hours=config.time_window_hours,
        )
    except Exception as e:
        logger.error(f"[{patient_id}] Candidate pair generation failed: {e}")
        status.error = str(e)
        # Fall back to empty pairs list
        candidate_pairs = []

    status.candidate_pairs = len(candidate_pairs)
    logger.info(f"[{patient_id}] Generated {len(candidate_pairs)} candidate pairs")

    if status.progress_callback:
        status.progress_callback(status)

    # Step 3: Rule-based contradiction detection
    status.set_step("rule_detection")
    logger.info(f"[{patient_id}] Starting rule-based contradiction detection")

    rule_contradictions: list[ContradictionPair] = []
    pairs_for_llm: list[tuple[ExtractedClaim, ExtractedClaim]] = []

    for pair in candidate_pairs:
        try:
            contradictions = detect_rule_contradictions(pair, rules)
            if contradictions:
                rule_contradictions.extend(contradictions)
                status.rule_contradictions += len(contradictions)
            else:
                # No rule match, send to LLM detection if enabled
                if config.enable_llm_detection:
                    pairs_for_llm.append(pair)
        except Exception as e:
            logger.warning(f"[{patient_id}] Rule detection failed for pair: {e}")
            continue

    logger.info(
        f"[{patient_id}] Rule detection: {len(rule_contradictions)} contradictions, "
        f"{len(pairs_for_llm)} pairs sent to LLM"
    )

    if status.progress_callback:
        status.progress_callback(status)

    # Step 4: LLM-based contradiction detection
    llm_contradictions: list[ContradictionPair] = []

    if config.enable_llm_detection and config.llm_client and pairs_for_llm:
        status.set_step("llm_detection")
        logger.info(f"[{patient_id}] Starting LLM contradiction detection for {len(pairs_for_llm)} pairs")

        for i, pair in enumerate(pairs_for_llm):
            # Check timeout
            if config.timeout_seconds > 0 and status.get_elapsed_time() > config.timeout_seconds:
                logger.warning(
                    f"[{patient_id}] Pipeline timeout ({config.timeout_seconds}s) reached, "
                    f"skipping remaining {len(pairs_for_llm) - i} LLM detections"
                )
                break

            try:
                contradiction = detect_llm_contradictions(
                    pair,
                    config.llm_client,
                    confidence_threshold=config.llm_confidence_threshold,
                )
                if contradiction:
                    llm_contradictions.append(contradiction)
                    status.llm_contradictions += 1

                # Log progress every 10 pairs
                if (i + 1) % 10 == 0:
                    logger.info(
                        f"[{patient_id}] LLM detection progress: {i + 1}/{len(pairs_for_llm)} pairs processed, "
                        f"{status.llm_contradictions} contradictions found"
                    )

                if status.progress_callback:
                    status.progress_callback(status)

            except Exception as e:
                logger.warning(f"[{patient_id}] LLM detection failed for pair: {e}")
                continue

        logger.info(
            f"[{patient_id}] LLM detection completed: {len(llm_contradictions)} contradictions"
        )
    elif not config.llm_client and pairs_for_llm:
        logger.warning(
            f"[{patient_id}] LLM client not provided, skipping LLM detection for {len(pairs_for_llm)} pairs"
        )

    if status.progress_callback:
        status.progress_callback(status)

    # Step 5: Report aggregation
    status.set_step("report_aggregation")
    logger.info(f"[{patient_id}] Aggregating final tension report")

    all_contradictions = rule_contradictions + llm_contradictions

    report = aggregate_tension_report(
        patient_id=patient_id,
        records=records,
        claims=all_claims,
        contradiction_pairs=all_contradictions,
    )

    total_time = status.get_elapsed_time()
    logger.info(
        f"[{patient_id}] Pipeline completed in {total_time:.2f}s - "
        f"Tension score: {report.tension_score:.2f}, "
        f"Total contradictions: {len(all_contradictions)} "
        f"(rule: {len(rule_contradictions)}, llm: {len(llm_contradictions)})"
    )

    status.set_step("completed")
    return report


def get_tension_label(score: float, thresholds_file: Optional[str | Path] = None) -> tuple[str, str]:
    """Get the tension label and description for a given score.

    Args:
        score: The tension score
        thresholds_file: Optional path to thresholds YAML file

    Returns:
        Tuple of (label, description)
    """
    # Try to use config system first
    try:
        if thresholds_file:
            thresholds_data = load_tension_thresholds(thresholds_file)
        else:
            from .config import get_config
            cfg = get_config()
            thresholds_data = cfg._raw_thresholds

        if thresholds_data and "thresholds" in thresholds_data:
            thresholds = thresholds_data["thresholds"]
            for level in ["low", "medium", "high", "critical"]:
                if level in thresholds and score < thresholds[level].get("max_score", float("inf")):
                    return thresholds[level].get("label", level), thresholds[level].get("description", "")
    except Exception as e:
        logger.warning(f"Failed to load thresholds via config: {e}")

    # Fallback to hardcoded defaults
    if score < 3.0:
        return "低张力", "病历基本一致"
    elif score < 6.0:
        return "中张力", "存在一定矛盾"
    elif score < 10.0:
        return "高张力", "需要重点审查"
    else:
        return "极高张力", "需要立即审查"
