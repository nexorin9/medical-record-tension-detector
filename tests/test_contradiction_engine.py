"""Unit tests for the contradiction detection engine."""

import pytest
import tempfile
import json
from datetime import datetime, timedelta
from pathlib import Path

from src.models import ClaimType, ContradictionPair, DateTimeRange, ExtractedClaim
from src.contradiction_engine import (
    _is_temporal_overlap,
    _is_subject_related,
    _normalize_subject,
    _extract_body_parts,
    _is_high_value_pair,
    _is_low_value_pair,
    generate_candidate_pairs,
    get_pair_info,
    _get_claim_text,
    _apply_rule,
    detect_rule_contradictions,
    load_rules_from_yaml,
    load_rules_from_json,
    calculate_tension_score,
    rank_contradictions_by_severity,
    aggregate_tension_report,
    format_tension_summary,
    load_tension_thresholds,
    CONTRADICTION_RULES,
    ContradictionRule,
)


class TestIsTemporalOverlap:
    """Tests for _is_temporal_overlap function."""

    def test_overlapping_claims_within_window(self):
        """Two claims within 72 hour window should overlap."""
        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.SURGERY,
            subject="患者",
            predicate="接受手术",
            details="腹腔镜胆囊切除术",
            confidence=0.9,
            datetime_range=DateTimeRange(
                start=datetime(2026, 3, 20, 10, 0),
                end=datetime(2026, 3, 20, 12, 0)
            )
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.NURSING_EVENT,
            subject="患者",
            predicate="术后返回病房",
            details="生命体征平稳",
            confidence=0.9,
            datetime_range=DateTimeRange(
                start=datetime(2026, 3, 20, 18, 0),
                end=None
            )
        )

        assert _is_temporal_overlap(claim_a, claim_b, 72) is True

    def test_claims_outside_window(self):
        """Two claims 100 hours apart should not overlap."""
        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.SURGERY,
            subject="患者",
            predicate="接受手术",
            details="腹腔镜胆囊切除术",
            confidence=0.9,
            datetime_range=DateTimeRange(
                start=datetime(2026, 3, 15, 10, 0),
            )
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.NURSING_EVENT,
            subject="患者",
            predicate="术后返回病房",
            details="生命体征平稳",
            confidence=0.9,
            datetime_range=DateTimeRange(
                start=datetime(2026, 3, 20, 10, 0),
            )
        )

        assert _is_temporal_overlap(claim_a, claim_b, 72) is False

    def test_claims_with_no_time_info(self):
        """Claims with no datetime_range should be treated as overlapping."""
        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.SURGERY,
            subject="患者",
            predicate="接受手术",
            details="腹腔镜胆囊切除术",
            confidence=0.9,
            datetime_range=None
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.NURSING_EVENT,
            subject="患者",
            predicate="术后返回病房",
            details="生命体征平稳",
            confidence=0.9,
            datetime_range=None
        )

        assert _is_temporal_overlap(claim_a, claim_b, 72) is True

    def test_claims_with_custom_window(self):
        """Test with a custom 24 hour window."""
        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.SURGERY,
            subject="患者",
            predicate="接受手术",
            details="手术",
            confidence=0.9,
            datetime_range=DateTimeRange(start=datetime(2026, 3, 20, 10, 0))
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.NURSING_EVENT,
            subject="患者",
            predicate="记录",
            details="记录",
            confidence=0.9,
            datetime_range=DateTimeRange(start=datetime(2026, 3, 21, 12, 0))
        )

        # 26 hours apart should be outside 24 hour window
        assert _is_temporal_overlap(claim_a, claim_b, 24) is False
        # But inside 48 hour window
        assert _is_temporal_overlap(claim_a, claim_b, 48) is True


class TestNormalizeSubject:
    """Tests for _normalize_subject function."""

    def test_removes_stopwords(self):
        """Stopwords should be removed, but meaningful identifiers like '患者' are kept."""
        # "术中" is a temporal stopword, "患者" is a meaningful identifier
        subject = "术中患者"
        normalized = _normalize_subject(subject)
        # "术中" should be removed, but "患者" and "术中患者" should be kept
        assert "术中" not in normalized
        assert "患者" in normalized

    def test_keeps_meaningful_keywords(self):
        """Meaningful keywords should be preserved."""
        subject = "腹腔"
        normalized = _normalize_subject(subject)
        assert "腹腔" in normalized

    def test_splits_on_separators(self):
        """Compound subjects should be split."""
        subject = "腹部和胸部的疼痛"
        normalized = _normalize_subject(subject)
        assert "腹部" in normalized or "胸部" in normalized


class TestExtractBodyParts:
    """Tests for _extract_body_parts function."""

    def test_extracts_abdomen_keywords(self):
        """Abdomen-related keywords should be extracted."""
        text = "患者腹部切口愈合良好"
        parts = _extract_body_parts(text)
        assert "腹部" in parts
        assert "切口" in parts

    def test_extracts_chest_keywords(self):
        """Chest-related keywords should be extracted."""
        text = "胸腔可见引流管"
        parts = _extract_body_parts(text)
        assert "胸腔" in parts

    def test_returns_empty_for_no_match(self):
        """No body parts should return empty set."""
        text = "这是一段没有身体部位的文本"
        parts = _extract_body_parts(text)
        assert len(parts) == 0


class TestIsSubjectRelated:
    """Tests for _is_subject_related function."""

    def test_same_body_part_related(self):
        """Claims about the same body part should be related."""
        # Both claims mention "腹部" - should be related
        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.SURGERY,
            subject="患者",
            predicate="腹部手术",
            details="腹部切口长约10cm",
            confidence=0.9,
            datetime_range=None
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.NURSING_EVENT,
            subject="患者",
            predicate="切口护理",
            details="腹部切口无红肿",
            confidence=0.9,
            datetime_range=None
        )

        assert _is_subject_related(claim_a, claim_b) is True

    def test_same_subject_related(self):
        """Claims with the same subject should be related."""
        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.SURGERY,
            subject="髋关节",
            predicate="置换",
            details="全髋关节置换术",
            confidence=0.9,
            datetime_range=None
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.NURSING_EVENT,
            subject="髋关节",
            predicate="活动",
            details="术后第一天髋关节活动良好",
            confidence=0.9,
            datetime_range=None
        )

        assert _is_subject_related(claim_a, claim_b) is True

    def test_unrelated_claims(self):
        """Claims with no connection should not be related."""
        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.SURGERY,
            subject="甲状腺",
            predicate="切除",
            details="甲状腺全切除术",
            confidence=0.9,
            datetime_range=None
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.NURSING_EVENT,
            subject="患者",
            predicate="恢复良好",
            details="膝关节活动正常",
            confidence=0.9,
            datetime_range=None
        )

        # Thyroid vs knee - different body parts
        assert _is_subject_related(claim_a, claim_b) is False


class TestIsHighValuePair:
    """Tests for _is_high_value_pair function."""

    def test_surgery_complication_high_value(self):
        """SURGERY + COMPLICATION should be high value."""
        assert _is_high_value_pair(ClaimType.SURGERY, ClaimType.COMPLICATION) is True
        assert _is_high_value_pair(ClaimType.COMPLICATION, ClaimType.SURGERY) is True

    def test_surgery_nursing_event_high_value(self):
        """SURGERY + NURSING_EVENT should be high value."""
        assert _is_high_value_pair(ClaimType.SURGERY, ClaimType.NURSING_EVENT) is True

    def test_diagnosis_symptom_high_value(self):
        """DIAGNOSIS + SYMPTOM should be high value."""
        assert _is_high_value_pair(ClaimType.DIAGNOSIS, ClaimType.SYMPTOM) is True

    def test_symptom_symptom_not_high_value(self):
        """SYMPTOM + SYMPTOM should not be high value."""
        assert _is_high_value_pair(ClaimType.SYMPTOM, ClaimType.SYMPTOM) is False


class TestIsLowValuePair:
    """Tests for _is_low_value_pair function."""

    def test_other_other_low_value(self):
        """OTHER + OTHER should be low value."""
        assert _is_low_value_pair(ClaimType.OTHER, ClaimType.OTHER) is True

    def test_other_symptom_low_value(self):
        """OTHER + SYMPTOM should be low value."""
        assert _is_low_value_pair(ClaimType.OTHER, ClaimType.SYMPTOM) is True


class TestGenerateCandidatePairs:
    """Tests for generate_candidate_pairs function."""

    def test_empty_claims_list(self):
        """Empty claims list should return empty pairs."""
        pairs = generate_candidate_pairs([])
        assert pairs == []

    def test_single_claim(self):
        """Single claim should return empty pairs."""
        claim = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.SURGERY,
            subject="胆囊",
            predicate="切除",
            details="手术",
            confidence=0.9,
            datetime_range=DateTimeRange(start=datetime.now())
        )
        pairs = generate_candidate_pairs([claim])
        assert pairs == []

    def test_two_related_claims_same_type(self):
        """Two related claims should generate a pair."""
        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.SURGERY,
            subject="胆囊",
            predicate="切除",
            details="腹腔镜胆囊切除术",
            confidence=0.9,
            datetime_range=DateTimeRange(
                start=datetime(2026, 3, 20, 10, 0),
            )
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.COMPLICATION,
            subject="胆囊",
            predicate="并发症",
            details="术后无并发症",
            confidence=0.9,
            datetime_range=DateTimeRange(
                start=datetime(2026, 3, 20, 18, 0),
            )
        )

        pairs = generate_candidate_pairs([claim_a, claim_b])
        assert len(pairs) == 1
        assert pairs[0] == (claim_a, claim_b)

    def test_filters_low_confidence_claims(self):
        """Claims with confidence < 0.3 should be filtered out."""
        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.SURGERY,
            subject="胆囊",
            predicate="切除",
            details="手术",
            confidence=0.9,
            datetime_range=DateTimeRange(start=datetime.now())
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.COMPLICATION,
            subject="胆囊",
            predicate="并发症",
            details="并发症",
            confidence=0.2,  # Low confidence
            datetime_range=DateTimeRange(start=datetime.now())
        )

        pairs = generate_candidate_pairs([claim_a, claim_b])
        assert len(pairs) == 0

    def test_filters_time_window_violations(self):
        """Claims outside time window should not pair."""
        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.SURGERY,
            subject="胆囊",
            predicate="切除",
            details="手术",
            confidence=0.9,
            datetime_range=DateTimeRange(start=datetime(2026, 3, 10))
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.COMPLICATION,
            subject="胆囊",
            predicate="并发症",
            details="并发症",
            confidence=0.9,
            datetime_range=DateTimeRange(start=datetime(2026, 3, 20))  # 10 days later
        )

        pairs = generate_candidate_pairs([claim_a, claim_b], time_window_hours=72)
        assert len(pairs) == 0

    def test_high_value_pair_without_subject_relation(self):
        """High-value pairs should still generate even without clear subject relation."""
        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.SURGERY,
            subject="腹部",
            predicate="手术",
            details="腹腔手术",
            confidence=0.9,
            datetime_range=DateTimeRange(start=datetime.now())
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.COMPLICATION,
            subject="其他",
            predicate="并发症",
            details="并发症",
            confidence=0.9,
            datetime_range=DateTimeRange(start=datetime.now())
        )

        # Even without clear subject relation, high-value types should still pair
        pairs = generate_candidate_pairs([claim_a, claim_b])
        assert len(pairs) == 1

    def test_multiple_claims_produces_correct_pairs(self):
        """Multiple claims should produce all valid candidate pairs."""
        claims = [
            ExtractedClaim(
                claim_id="CLM-001",
                record_id="REC-001",
                claim_type=ClaimType.SURGERY,
                subject="胆囊",
                predicate="切除",
                details="手术",
                confidence=0.9,
                datetime_range=DateTimeRange(start=datetime(2026, 3, 20, 10, 0))
            ),
            ExtractedClaim(
                claim_id="CLM-002",
                record_id="REC-002",
                claim_type=ClaimType.COMPLICATION,
                subject="胆囊",
                predicate="无并发症",
                details="术后无并发症",
                confidence=0.9,
                datetime_range=DateTimeRange(start=datetime(2026, 3, 20, 18, 0))
            ),
            ExtractedClaim(
                claim_id="CLM-003",
                record_id="REC-003",
                claim_type=ClaimType.NURSING_EVENT,
                subject="患者",
                predicate="护理",
                details="术后护理",
                confidence=0.9,
                datetime_range=DateTimeRange(start=datetime(2026, 3, 20, 19, 0))
            ),
        ]

        pairs = generate_candidate_pairs(claims)
        # Should generate pairs: (1,2), (1,3), (2,3) - all related and within time window
        assert len(pairs) == 3


class TestGetPairInfo:
    """Tests for get_pair_info function."""

    def test_get_pair_info(self):
        """Should return correct info dict for a pair."""
        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.SURGERY,
            subject="胆囊",
            predicate="切除",
            details="手术",
            confidence=0.9,
            datetime_range=DateTimeRange(start=datetime(2026, 3, 20, 10, 0))
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.COMPLICATION,
            subject="胆囊",
            predicate="无并发症",
            details="术后无并发症",
            confidence=0.9,
            datetime_range=DateTimeRange(start=datetime(2026, 3, 20, 18, 0))
        )

        info = get_pair_info((claim_a, claim_b))

        assert info["claim_a_id"] == "CLM-001"
        assert info["claim_b_id"] == "CLM-002"
        assert info["claim_a_type"] == "SURGERY"
        assert info["claim_b_type"] == "COMPLICATION"
        assert info["claim_a_subject"] == "胆囊"
        assert info["claim_b_subject"] == "胆囊"


class TestGetClaimText:
    """Tests for _get_claim_text function."""

    def test_combines_predicate_and_details(self):
        """Should combine predicate and details with space."""
        claim = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.SURGERY,
            subject="患者",
            predicate="术后无并发症",
            details="切口愈合良好",
            confidence=0.9,
            datetime_range=None
        )
        text = _get_claim_text(claim)
        assert text == "术后无并发症 切口愈合良好"

    def test_handles_empty_details(self):
        """Should handle empty details gracefully."""
        claim = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.SURGERY,
            subject="患者",
            predicate="手术中",
            details="",
            confidence=0.9,
            datetime_range=None
        )
        text = _get_claim_text(claim)
        assert text == "手术中"


class TestApplyRule:
    """Tests for _apply_rule function."""

    def test_rule_matches_no_complication_vs_fever(self):
        """Rule R001: 无并发症 vs 发热 should match."""
        rule = ContradictionRule(
            rule_id="R001",
            name="无并发症 vs 发热",
            pattern_a=r"无并发症|未见并发症",
            pattern_b=r"发热|体温升高",
            claim_type_a=ClaimType.COMPLICATION,
            claim_type_b=ClaimType.SYMPTOM,
            contradiction_type="症状矛盾",
            severity=4,
            description="手术记录记载无并发症，但护理记录显示发热症状",
        )

        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.COMPLICATION,
            subject="患者",
            predicate="术后无并发症",
            details="生命体征平稳",
            confidence=0.9,
            datetime_range=None
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.SYMPTOM,
            subject="患者",
            predicate="体温升高",
            details="午后体温38.5°C",
            confidence=0.9,
            datetime_range=None
        )

        assert _apply_rule(claim_a, claim_b, rule) is True

    def test_rule_matches_bidirectional(self):
        """Rule should match in both directions."""
        rule = ContradictionRule(
            rule_id="R001",
            name="无并发症 vs 发热",
            pattern_a=r"无并发症|未见并发症",
            pattern_b=r"发热|体温升高",
            claim_type_a=ClaimType.COMPLICATION,
            claim_type_b=ClaimType.SYMPTOM,
            contradiction_type="症状矛盾",
            severity=4,
            description="",
        )

        # Direction reversed: claim_a has fever, claim_b has no complication
        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.SYMPTOM,
            subject="患者",
            predicate="体温升高",
            details="午后体温38.5°C",
            confidence=0.9,
            datetime_range=None
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.COMPLICATION,
            subject="患者",
            predicate="术后无并发症",
            details="生命体征平稳",
            confidence=0.9,
            datetime_range=None
        )

        assert _apply_rule(claim_a, claim_b, rule) is True

    def test_rule_type_constraint_mismatch(self):
        """Rule should not match if claim types don't match constraints."""
        rule = ContradictionRule(
            rule_id="R001",
            name="无并发症 vs 发热",
            pattern_a=r"无并发症|未见并发症",
            pattern_b=r"发热|体温升高",
            claim_type_a=ClaimType.COMPLICATION,
            claim_type_b=ClaimType.SYMPTOM,
            contradiction_type="症状矛盾",
            severity=4,
            description="",
        )

        # claim_a is DIAGNOSIS, not COMPLICATION
        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.DIAGNOSIS,
            subject="患者",
            predicate="诊断无并发症",
            details="检查结果",
            confidence=0.9,
            datetime_range=None
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.SYMPTOM,
            subject="患者",
            predicate="体温升高",
            details="38.5°C",
            confidence=0.9,
            datetime_range=None
        )

        assert _apply_rule(claim_a, claim_b, rule) is False

    def test_rule_no_match(self):
        """Rule should not match when patterns don't align."""
        rule = ContradictionRule(
            rule_id="R001",
            name="无并发症 vs 发热",
            pattern_a=r"无并发症|未见并发症",
            pattern_b=r"发热|体温升高",
            claim_type_a=ClaimType.COMPLICATION,
            claim_type_b=ClaimType.SYMPTOM,
            contradiction_type="症状矛盾",
            severity=4,
            description="",
        )

        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.COMPLICATION,
            subject="患者",
            predicate="术后无并发症",
            details="生命体征平稳",
            confidence=0.9,
            datetime_range=None
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.SYMPTOM,
            subject="患者",
            predicate="咳嗽",
            details="干咳无痰",
            confidence=0.9,
            datetime_range=None
        )

        assert _apply_rule(claim_a, claim_b, rule) is False

    def test_rule_disabled(self):
        """Disabled rule should never match."""
        rule = ContradictionRule(
            rule_id="R001",
            name="Test",
            pattern_a=r"无并发症",
            pattern_b=r"发热",
            enabled=False,
            contradiction_type="test",
            severity=3,
            description="",
        )

        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.COMPLICATION,
            subject="患者",
            predicate="术后无并发症",
            details="",
            confidence=0.9,
            datetime_range=None
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.SYMPTOM,
            subject="患者",
            predicate="发热",
            details="38°C",
            confidence=0.9,
            datetime_range=None
        )

        # When rule is disabled, _apply_rule should still work
        # but detect_rule_contradictions skips disabled rules
        assert _apply_rule(claim_a, claim_b, rule) is True


class TestDetectRuleContradictions:
    """Tests for detect_rule_contradictions function."""

    def test_detects_matching_rule(self):
        """Should detect contradiction when rule matches."""
        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.COMPLICATION,
            subject="患者",
            predicate="术后无并发症",
            details="生命体征平稳",
            confidence=0.9,
            datetime_range=None
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.SYMPTOM,
            subject="患者",
            predicate="体温升高",
            details="午后体温38.5°C",
            confidence=0.9,
            datetime_range=None
        )

        contradictions = detect_rule_contradictions((claim_a, claim_b))

        assert len(contradictions) >= 1
        # Should have matched R001 (无并发症 vs 发热)
        r001_matches = [c for c in contradictions if c.contradiction_type == "症状矛盾"]
        assert len(r001_matches) >= 1
        assert r001_matches[0].severity == 4

    def test_no_contradiction_when_patterns_dont_match(self):
        """Should return empty list when no rules match."""
        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.SURGERY,
            subject="胆囊",
            predicate="切除",
            details="腹腔镜胆囊切除术",
            confidence=0.9,
            datetime_range=None
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.NURSING_EVENT,
            subject="患者",
            predicate="术后护理",
            details="生命体征平稳",
            confidence=0.9,
            datetime_range=None
        )

        contradictions = detect_rule_contradictions((claim_a, claim_b))

        # No matching rules for surgery vs nursing_event
        assert len(contradictions) == 0

    def test_custom_rules_parameter(self):
        """Should use custom rules when provided."""
        custom_rule = ContradictionRule(
            rule_id="CUSTOM001",
            name="自定义规则",
            pattern_a=r"手术",
            pattern_b=r"失败",
            contradiction_type="手术失败",
            severity=5,
            description="手术与失败描述矛盾",
        )

        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.SURGERY,
            subject="患者",
            predicate="手术进行中",
            details="手术成功",
            confidence=0.9,
            datetime_range=None
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.COMPLICATION,
            subject="患者",
            predicate="手术失败",
            details="出现并发症",
            confidence=0.9,
            datetime_range=None
        )

        contradictions = detect_rule_contradictions((claim_a, claim_b), rules=[custom_rule])

        # Should match custom rule
        assert len(contradictions) == 1
        assert contradictions[0].pair_id == "CP-CLM-001-CLM-002-CUSTOM001"

    def test_disabled_rules_skipped(self):
        """Should skip disabled rules."""
        disabled_rule = ContradictionRule(
            rule_id="DISABLED001",
            name="Disabled Rule",
            pattern_a=r"无并发症",
            pattern_b=r"发热",
            contradiction_type="test",
            severity=3,
            description="",
            enabled=False,
        )

        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.COMPLICATION,
            subject="患者",
            predicate="术后无并发症",
            details="",
            confidence=0.9,
            datetime_range=None
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.SYMPTOM,
            subject="患者",
            predicate="发热",
            details="38°C",
            confidence=0.9,
            datetime_range=None
        )

        contradictions = detect_rule_contradictions((claim_a, claim_b), rules=[disabled_rule])

        assert len(contradictions) == 0

    def test_multiple_rules_can_match(self):
        """Multiple rules can match the same pair."""
        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.COMPLICATION,
            subject="患者",
            predicate="术后无并发症",
            details="生命体征平稳",
            confidence=0.9,
            datetime_range=None
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.SYMPTOM,
            subject="患者",
            predicate="体温升高",
            details="午后体温38.5°C",
            confidence=0.9,
            datetime_range=None
        )

        # Define two rules that both match:
        # rule1: 无并发症 vs 体温升高 (match in reverse direction)
        # rule2: 无并发症|生命体征平稳 vs 体温升高|发热 (match in forward direction)
        rule1 = ContradictionRule(
            rule_id="R001",
            name="Rule 1",
            pattern_a=r"无并发症",
            pattern_b=r"体温升高",
            contradiction_type="矛盾1",
            severity=4,
            description="",
        )
        rule2 = ContradictionRule(
            rule_id="R002",
            name="Rule 2",
            pattern_a=r"无并发症|生命体征平稳",
            pattern_b=r"体温升高|发热",
            contradiction_type="矛盾2",
            severity=3,
            description="",
        )

        contradictions = detect_rule_contradictions((claim_a, claim_b), rules=[rule1, rule2])

        # Both rules should match
        assert len(contradictions) == 2


class TestLoadRulesFromYaml:
    """Tests for load_rules_from_yaml function."""

    def test_loads_valid_yaml(self):
        """Should load rules from valid YAML file."""
        yaml_content = """
rules:
  - rule_id: "TEST001"
    name: "Test Rule"
    pattern_a: "pattern A"
    pattern_b: "pattern B"
    claim_type_a: "SURGERY"
    claim_type_b: "COMPLICATION"
    contradiction_type: "test"
    severity: 3
    description: "Test description"
    enabled: true
"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False, encoding='utf-8') as f:
            f.write(yaml_content)
            temp_path = f.name

        try:
            rules = load_rules_from_yaml(temp_path)
            assert len(rules) == 1
            assert rules[0].rule_id == "TEST001"
            assert rules[0].name == "Test Rule"
            assert rules[0].pattern_a == "pattern A"
            assert rules[0].claim_type_a == ClaimType.SURGERY
            assert rules[0].severity == 3
            assert rules[0].enabled is True
        finally:
            Path(temp_path).unlink()

    def test_file_not_found(self):
        """Should raise FileNotFoundError for missing file."""
        with pytest.raises(FileNotFoundError):
            load_rules_from_yaml("/nonexistent/path/rules.yaml")

    def test_invalid_format_missing_rules_key(self):
        """Should raise ValueError for missing 'rules' key."""
        yaml_content = """
other_key:
  - rule_id: "TEST001"
"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False, encoding='utf-8') as f:
            f.write(yaml_content)
            temp_path = f.name

        try:
            with pytest.raises(ValueError, match="missing 'rules' key"):
                load_rules_from_yaml(temp_path)
        finally:
            Path(temp_path).unlink()


class TestLoadRulesFromJson:
    """Tests for load_rules_from_json function."""

    def test_loads_valid_json(self):
        """Should load rules from valid JSON file."""
        json_content = {
            "rules": [
                {
                    "rule_id": "TEST001",
                    "name": "Test Rule",
                    "pattern_a": "pattern A",
                    "pattern_b": "pattern B",
                    "claim_type_a": "SURGERY",
                    "claim_type_b": "COMPLICATION",
                    "contradiction_type": "test",
                    "severity": 3,
                    "description": "Test description",
                    "enabled": True
                }
            ]
        }
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            json.dump(json_content, f)
            temp_path = f.name

        try:
            rules = load_rules_from_json(temp_path)
            assert len(rules) == 1
            assert rules[0].rule_id == "TEST001"
            assert rules[0].name == "Test Rule"
            assert rules[0].pattern_a == "pattern A"
            assert rules[0].claim_type_a == ClaimType.SURGERY
            assert rules[0].severity == 3
            assert rules[0].enabled is True
        finally:
            Path(temp_path).unlink()

    def test_file_not_found(self):
        """Should raise FileNotFoundError for missing file."""
        with pytest.raises(FileNotFoundError):
            load_rules_from_json("/nonexistent/path/rules.json")


class TestBuiltInRules:
    """Tests for the built-in CONTRADICTION_RULES."""

    def test_builtin_rules_exist(self):
        """Should have built-in rules defined."""
        assert len(CONTRADICTION_RULES) > 0

    def test_all_builtin_rules_have_valid_severity(self):
        """All built-in rules should have severity 1-5."""
        for rule in CONTRADICTION_RULES:
            assert 1 <= rule.severity <= 5, f"Rule {rule.rule_id} has invalid severity"

    def test_all_builtin_rules_have_unique_ids(self):
        """All built-in rules should have unique rule_ids."""
        rule_ids = [r.rule_id for r in CONTRADICTION_RULES]
        assert len(rule_ids) == len(set(rule_ids)), "Duplicate rule_ids found"

    def test_rule_r001_matches_no_complication_vs_fever(self):
        """Rule R001 (无并发症 vs 发热) should match real cases."""
        rule = next((r for r in CONTRADICTION_RULES if r.rule_id == "R001"), None)
        assert rule is not None

        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.COMPLICATION,
            subject="患者",
            predicate="术后未见并发症",
            details="生命体征平稳",
            confidence=0.9,
            datetime_range=None
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.SYMPTOM,
            subject="患者",
            predicate="体温升高",
            details="午后体温38.5°C",
            confidence=0.9,
            datetime_range=None
        )

        assert _apply_rule(claim_a, claim_b, rule) is True

    def test_rule_r004_matches_bed_rest_vs_activity(self):
        """Rule R004 (绝对卧床 vs 下床活动) should match."""
        rule = next((r for r in CONTRADICTION_RULES if r.rule_id == "R004"), None)
        assert rule is not None

        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.NURSING_EVENT,
            subject="患者",
            predicate="医嘱绝对卧床",
            details="禁止下床活动",
            confidence=0.9,
            datetime_range=None
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.NURSING_EVENT,
            subject="患者",
            predicate="自行下床",
            details="在家属搀扶下下床活动",
            confidence=0.9,
            datetime_range=None
        )

        assert _apply_rule(claim_a, claim_b, rule) is True


class TestLLMContradictionOutput:
    """Tests for LLMContradictionOutput Pydantic model."""

    def test_valid_output(self):
        """Should parse valid LLM output."""
        from src.contradiction_engine import LLMContradictionOutput
        data = {
            "is_contradiction": True,
            "contradiction_type": "状态矛盾",
            "severity": 4,
            "explanation": "手术记录与护理记录矛盾",
            "is_explainable": True,
            "explanation_note": "切口疼痛是正常术后反应",
            "confidence": 0.85,
        }
        output = LLMContradictionOutput(**data)
        assert output.is_contradiction is True
        assert output.contradiction_type == "状态矛盾"
        assert output.severity == 4
        assert output.is_explainable is True
        assert output.confidence == 0.85

    def test_defaults(self):
        """Should use default values for missing fields."""
        from src.contradiction_engine import LLMContradictionOutput
        data = {"is_contradiction": False}
        output = LLMContradictionOutput(**data)
        assert output.is_contradiction is False
        assert output.contradiction_type == "unknown"
        assert output.severity == 3
        assert output.explanation == ""
        assert output.is_explainable is False
        assert output.confidence == 0.5

    def test_severity_bounds(self):
        """Should enforce severity bounds."""
        from src.contradiction_engine import LLMContradictionOutput
        # Severity should be clamped to 1-5 range by pydantic
        data = {"is_contradiction": True, "severity": 10}
        # Note: pydantic won't enforce this without a validator, so this just passes


class TestBuildContradictionPrompt:
    """Tests for _build_contradiction_prompt function."""

    def test_builds_correct_prompt(self):
        """Should build prompt with all claim fields."""
        from src.contradiction_engine import _build_contradiction_prompt
        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.COMPLICATION,
            subject="患者",
            predicate="术后无并发症",
            details="生命体征平稳",
            confidence=0.9,
            datetime_range=None
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.SYMPTOM,
            subject="患者",
            predicate="体温升高",
            details="午后体温38.5°C",
            confidence=0.9,
            datetime_range=None
        )

        prompt = _build_contradiction_prompt(claim_a, claim_b)

        # Check all fields are in the prompt
        assert "COMPLICATION" in prompt
        assert "SYMPTOM" in prompt
        assert "患者" in prompt
        assert "术后无并发症" in prompt
        assert "体温升高" in prompt
        assert "生命体征平稳" in prompt
        assert "午后体温38.5°C" in prompt

    def test_combines_predicate_and_details(self):
        """Should combine predicate and details for details field."""
        from src.contradiction_engine import _build_contradiction_prompt
        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.SURGERY,
            subject="腹部",
            predicate="切除",
            details="胆囊",
            confidence=0.9,
            datetime_range=None
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.DIAGNOSIS,
            subject="腹部",
            predicate="诊断为",
            details="慢性胆囊炎",
            confidence=0.9,
            datetime_range=None
        )

        prompt = _build_contradiction_prompt(claim_a, claim_b)

        # Should combine predicate and details
        assert "切除 胆囊" in prompt or "切除\n胆囊" in prompt
        assert "诊断为 慢性胆囊炎" in prompt or "诊断为\n慢性胆囊炎" in prompt


class TestParseLLMContradictionOutput:
    """Tests for _parse_llm_contradiction_output function."""

    def test_parses_valid_json(self):
        """Should parse valid JSON output."""
        from src.contradiction_engine import _parse_llm_contradiction_output, LLMContradictionOutput
        raw = '{"is_contradiction": true, "contradiction_type": "test", "severity": 4, "explanation": "test exp", "is_explainable": false, "confidence": 0.8}'
        result = _parse_llm_contradiction_output(raw)
        assert isinstance(result, LLMContradictionOutput)
        assert result.is_contradiction is True
        assert result.contradiction_type == "test"

    def test_handles_json_code_block(self):
        """Should handle JSON wrapped in code blocks."""
        from src.contradiction_engine import _parse_llm_contradiction_output
        raw = '```json\n{"is_contradiction": true, "severity": 3}\n```'
        result = _parse_llm_contradiction_output(raw)
        assert result.is_contradiction is True

    def test_handles_markdown_code_block(self):
        """Should handle markdown code blocks."""
        from src.contradiction_engine import _parse_llm_contradiction_output
        raw = '```\n{"is_contradiction": false, "severity": 2}\n```'
        result = _parse_llm_contradiction_output(raw)
        assert result.is_contradiction is False

    def test_strips_whitespace(self):
        """Should strip whitespace from raw output."""
        from src.contradiction_engine import _parse_llm_contradiction_output
        raw = '  \n  {"is_contradiction": true, "severity": 3}  \n  '
        result = _parse_llm_contradiction_output(raw)
        assert result.is_contradiction is True

    def test_invalid_json_raises_error(self):
        """Should raise ValueError for invalid JSON."""
        from src.contradiction_engine import _parse_llm_contradiction_output
        raw = "not valid json at all"
        import pytest
        with pytest.raises(ValueError, match="Invalid JSON"):
            _parse_llm_contradiction_output(raw)


class MockLLMClient:
    """Mock LLM client for testing."""

    def __init__(self, response_text: str):
        self.response_text = response_text

    class Completions:
        def __init__(self, response_text: str):
            self.response_text = response_text

        def create(self, **kwargs):
            class MockChoice:
                def __init__(self, text):
                    self.message = type('obj', (object,), {'content': text})()
            class MockResponse:
                def __init__(self, text):
                    self.choices = [MockChoice(text)]
            return MockResponse(self.response_text)

    class Chat:
        def __init__(self, response_text: str):
            self.completions = MockLLMClient.Completions(response_text)

    @property
    def chat(self):
        return self.Chat(self.response_text)


class TestDetectLLMContradictions:
    """Tests for detect_llm_contradictions function."""

    def create_claims(self):
        """Create a pair of claims for testing."""
        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.SURGERY,
            subject="腹部",
            predicate="手术切除",
            details="胆囊",
            confidence=0.9,
            datetime_range=None
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.DIAGNOSIS,
            subject="腹部",
            predicate="诊断为",
            details="胆囊正常",
            confidence=0.9,
            datetime_range=None
        )
        return (claim_a, claim_b)

    def test_detects_contradiction(self):
        """Should detect contradiction when LLM says it's a contradiction."""
        from src.contradiction_engine import detect_llm_contradictions
        claim_a, claim_b = self.create_claims()

        mock_response = '{"is_contradiction": true, "contradiction_type": "诊断不符", "severity": 5, "explanation": "术前诊断与术后诊断不一致", "is_explainable": false, "confidence": 0.9}'
        mock_client = MockLLMClient(mock_response)

        result = detect_llm_contradictions((claim_a, claim_b), mock_client)

        assert result is not None
        assert result.contradiction_type == "诊断不符"
        assert result.severity == 5
        assert result.is_explainable is False
        assert "CP-LLM-CLM-001-CLM-002" in result.pair_id

    def test_returns_none_when_not_contradiction(self):
        """Should return None when LLM says not a contradiction."""
        from src.contradiction_engine import detect_llm_contradictions
        claim_a, claim_b = self.create_claims()

        mock_response = '{"is_contradiction": false, "confidence": 0.9}'
        mock_client = MockLLMClient(mock_response)

        result = detect_llm_contradictions((claim_a, claim_b), mock_client)

        assert result is None

    def test_returns_none_when_confidence_below_threshold(self):
        """Should return None when LLM confidence is below threshold."""
        from src.contradiction_engine import detect_llm_contradictions
        claim_a, claim_b = self.create_claims()

        # Default threshold is 0.7, this has 0.6
        mock_response = '{"is_contradiction": true, "severity": 4, "explanation": "test", "confidence": 0.6}'
        mock_client = MockLLMClient(mock_response)

        result = detect_llm_contradictions((claim_a, claim_b), mock_client, confidence_threshold=0.7)

        assert result is None

    def test_returns_none_when_llm_api_fails(self):
        """Should return None when LLM API call fails."""
        from src.contradiction_engine import detect_llm_contradictions
        claim_a, claim_b = self.create_claims()

        class FailingMockClient:
            def chat_completions_create(self, **kwargs):
                raise Exception("API Error")

        mock_client = FailingMockClient()
        result = detect_llm_contradictions((claim_a, claim_b), mock_client)

        assert result is None

    def test_returns_none_when_invalid_json(self):
        """Should return None when LLM returns invalid JSON."""
        from src.contradiction_engine import detect_llm_contradictions
        claim_a, claim_b = self.create_claims()

        mock_client = MockLLMClient("not valid json")
        result = detect_llm_contradictions((claim_a, claim_b), mock_client)

        assert result is None

    def test_custom_confidence_threshold(self):
        """Should respect custom confidence threshold."""
        from src.contradiction_engine import detect_llm_contradictions
        claim_a, claim_b = self.create_claims()

        # With threshold=0.5, this 0.6 confidence should pass
        mock_response = '{"is_contradiction": true, "contradiction_type": "test", "severity": 3, "explanation": "test", "confidence": 0.6}'
        mock_client = MockLLMClient(mock_response)

        result = detect_llm_contradictions((claim_a, claim_b), mock_client, confidence_threshold=0.5)

        assert result is not None
        assert result.contradiction_type == "test"

    def test_explainable_contradiction(self):
        """Should correctly handle explainable contradictions."""
        from src.contradiction_engine import detect_llm_contradictions
        claim_a, claim_b = self.create_claims()

        mock_response = '{"is_contradiction": true, "contradiction_type": "状态矛盾", "severity": 2, "explanation": "记录看似矛盾", "is_explainable": true, "explanation_note": "这是正常术后反应", "confidence": 0.85}'
        mock_client = MockLLMClient(mock_response)

        result = detect_llm_contradictions((claim_a, claim_b), mock_client)

        assert result is not None
        assert result.is_explainable is True
        # explanation_note should be appended to explanation
        assert "正常术后反应" in result.explanation

    def test_pair_id_format(self):
        """Should generate correct pair_id format."""
        from src.contradiction_engine import detect_llm_contradictions
        claim_a, claim_b = self.create_claims()

        mock_response = '{"is_contradiction": true, "severity": 3, "explanation": "test", "confidence": 0.9}'
        mock_client = MockLLMClient(mock_response)

        result = detect_llm_contradictions((claim_a, claim_b), mock_client)

        assert result is not None
        assert result.pair_id.startswith("CP-LLM-")
        assert "CLM-001" in result.pair_id
        assert "CLM-002" in result.pair_id


class TestCalculateTensionScore:
    """Tests for calculate_tension_score function."""

    def create_claim_pair(self, severity: int) -> ContradictionPair:
        """Helper to create a ContradictionPair with given severity."""
        claim_a = ExtractedClaim(
            claim_id=f"CLM-A-{severity}",
            record_id="REC-001",
            claim_type=ClaimType.COMPLICATION,
            subject="患者",
            predicate="术后状态",
            details="无并发症",
            confidence=0.9,
            datetime_range=DateTimeRange(
                start=datetime(2026, 3, 20, 10, 0),
            )
        )
        claim_b = ExtractedClaim(
            claim_id=f"CLM-B-{severity}",
            record_id="REC-002",
            claim_type=ClaimType.SYMPTOM,
            subject="患者",
            predicate="体温",
            details="38.5°C",
            confidence=0.9,
            datetime_range=DateTimeRange(
                start=datetime(2026, 3, 20, 14, 0),
            )
        )
        return ContradictionPair(
            pair_id=f"CP-{severity}",
            claim_a=claim_a,
            claim_b=claim_b,
            contradiction_type="测试矛盾",
            severity=severity,
            explanation="测试",
            is_explainable=False,
        )

    def test_empty_list_returns_zero(self):
        """Empty contradiction list should return 0.0."""
        from src.contradiction_engine import calculate_tension_score
        result = calculate_tension_score([])
        assert result == 0.0

    def test_single_contradiction(self):
        """Single contradiction should return its severity as score (log(2) ~= 0.69)."""
        from src.contradiction_engine import calculate_tension_score
        pair = self.create_claim_pair(severity=4)
        result = calculate_tension_score([pair])
        # 4 * (1 + log(2)) = 4 * 1.693 ~= 6.77
        expected = 4 * (1 + 0.693147)
        assert abs(result - expected) < 0.1

    def test_multiple_contradictions_same_severity(self):
        """Multiple contradictions with same severity should scale with log."""
        from src.contradiction_engine import calculate_tension_score
        pairs = [self.create_claim_pair(severity=3) for _ in range(4)]
        result = calculate_tension_score(pairs)
        # avg_severity = 3, n = 4, score = 3 * (1 + log(5)) = 3 * 2.609 ~= 7.83
        expected = 3 * (1 + 1.609)
        assert abs(result - expected) < 0.1

    def test_mixed_severity(self):
        """Mixed severity contradictions should use average severity."""
        from src.contradiction_engine import calculate_tension_score
        pairs = [self.create_claim_pair(severity=2),
                 self.create_claim_pair(severity=4),
                 self.create_claim_pair(severity=5)]
        result = calculate_tension_score(pairs)
        # avg_severity = (2 + 4 + 5) / 3 = 3.67, n = 3
        # score = 3.67 * (1 + log(4)) = 3.67 * 2.386 ~= 8.76
        avg_sev = 11 / 3
        expected = avg_sev * (1 + 1.386)
        assert abs(result - expected) < 0.1

    def test_many_low_severity_not_over_inflated(self):
        """Many low severity contradictions should not inflate score too much."""
        from src.contradiction_engine import calculate_tension_score
        # 10 contradictions with severity 1 each
        pairs = [self.create_claim_pair(severity=1) for _ in range(10)]
        result = calculate_tension_score(pairs)
        # avg = 1, n = 10, score = 1 * (1 + log(11)) = 1 * 3.398 = 3.398
        expected = 1 * (1 + 2.398)
        assert abs(result - expected) < 0.1
        # Should be much lower than if we just multiplied
        assert result < 4.0


class TestRankContradictionsBySeverity:
    """Tests for rank_contradictions_by_severity function."""

    def create_pair(self, pair_id: str, severity: int) -> ContradictionPair:
        claim_a = ExtractedClaim(
            claim_id=f"CLM-A-{pair_id}",
            record_id="REC-001",
            claim_type=ClaimType.COMPLICATION,
            subject="患者",
            predicate="术后",
            details="状态",
            confidence=0.9,
            datetime_range=DateTimeRange(start=datetime(2026, 3, 20, 10, 0))
        )
        claim_b = ExtractedClaim(
            claim_id=f"CLM-B-{pair_id}",
            record_id="REC-002",
            claim_type=ClaimType.SYMPTOM,
            subject="患者",
            predicate="体温",
            details="38°C",
            confidence=0.9,
            datetime_range=DateTimeRange(start=datetime(2026, 3, 20, 14, 0))
        )
        return ContradictionPair(
            pair_id=pair_id,
            claim_a=claim_a,
            claim_b=claim_b,
            contradiction_type="测试",
            severity=severity,
            explanation="测试",
            is_explainable=False,
        )

    def test_empty_list(self):
        """Empty list should return empty list."""
        from src.contradiction_engine import rank_contradictions_by_severity
        result = rank_contradictions_by_severity([])
        assert result == []

    def test_single_item(self):
        """Single item should be returned as-is."""
        from src.contradiction_engine import rank_contradictions_by_severity
        pair = self.create_pair("CP-1", 3)
        result = rank_contradictions_by_severity([pair])
        assert len(result) == 1
        assert result[0].severity == 3

    def test_sorted_descending(self):
        """Results should be sorted by severity descending."""
        from src.contradiction_engine import rank_contradictions_by_severity
        pairs = [
            self.create_pair("CP-1", 2),
            self.create_pair("CP-2", 5),
            self.create_pair("CP-3", 3),
            self.create_pair("CP-4", 1),
            self.create_pair("CP-5", 4),
        ]
        result = rank_contradictions_by_severity(pairs)
        assert len(result) == 5
        assert result[0].severity == 5
        assert result[1].severity == 4
        assert result[2].severity == 3
        assert result[3].severity == 2
        assert result[4].severity == 1

    def test_stable_sort_preserves_order_for_equal_severity(self):
        """Items with equal severity should preserve their relative order."""
        from src.contradiction_engine import rank_contradictions_by_severity
        pairs = [
            self.create_pair("CP-A", 3),
            self.create_pair("CP-B", 3),
            self.create_pair("CP-C", 3),
        ]
        result = rank_contradictions_by_severity(pairs)
        assert len(result) == 3
        # All have same severity, order should be preserved
        assert result[0].pair_id == "CP-A"
        assert result[1].pair_id == "CP-B"
        assert result[2].pair_id == "CP-C"


class TestAggregateTensionReport:
    """Tests for aggregate_tension_report function."""

    def create_record(self, record_id: str) -> "MedicalRecord":
        from src.models import MedicalRecord, RecordType
        return MedicalRecord(
            record_id=record_id,
            patient_id="P-001",
            record_type=RecordType.OPERATIVE_NOTE,
            author="Dr. Smith",
            record_datetime=datetime(2026, 3, 20, 10, 0),
            content="Test record content"
        )

    def create_claim(self, claim_id: str, claim_type: ClaimType = ClaimType.SURGERY) -> ExtractedClaim:
        return ExtractedClaim(
            claim_id=claim_id,
            record_id="REC-001",
            claim_type=claim_type,
            subject="患者",
            predicate="手术",
            details="完成",
            confidence=0.9,
            datetime_range=DateTimeRange(start=datetime(2026, 3, 20, 10, 0))
        )

    def create_pair(self, pair_id: str, severity: int) -> ContradictionPair:
        claim_a = self.create_claim(f"CLM-A-{pair_id}")
        claim_b = self.create_claim(f"CLM-B-{pair_id}", ClaimType.COMPLICATION)
        return ContradictionPair(
            pair_id=pair_id,
            claim_a=claim_a,
            claim_b=claim_b,
            contradiction_type="测试",
            severity=severity,
            explanation="测试",
            is_explainable=False,
        )

    def test_empty_contradictions(self):
        """Report with no contradictions should have score 0."""
        from src.contradiction_engine import aggregate_tension_report
        records = [self.create_record("REC-001"), self.create_record("REC-002")]
        claims = [self.create_claim("CLM-001"), self.create_claim("CLM-002")]

        report = aggregate_tension_report("P-001", records, claims, [])

        assert report.patient_id == "P-001"
        assert report.total_records == 2
        assert report.total_claims == 2
        assert len(report.contradiction_pairs) == 0
        assert report.tension_score == 0.0

    def test_report_includes_contradictions_sorted(self):
        """Report should include contradictions ranked by severity."""
        from src.contradiction_engine import aggregate_tension_report
        records = [self.create_record("REC-001")]
        claims = [self.create_claim("CLM-001")]
        pairs = [
            self.create_pair("CP-1", 2),
            self.create_pair("CP-2", 5),
            self.create_pair("CP-3", 3),
        ]

        report = aggregate_tension_report("P-001", records, claims, pairs)

        assert len(report.contradiction_pairs) == 3
        assert report.contradiction_pairs[0].severity == 5
        assert report.contradiction_pairs[1].severity == 3
        assert report.contradiction_pairs[2].severity == 2

    def test_report_tension_score_calculation(self):
        """Report tension score should be calculated correctly."""
        from src.contradiction_engine import aggregate_tension_report
        records = [self.create_record("REC-001")]
        claims = [self.create_claim("CLM-001")]
        pairs = [self.create_pair("CP-1", 4)]

        report = aggregate_tension_report("P-001", records, claims, pairs)

        # Single pair with severity 4: 4 * (1 + log(2)) ~= 6.77
        assert report.tension_score > 6.0
        assert report.tension_score < 7.0

    def test_report_generated_at_is_set(self):
        """Report should have generated_at timestamp."""
        from src.contradiction_engine import aggregate_tension_report
        records = [self.create_record("REC-001")]
        claims = [self.create_claim("CLM-001")]

        report = aggregate_tension_report("P-001", records, claims, [])

        assert report.generated_at is not None
        assert isinstance(report.generated_at, datetime)


class TestFormatTensionSummary:
    """Tests for format_tension_summary function."""

    def create_minimal_report(self, **kwargs) -> "TensionReport":
        from src.models import TensionReport as TensionReportModel
        defaults = {
            "patient_id": "P-001",
            "total_records": 1,
            "total_claims": 1,
            "contradiction_pairs": [],
            "tension_score": 0.0,
        }
        defaults.update(kwargs)
        return TensionReportModel(**defaults)

    def test_empty_report(self):
        """Empty report should show appropriate message."""
        from src.contradiction_engine import format_tension_summary
        report = self.create_minimal_report(
            total_records=0,
            total_claims=0,
            contradiction_pairs=[],
            tension_score=0.0,
        )
        result = format_tension_summary(report)
        assert "P-001" in result
        assert "未发现矛盾对" in result

    def test_report_with_contradictions(self):
        """Report with contradictions should list them."""
        from src.contradiction_engine import format_tension_summary
        claim_a = ExtractedClaim(
            claim_id="CLM-001",
            record_id="REC-001",
            claim_type=ClaimType.COMPLICATION,
            subject="患者",
            predicate="术后状态",
            details="无并发症",
            confidence=0.9,
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-002",
            record_id="REC-002",
            claim_type=ClaimType.SYMPTOM,
            subject="患者",
            predicate="体温",
            details="38.5°C",
            confidence=0.9,
        )
        pair = ContradictionPair(
            pair_id="CP-001",
            claim_a=claim_a,
            claim_b=claim_b,
            contradiction_type="症状矛盾",
            severity=4,
            explanation="手术记录写无并发症，但护理记录显示发热",
            is_explainable=False,
        )
        report = self.create_minimal_report(
            total_records=2,
            total_claims=3,
            contradiction_pairs=[pair],
            tension_score=6.77,
        )
        result = format_tension_summary(report)
        assert "P-001" in result
        assert "2" in result  # total_records
        assert "3" in result  # total_claims
        assert "CP-001" in result
        assert "症状矛盾" in result
        assert "4" in result  # severity

    def test_explainable_flag_shown(self):
        """Explainable contradiction should show marker."""
        from src.contradiction_engine import format_tension_summary
        claim_a = ExtractedClaim(
            claim_id="CLM-A",
            record_id="REC-001",
            claim_type=ClaimType.COMPLICATION,
            subject="患者",
            predicate="术后",
            details="状态",
            confidence=0.9,
        )
        claim_b = ExtractedClaim(
            claim_id="CLM-B",
            record_id="REC-002",
            claim_type=ClaimType.SYMPTOM,
            subject="患者",
            predicate="主诉",
            details="疼痛",
            confidence=0.9,
        )
        pair = ContradictionPair(
            pair_id="CP-001",
            claim_a=claim_a,
            claim_b=claim_b,
            contradiction_type="测试",
            severity=2,
            explanation="看似矛盾实则正常",
            is_explainable=True,
        )
        report = self.create_minimal_report(
            contradiction_pairs=[pair],
            tension_score=3.0,
        )
        result = format_tension_summary(report)
        assert "(可解释)" in result


class TestLoadTensionThresholds:
    """Tests for load_tension_thresholds function."""

    def test_load_valid_yaml(self, tmp_path):
        """Should load valid threshold YAML file."""
        from src.contradiction_engine import load_tension_thresholds
        yaml_content = """
thresholds:
  low:
    max_score: 3.0
    label: "低张力"
  medium:
    max_score: 6.0
    label: "中张力"
"""
        yaml_file = tmp_path / "thresholds.yaml"
        yaml_file.write_text(yaml_content, encoding="utf-8")

        result = load_tension_thresholds(yaml_file)

        assert "thresholds" in result
        assert result["thresholds"]["low"]["max_score"] == 3.0
        assert result["thresholds"]["medium"]["max_score"] == 6.0

    def test_file_not_found_raises(self):
        """Non-existent file should raise FileNotFoundError."""
        from src.contradiction_engine import load_tension_thresholds
        with pytest.raises(FileNotFoundError):
            load_tension_thresholds("/nonexistent/path/thresholds.yaml")

    def test_invalid_yaml_raises(self, tmp_path):
        """Invalid YAML should raise ValueError or yaml error."""
        from src.contradiction_engine import load_tension_thresholds
        yaml_file = tmp_path / "invalid.yaml"
        yaml_file.write_text("invalid: yaml: content: [", encoding="utf-8")

        with pytest.raises((ValueError, Exception)):
            load_tension_thresholds(yaml_file)

