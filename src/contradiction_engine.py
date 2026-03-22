"""Contradiction detection engine for medical records tension detection."""

import json
import logging
import re
import time
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Optional

import pydantic
import yaml

from .models import ClaimType, ContradictionPair, ExtractedClaim, TensionReport
from .prompts import LLM_CONTRADICTION_PROMPT

logger = logging.getLogger(__name__)


@dataclass
class ContradictionRule:
    """A rule for detecting contradictions between two claims.

    Attributes:
        rule_id: Unique identifier for the rule
        name: Human-readable name for the rule
        pattern_a: Regex pattern to match against claim A's text (predicate + details)
        pattern_b: Regex pattern to match against claim B's text
        claim_type_a: Required claim type for A (None = any)
        claim_type_b: Required claim type for B (None = any)
        contradiction_type: Type of contradiction detected
        severity: Severity level 1-5
        description: Description of why this is a contradiction
        enabled: Whether the rule is active
    """
    rule_id: str
    name: str
    pattern_a: str
    pattern_b: str
    claim_type_a: Optional[ClaimType] = None
    claim_type_b: Optional[ClaimType] = None
    contradiction_type: str = "semantic"
    severity: int = 3
    description: str = ""
    enabled: bool = True


# Built-in contradiction detection rules
# Format: pattern_a vs pattern_b (order doesn't matter, both directions checked)
CONTRADICTION_RULES: list[ContradictionRule] = [
    ContradictionRule(
        rule_id="R001",
        name="无并发症 vs 发热",
        pattern_a=r"无并发症|未见并发症|未出现并发症|无明显并发症",
        pattern_b=r"发热|体温升高|体温>38|发烧|高热|弛张热|稽留热",
        claim_type_a=ClaimType.COMPLICATION,
        claim_type_b=ClaimType.SYMPTOM,
        contradiction_type="症状矛盾",
        severity=4,
        description="手术记录记载无并发症，但护理记录或病程记录显示发热症状",
    ),
    ContradictionRule(
        rule_id="R002",
        name="无并发症 vs 切口红肿",
        pattern_a=r"无并发症|未见并发症|切口愈合良好",
        pattern_b=r"红肿|肿胀|渗出|化脓|感染|发红|红斑|脓性",
        claim_type_a=ClaimType.COMPLICATION,
        claim_type_b=None,
        contradiction_type="切口矛盾",
        severity=4,
        description="记录无并发症但切口出现感染征象",
    ),
    ContradictionRule(
        rule_id="R003",
        name="术前诊断 vs 术后诊断不符",
        pattern_a=r"术前诊断|诊断为",
        pattern_b=r"术后诊断|术中诊断|实际诊断",
        contradiction_type="诊断不符",
        severity=5,
        description="术前诊断与术后诊断不一致",
    ),
    ContradictionRule(
        rule_id="R004",
        name="绝对卧床 vs 下床活动",
        pattern_a=r"绝对卧床|严格卧床|禁止下床|卧床休息",
        pattern_b=r"下床|离床|活动|行走|起身",
        claim_type_a=ClaimType.NURSING_EVENT,
        claim_type_b=ClaimType.NURSING_EVENT,
        contradiction_type="医嘱执行矛盾",
        severity=3,
        description="医嘱要求绝对卧床但护理记录显示患者下床活动",
    ),
    ContradictionRule(
        rule_id="R005",
        name="禁食 vs 进食",
        pattern_a=r"禁食|禁水|空腹|不可进食|待手术",
        pattern_b=r"进食|吃饭|饮水|摄入|流质|半流质",
        contradiction_type="医嘱执行矛盾",
        severity=3,
        description="医嘱要求禁食但记录显示患者进食",
    ),
    ContradictionRule(
        rule_id="R006",
        name="无过敏 vs 过敏反应",
        pattern_a=r"无过敏|否认过敏|未发现过敏|无过敏史",
        pattern_b=r"过敏|皮疹|瘙痒|红斑|过敏反应|变态反应",
        contradiction_type="过敏史矛盾",
        severity=4,
        description="病历记载无过敏史但出现过敏症状",
    ),
    ContradictionRule(
        rule_id="R007",
        name="无疼痛 vs 疼痛主诉",
        pattern_a=r"无疼痛|未诉疼痛|疼痛消失|疼痛缓解|无痛",
        pattern_b=r"疼痛|痛|不适|压痛|反跳痛",
        contradiction_type="症状矛盾",
        severity=3,
        description="记录无疼痛但患者主诉疼痛",
    ),
    ContradictionRule(
        rule_id="R008",
        name="生命体征平稳 vs 异常",
        pattern_a=r"生命体征平稳|生命体征稳定|一般情况好|状态良好",
        pattern_b=r"血压升高|血压下降|心率加快|心率减慢|呼吸急促|呼吸困难|血氧下降",
        contradiction_type="生命体征矛盾",
        severity=4,
        description="记录生命体征平稳但出现异常生命体征",
    ),
    ContradictionRule(
        rule_id="R009",
        name="全麻手术 vs 局麻",
        pattern_a=r"全麻|全身麻醉|气管插管",
        pattern_b=r"局麻|局部麻醉|硬膜外|腰麻|硬膜外麻醉",
        contradiction_type="麻醉方式矛盾",
        severity=3,
        description="手术记录与麻醉记录麻醉方式不一致",
    ),
    ContradictionRule(
        rule_id="R010",
        name="切口大小矛盾",
        pattern_a=r"切口.*长|切口约|切口长",
        pattern_b=r"切口.*cm|切口.*厘米|切口.*mm",
        contradiction_type="记录不一致",
        severity=2,
        description="不同记录中切口大小描述不一致",
    ),
]

# High-value contradiction type pairs: (claim_type_a, claim_type_b)
# These pairs are most likely to reveal meaningful contradictions
HIGH_VALUE_TYPE_PAIRS = {
    (ClaimType.SURGERY, ClaimType.COMPLICATION),
    (ClaimType.SURGERY, ClaimType.NURSING_EVENT),
    (ClaimType.SURGERY, ClaimType.SYMPTOM),
    (ClaimType.DIAGNOSIS, ClaimType.SYMPTOM),
    (ClaimType.DIAGNOSIS, ClaimType.COMPLICATION),
    (ClaimType.DISCHARGE_STATUS, ClaimType.COMPLICATION),
    (ClaimType.DISCHARGE_STATUS, ClaimType.NURSING_EVENT),
    (ClaimType.NURSING_EVENT, ClaimType.COMPLICATION),
}

# Low-value (filtered out) type pairs that rarely indicate contradictions
LOW_VALUE_TYPE_PAIRS = {
    (ClaimType.OTHER, ClaimType.OTHER),
    (ClaimType.OTHER, ClaimType.SYMPTOM),
    (ClaimType.OTHER, ClaimType.DIAGNOSIS),
}

# Keywords indicating body parts / anatomical locations
BODY_PART_KEYWORDS = {
    # Abdomen
    "腹部", "腹壁", "腹腔", "肠道", "胃", "胆囊", "肝脏", "脾脏", "胰腺", "阑尾",
    "结肠", "直肠", "小肠", "胃壁", "腹膜", "网膜",
    # Chest
    "胸部", "胸壁", "胸腔", "肺", "心脏", "肋骨", "纵隔",
    # Head/Neck
    "头部", "颅内", "颈部", "甲状腺", "喉", "气管", "声带",
    # Limbs/Joints
    "肢体", "下肢", "上肢", "髋关节", "膝关节", "踝关节", "肩关节", "肘关节",
    "股骨", "胫骨", "腓骨", "足", "手", "腕",
    # Incision/Wound
    "切口", "伤口", "术野", "缝线", "引流管",
    # Systemic
    "全身", "生命体征", "体温", "血压", "心率", "呼吸",
}

# Keywords that should be ignored when comparing subjects
# Note: "患者" and "病人" are NOT in STOPWORDS because they are primary identifiers
# that should match across claims. Only temporal/locational markers are filtered.
STOPWORDS = {"术中", "术后", "术前", "入院", "出院", "今日", "明日"}


def _get_claim_time(claim: ExtractedClaim) -> Optional[object]:
    """Get the primary datetime for a claim.

    Returns the start of datetime_range if available,
    otherwise None (caller should handle).
    """
    if claim.datetime_range and claim.datetime_range.start:
        return claim.datetime_range.start
    return None


def _is_temporal_overlap(
    claim_a: ExtractedClaim,
    claim_b: ExtractedClaim,
    window_hours: int = 72,
) -> bool:
    """Check if two claims have overlapping time windows.

    Args:
        claim_a: First claim
        claim_b: Second claim
        window_hours: Time window in hours for overlap check

    Returns:
        True if claims are temporally overlapping within the window
    """
    time_a = _get_claim_time(claim_a)
    time_b = _get_claim_time(claim_b)

    # If either claim has no time info, be conservative and allow pairing
    if time_a is None or time_b is None:
        logger.debug("One or both claims have no time info, allowing temporal match")
        return True

    # Calculate time difference
    time_diff = abs((time_a - time_b).total_seconds())
    window_seconds = window_hours * 3600

    return time_diff <= window_seconds


def _normalize_subject(subject: str) -> set[str]:
    """Normalize a subject string into a set of meaningful keywords.

    Removes stopwords and splits compound subjects.
    """
    keywords = set()

    # Remove common stopwords
    for word in STOPWORDS:
        subject = subject.replace(word, "")

    # Add the cleaned subject itself
    cleaned = subject.strip()
    if cleaned:
        keywords.add(cleaned)

    # Split on common separators and add each part
    for sep in ["的", "、", ",", "，", "和", "与"]:
        parts = subject.split(sep)
        for part in parts:
            part = part.strip()
            if part and len(part) > 1:
                keywords.add(part)

    return keywords


def _extract_body_parts(text: str) -> set[str]:
    """Extract body part keywords from a text string."""
    found = set()
    text_lower = text  # Chinese text doesn't have case

    for body_part in BODY_PART_KEYWORDS:
        if body_part in text_lower:
            found.add(body_part)

    return found


def _is_subject_related(claim_a: ExtractedClaim, claim_b: ExtractedClaim) -> bool:
    """Check if two claims are related by subject/body part.

    Claims are considered related if:
    1. They share the same normalized subject
    2. They both mention the same body part keyword

    Args:
        claim_a: First claim
        claim_b: Second claim

    Returns:
        True if claims are subject-related
    """
    # Combine subject, predicate, and details for analysis
    text_a = f"{claim_a.subject} {claim_a.predicate} {claim_a.details}"
    text_b = f"{claim_b.subject} {claim_b.predicate} {claim_b.details}"

    # Check body part overlap
    body_parts_a = _extract_body_parts(text_a)
    body_parts_b = _extract_body_parts(text_b)

    if body_parts_a and body_parts_b:
        # If both mention body parts, check for overlap
        if body_parts_a & body_parts_b:
            logger.debug(f"Body part overlap: {body_parts_a & body_parts_b}")
            return True

    # Check normalized subject overlap
    norm_a = _normalize_subject(claim_a.subject)
    norm_b = _normalize_subject(claim_b.subject)

    # Check for direct subject match
    if norm_a & norm_b:
        logger.debug(f"Subject keyword overlap: {norm_a & norm_b}")
        return True

    # Check if subject keywords appear in the other claim's text
    for keyword in norm_a:
        if keyword in text_b and len(keyword) > 1:
            return True
    for keyword in norm_b:
        if keyword in text_a and len(keyword) > 1:
            return True

    return False


def _is_high_value_pair(type_a: ClaimType, type_b: ClaimType) -> bool:
    """Check if a claim type pair is high-value for contradiction detection."""
    pair = (type_a, type_b)
    reverse_pair = (type_b, type_a)

    # Check both directions since we don't know which claim is A or B
    if pair in HIGH_VALUE_TYPE_PAIRS or reverse_pair in HIGH_VALUE_TYPE_PAIRS:
        return True

    return False


def _is_low_value_pair(type_a: ClaimType, type_b: ClaimType) -> bool:
    """Check if a claim type pair should be filtered out."""
    pair = (type_a, type_b)
    reverse_pair = (type_b, type_a)

    if pair in LOW_VALUE_TYPE_PAIRS or reverse_pair in LOW_VALUE_TYPE_PAIRS:
        return True

    return False


def generate_candidate_pairs(
    claims: list[ExtractedClaim],
    time_window_hours: int = 72,
) -> list[tuple[ExtractedClaim, ExtractedClaim]]:
    """Generate candidate claim pairs for contradiction detection.

    Candidate pairs are generated based on:
    1. Temporal overlap within the specified time window
    2. Subject/body-part relatedness
    3. High-value type pairs (not low-value filtered pairs)

    Args:
        claims: List of extracted claims to pair
        time_window_hours: Time window in hours for temporal overlap check

    Returns:
        List of tuples containing candidate claim pairs
    """
    if len(claims) < 2:
        logger.info("Less than 2 claims, no pairs to generate")
        return []

    candidate_pairs: list[tuple[ExtractedClaim, ExtractedClaim]] = []
    seen_pairs: set[tuple[str, str]] = set()

    # Generate all possible pairs
    for claim_a, claim_b in combinations(claims, 2):
        # Create a canonical pair key to avoid duplicates
        pair_key = tuple(sorted([claim_a.claim_id, claim_b.claim_id]))
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)

        # Filter: skip if either claim has very low confidence
        if claim_a.confidence < 0.3 or claim_b.confidence < 0.3:
            logger.debug(f"Skipping pair due to low confidence: {claim_a.claim_id}, {claim_b.claim_id}")
            continue

        # Filter: skip low-value type pairs
        if _is_low_value_pair(claim_a.claim_type, claim_b.claim_type):
            logger.debug(f"Skipping low-value pair type: {claim_a.claim_type}, {claim_b.claim_type}")
            continue

        # Rule 1: Temporal overlap check
        if not _is_temporal_overlap(claim_a, claim_b, time_window_hours):
            logger.debug(f"Skipping pair due to no temporal overlap: {claim_a.claim_id}, {claim_b.claim_id}")
            continue

        # Rule 2: Subject/body-part related check
        # For high-value type pairs, relax the subject check
        if _is_high_value_pair(claim_a.claim_type, claim_b.claim_type):
            # High-value pairs get a pass on subject relatedness
            # but we still check for any connection
            if not _is_subject_related(claim_a, claim_b):
                # For very high-value pairs, still allow but log
                logger.debug(f"High-value pair without clear subject relation: {claim_a.claim_id}, {claim_b.claim_id}")
                # Still include high-value pairs even without clear subject relation
        else:
            # For non-high-value pairs, require subject relation
            if not _is_subject_related(claim_a, claim_b):
                logger.debug(f"Skipping pair due to no subject relation: {claim_a.claim_id}, {claim_b.claim_id}")
                continue

        candidate_pairs.append((claim_a, claim_b))
        logger.debug(f"Generated candidate pair: {claim_a.claim_id} <-> {claim_b.claim_id}")

    logger.info(f"Generated {len(candidate_pairs)} candidate pairs from {len(claims)} claims")
    return candidate_pairs


def get_pair_info(pair: tuple[ExtractedClaim, ExtractedClaim]) -> dict:
    """Get a summary dict of a claim pair for debugging/logging.

    Args:
        pair: Tuple of (claim_a, claim_b)

    Returns:
        Dict with basic info about the pair
    """
    claim_a, claim_b = pair
    return {
        "claim_a_id": claim_a.claim_id,
        "claim_b_id": claim_b.claim_id,
        "claim_a_type": claim_a.claim_type.value,
        "claim_b_type": claim_b.claim_type.value,
        "claim_a_subject": claim_a.subject,
        "claim_b_subject": claim_b.subject,
        "time_a": _get_claim_time(claim_a),
        "time_b": _get_claim_time(claim_b),
    }


def _get_claim_text(claim: ExtractedClaim) -> str:
    """Combine relevant text fields from a claim for pattern matching.

    Args:
        claim: The claim to extract text from

    Returns:
        Combined text from predicate and details
    """
    return f"{claim.predicate} {claim.details}".strip()


def _apply_rule(
    claim_a: ExtractedClaim,
    claim_b: ExtractedClaim,
    rule: ContradictionRule,
) -> bool:
    """Check if a rule matches a claim pair.

    Checks if claim_a matches pattern_a AND claim_b matches pattern_b,
    OR claim_a matches pattern_b AND claim_b matches pattern_a (bidirectional).

    Args:
        claim_a: First claim
        claim_b: Second claim
        rule: The contradiction rule to apply

    Returns:
        True if the rule matches the claim pair
    """
    # Check type constraints
    if rule.claim_type_a is not None:
        if claim_a.claim_type != rule.claim_type_a and claim_b.claim_type != rule.claim_type_a:
            return False
    if rule.claim_type_b is not None:
        if claim_a.claim_type != rule.claim_type_b and claim_b.claim_type != rule.claim_type_b:
            return False

    text_a = _get_claim_text(claim_a)
    text_b = _get_claim_text(claim_b)

    try:
        pattern_a_compiled = re.compile(rule.pattern_a, re.IGNORECASE)
        pattern_b_compiled = re.compile(rule.pattern_b, re.IGNORECASE)
    except re.error as e:
        logger.error(f"Invalid regex pattern in rule {rule.rule_id}: {e}")
        return False

    # Check both directions
    # Direction 1: claim_a matches pattern_a AND claim_b matches pattern_b
    match_a_b = bool(pattern_a_compiled.search(text_a)) and bool(pattern_b_compiled.search(text_b))
    # Direction 2: claim_a matches pattern_b AND claim_b matches pattern_a
    match_b_a = bool(pattern_b_compiled.search(text_a)) and bool(pattern_a_compiled.search(text_b))

    return match_a_b or match_b_a


def detect_rule_contradictions(
    pair: tuple[ExtractedClaim, ExtractedClaim],
    rules: Optional[list[ContradictionRule]] = None,
) -> list[ContradictionPair]:
    """Detect contradictions in a claim pair using rule-based matching.

    Args:
        pair: Tuple of (claim_a, claim_b)
        rules: List of rules to apply. If None, uses CONTRADICTION_RULES.

    Returns:
        List of ContradictionPairs detected (may be empty)
    """
    if rules is None:
        rules = CONTRADICTION_RULES

    claim_a, claim_b = pair
    contradictions: list[ContradictionPair] = []

    for rule in rules:
        if not rule.enabled:
            continue

        if _apply_rule(claim_a, claim_b, rule):
            pair_id = f"CP-{claim_a.claim_id}-{claim_b.claim_id}-{rule.rule_id}"
            contradiction = ContradictionPair(
                pair_id=pair_id,
                claim_a=claim_a,
                claim_b=claim_b,
                contradiction_type=rule.contradiction_type,
                severity=rule.severity,
                explanation=rule.description,
                is_explainable=False,
            )
            contradictions.append(contradiction)
            logger.info(
                f"Rule {rule.rule_id} ('{rule.name}') matched: "
                f"{claim_a.claim_id} <-> {claim_b.claim_id} (severity={rule.severity})"
            )

    return contradictions


def load_rules_from_yaml(file_path: str | Path) -> list[ContradictionRule]:
    """Load contradiction rules from a YAML file.

    Args:
        file_path: Path to the YAML file

    Returns:
        List of ContradictionRule objects

    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If the YAML format is invalid
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Rules file not found: {file_path}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not data or "rules" not in data:
        raise ValueError("Invalid rules file format: missing 'rules' key")

    rules: list[ContradictionRule] = []
    for rule_data in data["rules"]:
        try:
            # Convert string claim types to enum if provided
            claim_type_a = None
            claim_type_b = None
            if rule_data.get("claim_type_a"):
                claim_type_a = ClaimType(rule_data["claim_type_a"])
            if rule_data.get("claim_type_b"):
                claim_type_b = ClaimType(rule_data["claim_type_b"])

            rule = ContradictionRule(
                rule_id=rule_data["rule_id"],
                name=rule_data["name"],
                pattern_a=rule_data["pattern_a"],
                pattern_b=rule_data["pattern_b"],
                claim_type_a=claim_type_a,
                claim_type_b=claim_type_b,
                contradiction_type=rule_data.get("contradiction_type", "semantic"),
                severity=rule_data.get("severity", 3),
                description=rule_data.get("description", ""),
                enabled=rule_data.get("enabled", True),
            )
            rules.append(rule)
        except (KeyError, ValueError) as e:
            logger.warning(f"Skipping invalid rule in {file_path}: {e}")
            continue

    logger.info(f"Loaded {len(rules)} rules from {file_path}")
    return rules


def load_rules_from_json(file_path: str | Path) -> list[ContradictionRule]:
    """Load contradiction rules from a JSON file.

    Args:
        file_path: Path to the JSON file

    Returns:
        List of ContradictionRule objects

    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If the JSON format is invalid
    """
    import json

    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Rules file not found: {file_path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not data or "rules" not in data:
        raise ValueError("Invalid rules file format: missing 'rules' key")

    rules: list[ContradictionRule] = []
    for rule_data in data["rules"]:
        try:
            claim_type_a = None
            claim_type_b = None
            if rule_data.get("claim_type_a"):
                claim_type_a = ClaimType(rule_data["claim_type_a"])
            if rule_data.get("claim_type_b"):
                claim_type_b = ClaimType(rule_data["claim_type_b"])

            rule = ContradictionRule(
                rule_id=rule_data["rule_id"],
                name=rule_data["name"],
                pattern_a=rule_data["pattern_a"],
                pattern_b=rule_data["pattern_b"],
                claim_type_a=claim_type_a,
                claim_type_b=claim_type_b,
                contradiction_type=rule_data.get("contradiction_type", "semantic"),
                severity=rule_data.get("severity", 3),
                description=rule_data.get("description", ""),
                enabled=rule_data.get("enabled", True),
            )
            rules.append(rule)
        except (KeyError, ValueError) as e:
            logger.warning(f"Skipping invalid rule in {file_path}: {e}")
            continue

    logger.info(f"Loaded {len(rules)} rules from {file_path}")
    return rules


class LLMContradictionOutput(pydantic.BaseModel):
    """Pydantic model for LLM contradiction detection output."""
    is_contradiction: bool
    contradiction_type: str = "unknown"
    severity: int = 3
    explanation: str = ""
    is_explainable: bool = False
    explanation_note: Optional[str] = None
    confidence: float = 0.5


def _build_contradiction_prompt(claim_a: ExtractedClaim, claim_b: ExtractedClaim) -> str:
    """Build the user prompt for LLM contradiction detection.

    Args:
        claim_a: First claim
        claim_b: Second claim

    Returns:
        Formatted prompt string
    """
    return LLM_CONTRADICTION_PROMPT.format(
        claim_a_type=claim_a.claim_type.value,
        claim_a_subject=claim_a.subject,
        claim_a_predicate=claim_a.predicate,
        claim_a_details=f"{claim_a.predicate} {claim_a.details}".strip(),
        claim_b_type=claim_b.claim_type.value,
        claim_b_subject=claim_b.subject,
        claim_b_predicate=claim_b.predicate,
        claim_b_details=f"{claim_b.predicate} {claim_b.details}".strip(),
    )


def _parse_llm_contradiction_output(raw_text: str) -> LLMContradictionOutput:
    """Parse LLM raw output into LLMContradictionOutput.

    Args:
        raw_text: Raw text output from LLM

    Returns:
        LLMContradictionOutput parsed from JSON

    Raises:
        ValueError: If JSON parsing fails
    """
    try:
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
        return LLMContradictionOutput(**data)
    except json.JSONDecodeError as e:
        logger.warning(f"Failed to parse LLM contradiction output as JSON: {e}. Raw output: {raw_text[:200]}")
        raise ValueError(f"Invalid JSON output from LLM: {e}")
    except Exception as e:
        logger.warning(f"Failed to parse LLM contradiction output: {e}. Raw output: {raw_text[:200]}")
        raise ValueError(f"Failed to parse LLM output: {e}")


def detect_llm_contradictions(
    pair: tuple[ExtractedClaim, ExtractedClaim],
    llm_client,
    confidence_threshold: float = 0.7,
) -> Optional[ContradictionPair]:
    """Detect contradictions in a claim pair using LLM-based deep analysis.

    This function is used for pairs that don't match any rule-based contradictions.
    It uses an LLM to judge whether two claims are contradictory.

    Args:
        pair: Tuple of (claim_a, claim_b)
        llm_client: LLM client with chat completion interface
            Expected to have a create method returning a response
            with .content attribute containing the response text
        confidence_threshold: Minimum confidence (0.0-1.0) for LLM to claim contradiction.
            Only contradictions with confidence >= threshold are returned.

    Returns:
        ContradictionPair if LLM detects a contradiction with confidence >= threshold,
        None otherwise (no contradiction detected or confidence too low).
    """
    claim_a, claim_b = pair

    start_time = time.time()
    prompt = _build_contradiction_prompt(claim_a, claim_b)

    messages = [
        {"role": "user", "content": prompt},
    ]

    logger.debug(f"LLM contradiction detection for pair: {claim_a.claim_id} <-> {claim_b.claim_id}")

    try:
        response = llm_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.1,
            response_format={"type": "json_object"},
        )
        raw_output = response.choices[0].message.content
    except Exception as e:
        logger.error(f"LLM API call failed for contradiction detection: {e}")
        return None

    elapsed = time.time() - start_time
    logger.debug(f"LLM contradiction call completed in {elapsed:.2f}s")

    try:
        llm_output = _parse_llm_contradiction_output(raw_output)
    except ValueError:
        logger.warning(f"Failed to parse LLM output for contradiction pair {claim_a.claim_id} <-> {claim_b.claim_id}")
        return None

    # Apply confidence threshold
    if llm_output.confidence < confidence_threshold:
        logger.debug(
            f"LLM confidence {llm_output.confidence} below threshold {confidence_threshold} "
            f"for pair {claim_a.claim_id} <-> {claim_b.claim_id}"
        )
        return None

    # If LLM says not a contradiction, return None
    if not llm_output.is_contradiction:
        logger.debug(
            f"LLM determined no contradiction for pair {claim_a.claim_id} <-> {claim_b.claim_id}"
        )
        return None

    # Build the explanation: use explanation_note if is_explainable, otherwise use explanation
    final_explanation = llm_output.explanation
    if llm_output.is_explainable and llm_output.explanation_note:
        final_explanation = f"{llm_output.explanation} ({llm_output.explanation_note})"

    pair_id = f"CP-LLM-{claim_a.claim_id}-{claim_b.claim_id}"

    contradiction = ContradictionPair(
        pair_id=pair_id,
        claim_a=claim_a,
        claim_b=claim_b,
        contradiction_type=llm_output.contradiction_type,
        severity=llm_output.severity,
        explanation=final_explanation,
        is_explainable=llm_output.is_explainable,
    )

    logger.info(
        f"LLM detected contradiction: {claim_a.claim_id} <-> {claim_b.claim_id} "
        f"(type={llm_output.contradiction_type}, severity={llm_output.severity}, "
        f"confidence={llm_output.confidence}, explainable={llm_output.is_explainable})"
    )

    return contradiction


def calculate_tension_score(contradiction_pairs: list[ContradictionPair]) -> float:
    """Calculate the overall tension score from a list of contradiction pairs.

    The formula is: base = avg_severity * (1 + log(1 + n_contradictions))
    This avoids scores being artificially inflated by large numbers of low-severity
    contradictions.

    Args:
        contradiction_pairs: List of detected contradiction pairs

    Returns:
        Tension score (0.0 if no contradictions)
    """
    if not contradiction_pairs:
        return 0.0

    n = len(contradiction_pairs)
    avg_severity = sum(p.severity for p in contradiction_pairs) / n

    import math
    score = avg_severity * (1 + math.log(1 + n))
    return round(score, 2)


def rank_contradictions_by_severity(
    pairs: list[ContradictionPair],
) -> list[ContradictionPair]:
    """Rank contradiction pairs by severity in descending order.

    Args:
        pairs: List of contradiction pairs

    Returns:
        Sorted list of contradiction pairs (highest severity first)
    """
    return sorted(pairs, key=lambda p: p.severity, reverse=True)


def aggregate_tension_report(
    patient_id: str,
    records: list,
    claims: list[ExtractedClaim],
    contradiction_pairs: list[ContradictionPair],
) -> TensionReport:
    """Aggregate all analysis results into a TensionReport.

    Args:
        patient_id: Patient identifier
        records: List of medical records analyzed
        claims: List of extracted claims
        contradiction_pairs: List of detected contradiction pairs

    Returns:
        TensionReport with aggregated results and tension score
    """
    from datetime import datetime

    tension_score = calculate_tension_score(contradiction_pairs)
    ranked_pairs = rank_contradictions_by_severity(contradiction_pairs)

    return TensionReport(
        patient_id=patient_id,
        total_records=len(records),
        total_claims=len(claims),
        contradiction_pairs=ranked_pairs,
        tension_score=tension_score,
        generated_at=datetime.now(),
    )


def format_tension_summary(report: TensionReport) -> str:
    """Format a tension report into a human-readable summary text.

    Args:
        report: The tension report to format

    Returns:
        Human-readable summary string
    """
    lines = []
    lines.append("=" * 60)
    lines.append(f"病历张力报告 - 患者ID: {report.patient_id}")
    lines.append("=" * 60)
    lines.append(f"分析记录数: {report.total_records}")
    lines.append(f"提取主张数: {report.total_claims}")
    lines.append(f"发现矛盾对: {len(report.contradiction_pairs)}")
    lines.append(f"张力评分: {report.tension_score:.2f}")
    lines.append(f"生成时间: {report.generated_at.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("-" * 60)

    if not report.contradiction_pairs:
        lines.append("未发现矛盾对，病历一致性良好。")
    else:
        lines.append("矛盾对详情（按严重程度降序）:")
        lines.append("")
        for i, pair in enumerate(report.contradiction_pairs, 1):
            severity_bar = "★" * pair.severity + "☆" * (5 - pair.severity)
            lines.append(f"  [{i}] 矛盾对 ID: {pair.pair_id}")
            lines.append(f"      类型: {pair.contradiction_type} | 严重程度: {severity_bar} ({pair.severity}/5)")
            lines.append(f"      主张A: {pair.claim_a.subject} - {pair.claim_a.predicate} {pair.claim_a.details}")
            lines.append(f"      主张B: {pair.claim_b.subject} - {pair.claim_b.predicate} {pair.claim_b.details}")
            lines.append(f"      解释: {pair.explanation}")
            if pair.is_explainable:
                lines.append("      (可解释)")
            lines.append("")

    lines.append("=" * 60)
    return "\n".join(lines)


def load_tension_thresholds(file_path: str | Path) -> dict:
    """Load tension thresholds from a YAML file.

    Args:
        file_path: Path to the tension thresholds YAML file

    Returns:
        Dict with threshold definitions

    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If the YAML format is invalid
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Thresholds file not found: {file_path}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not data:
        raise ValueError("Invalid thresholds file: empty or invalid YAML")

    return data
