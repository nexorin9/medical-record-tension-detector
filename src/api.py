"""FastAPI Web service for medical record tension detection.

Provides REST API endpoints for:
- POST /analyze: Single patient tension analysis
- POST /analyze/batch: Batch patient analysis
- GET /patients/{patient_id}/records: Query patient records (mock data)
- GET/PUT/POST/DELETE /contradiction-rules: CRUD for contradiction detection rules
- GET /health: Health check
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .contradiction_engine import CONTRADICTION_RULES, ContradictionRule, load_rules_from_yaml
from .models import (
    ClaimType,
    MedicalRecord,
    TensionReport,
)
from .pipeline import AnalysisConfig, PipelineStatus, run_analysis_pipeline

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pydantic Request/Response Models
# ---------------------------------------------------------------------------


class AnalyzeRequest(BaseModel):
    """Request body for single patient analysis."""
    patient_id: str = Field(..., description="Patient identifier")
    records: list[MedicalRecord] = Field(..., description="List of medical records to analyze")
    enable_llm_detection: bool = Field(default=True, description="Enable LLM-based contradiction detection")
    llm_model: str = Field(default="gpt-4o-mini", description="LLM model to use")
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    time_window_hours: int = Field(default=72, ge=1, le=168)
    rules_file: Optional[str] = Field(default=None, description="Path to custom rules YAML")


class BatchAnalyzeRequest(BaseModel):
    """Request body for batch patient analysis."""
    patients: list[AnalyzeRequest] = Field(..., description="List of patient analysis requests")
    max_workers: int = Field(default=3, ge=1, le=10, description="Max parallel workers")


class BatchAnalyzeItem(BaseModel):
    """Single patient item in batch request."""
    patient_id: str
    records: list[MedicalRecord]


class ContradictionRuleInput(BaseModel):
    """Input model for creating/updating a contradiction rule."""
    rule_id: Optional[str] = Field(default=None, description="Rule ID (auto-generated if not provided)")
    name: str = Field(..., description="Human-readable rule name")
    pattern_a: str = Field(..., description="Regex pattern for claim A")
    pattern_b: str = Field(..., description="Regex pattern for claim B")
    claim_type_a: Optional[str] = Field(default=None, description="Required claim type for A (e.g., COMPLICATION)")
    claim_type_b: Optional[str] = Field(default=None, description="Required claim type for B")
    contradiction_type: str = Field(default="semantic", description="Type of contradiction")
    severity: int = Field(default=3, ge=1, le=5)
    description: str = Field(default="")
    enabled: bool = Field(default=True)


class ContradictionRuleResponse(BaseModel):
    """Response model for a contradiction rule."""
    rule_id: str
    name: str
    pattern_a: str
    pattern_b: str
    claim_type_a: Optional[str] = None
    claim_type_b: Optional[str] = None
    contradiction_type: str
    severity: int
    description: str
    enabled: bool


class BatchSummary(BaseModel):
    """Summary response for batch analysis."""
    total_patients: int
    total_contradictions: int
    avg_tension_score: float
    patients: list[dict[str, Any]]
    generated_at: datetime


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    timestamp: datetime
    version: str = "1.0.0"


# ---------------------------------------------------------------------------
# In-memory rule store (mutable at runtime)
# ---------------------------------------------------------------------------

_active_rules: list[ContradictionRule] = []


def _get_active_rules() -> list[ContradictionRule]:
    """Return active rules, loading from default + configured file if any."""
    if _active_rules:
        return _active_rules
    return list(CONTRADICTION_RULES)


def _sync_rules() -> None:
    """Sync active rules from default rules and config file."""
    global _active_rules
    _active_rules = list(CONTRADICTION_RULES)
    config_path = Path(__file__).parent.parent / "config" / "contradiction_rules.yaml"
    if config_path.exists():
        try:
            loaded = load_rules_from_yaml(str(config_path))
            # Merge: add custom rules that don't override built-ins
            existing_ids = {r.rule_id for r in _active_rules}
            for rule in loaded:
                if rule.rule_id not in existing_ids:
                    _active_rules.append(rule)
        except Exception as e:
            logger.warning(f"Failed to load custom rules from {config_path}: {e}")


# ---------------------------------------------------------------------------
# Mock patient data store
# ---------------------------------------------------------------------------

_mock_patients: dict[str, list[dict[str, Any]]] = {}


def _load_mock_data() -> None:
    """Load sample data into mock store."""
    import json as _json

    sample_path = Path(__file__).parent.parent / "data" / "sample_contradiction.json"
    if sample_path.exists():
        try:
            with open(sample_path, "r", encoding="utf-8") as f:
                data = _json.load(f)
            # Handle both list format and dict with "records" key
            records = data if isinstance(data, list) else data.get("records", [])
            if records:
                pid = records[0].get("patient_id", "P001") if isinstance(records[0], dict) else "P001"
                _mock_patients[pid] = records
                _mock_patients["P001"] = records
                _mock_patients["CONTRA-P001"] = records
        except Exception as e:
            logger.warning(f"Failed to load mock data: {e}")


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="病历张力检测 API",
    description="LLM驱动的电子病历矛盾检测服务",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize on startup
@app.on_event("startup")
async def startup_event():
    _sync_rules()
    _load_mock_data()
    logger.info("API started, rules synchronized")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Health check endpoint."""
    return HealthResponse(status="ok", timestamp=datetime.now())


@app.post("/analyze", response_model=TensionReport, tags=["Analysis"])
async def analyze_patient(request: AnalyzeRequest) -> TensionReport:
    """Analyze tension for a single patient.

    Input: patient_id + list of medical records.
    Output: TensionReport with contradiction pairs and tension score.
    """
    # Build a minimal LLM client stub (no real API calls in API mode)
    # The pipeline will skip LLM detection if client is None
    llm_client = None  # Real implementation would use openai client here

    config = AnalysisConfig(
        llm_client=llm_client,
        llm_model=request.llm_model,
        llm_temperature=request.llm_temperature,
        enable_llm_detection=request.enable_llm_detection and llm_client is not None,
        time_window_hours=request.time_window_hours,
        rules_file=request.rules_file,
    )

    def progress_callback(status: PipelineStatus):
        logger.info(
            f"[{status.patient_id}] Step: {status.current_step}, "
            f"claims: {status.claims_extracted}, "
            f"contradictions: {status.rule_contradictions + status.llm_contradictions}"
        )

    config.progress_callback = progress_callback

    try:
        report = run_analysis_pipeline(
            patient_id=request.patient_id,
            records=request.records,
            config=config,
        )
        return report
    except Exception as e:
        logger.error(f"Analysis failed for patient {request.patient_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.post("/analyze/batch", response_model=BatchSummary, tags=["Analysis"])
async def analyze_batch(request: BatchAnalyzeRequest) -> BatchSummary:
    """Batch analyze multiple patients.

    Input: List of patient analysis requests.
    Output: BatchSummary with per-patient results and ranking.
    """
    total_contradictions = 0
    tension_scores: list[float] = []
    patient_results: list[dict[str, Any]] = []

    for item in request.patients:
        llm_client = None

        config = AnalysisConfig(
            llm_client=llm_client,
            llm_model="gpt-4o-mini",
            llm_temperature=0.1,
            enable_llm_detection=False,  # Batch mode: rule-based only for speed
            time_window_hours=72,
        )

        try:
            report = run_analysis_pipeline(
                patient_id=item.patient_id,
                records=item.records,
                config=config,
            )
            n_contras = len(report.contradiction_pairs)
            total_contradictions += n_contras
            tension_scores.append(report.tension_score)

            patient_results.append({
                "patient_id": item.patient_id,
                "tension_score": report.tension_score,
                "total_records": report.total_records,
                "total_claims": report.total_claims,
                "contradiction_count": n_contras,
                "severity_breakdown": {
                    f"severity_{i}": sum(1 for p in report.contradiction_pairs if p.severity == i)
                    for i in range(1, 6)
                },
            })
        except Exception as e:
            logger.warning(f"Batch item {item.patient_id} failed: {e}")
            patient_results.append({
                "patient_id": item.patient_id,
                "tension_score": 0.0,
                "total_records": len(item.records),
                "total_claims": 0,
                "contradiction_count": 0,
                "error": str(e),
            })

    # Sort by tension score descending
    patient_results.sort(key=lambda x: x.get("tension_score", 0.0), reverse=True)

    avg_score = sum(tension_scores) / len(tension_scores) if tension_scores else 0.0

    return BatchSummary(
        total_patients=len(request.patients),
        total_contradictions=total_contradictions,
        avg_tension_score=round(avg_score, 2),
        patients=patient_results,
        generated_at=datetime.now(),
    )


@app.get("/patients/{patient_id}/records", response_model=list[MedicalRecord], tags=["Patients"])
async def get_patient_records(patient_id: str) -> list[MedicalRecord]:
    """Query all records for a given patient (mock data).

    In production, this would connect to the hospital EMR system.
    Currently returns sample data loaded from data/sample_contradiction.json.
    """
    if patient_id in _mock_patients:
        records_data = _mock_patients[patient_id]
        try:
            return [MedicalRecord(**r) for r in records_data]
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to parse records: {e}")

    # Return empty list for unknown patients (not an error)
    return []


@app.get("/contradiction-rules", response_model=list[ContradictionRuleResponse], tags=["Rules"])
async def list_rules(
    enabled_only: Annotated[bool, Query(description="Filter to only enabled rules")] = False,
) -> list[ContradictionRuleResponse]:
    """List all contradiction detection rules."""
    rules = _get_active_rules()
    if enabled_only:
        rules = [r for r in rules if r.enabled]
    return [
        ContradictionRuleResponse(
            rule_id=r.rule_id,
            name=r.name,
            pattern_a=r.pattern_a,
            pattern_b=r.pattern_b,
            claim_type_a=r.claim_type_a.value if r.claim_type_a else None,
            claim_type_b=r.claim_type_b.value if r.claim_type_b else None,
            contradiction_type=r.contradiction_type,
            severity=r.severity,
            description=r.description,
            enabled=r.enabled,
        )
        for r in rules
    ]


@app.post("/contradiction-rules", response_model=ContradictionRuleResponse, status_code=201, tags=["Rules"])
async def create_rule(rule: ContradictionRuleInput) -> ContradictionRuleResponse:
    """Add a new contradiction detection rule."""
    global _active_rules

    # Determine rule_id
    rule_id = rule.rule_id or f"CUSTOM{len(_active_rules) + 1:03d}"

    # Check for duplicate
    if any(r.rule_id == rule_id for r in _active_rules):
        raise HTTPException(status_code=409, detail=f"Rule with ID '{rule_id}' already exists")

    # Parse claim types
    claim_type_a = None
    claim_type_b = None
    if rule.claim_type_a:
        try:
            claim_type_a = ClaimType(rule.claim_type_a)
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid claim_type_a: {rule.claim_type_a}")
    if rule.claim_type_b:
        try:
            claim_type_b = ClaimType(rule.claim_type_b)
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid claim_type_b: {rule.claim_type_b}")

    new_rule = ContradictionRule(
        rule_id=rule_id,
        name=rule.name,
        pattern_a=rule.pattern_a,
        pattern_b=rule.pattern_b,
        claim_type_a=claim_type_a,
        claim_type_b=claim_type_b,
        contradiction_type=rule.contradiction_type,
        severity=rule.severity,
        description=rule.description,
        enabled=rule.enabled,
    )

    _active_rules.append(new_rule)
    logger.info(f"Created new rule: {rule_id} - {rule.name}")

    return ContradictionRuleResponse(
        rule_id=new_rule.rule_id,
        name=new_rule.name,
        pattern_a=new_rule.pattern_a,
        pattern_b=new_rule.pattern_b,
        claim_type_a=new_rule.claim_type_a.value if new_rule.claim_type_a else None,
        claim_type_b=new_rule.claim_type_b.value if new_rule.claim_type_b else None,
        contradiction_type=new_rule.contradiction_type,
        severity=new_rule.severity,
        description=new_rule.description,
        enabled=new_rule.enabled,
    )


@app.put("/contradiction-rules/{rule_id}", response_model=ContradictionRuleResponse, tags=["Rules"])
async def update_rule(rule_id: str, rule: ContradictionRuleInput) -> ContradictionRuleResponse:
    """Update an existing contradiction detection rule."""
    global _active_rules

    idx = None
    for i, r in enumerate(_active_rules):
        if r.rule_id == rule_id:
            idx = i
            break

    if idx is None:
        raise HTTPException(status_code=404, detail=f"Rule '{rule_id}' not found")

    # Parse claim types
    claim_type_a = None
    claim_type_b = None
    if rule.claim_type_a:
        try:
            claim_type_a = ClaimType(rule.claim_type_a)
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid claim_type_a: {rule.claim_type_a}")
    if rule.claim_type_b:
        try:
            claim_type_b = ClaimType(rule.claim_type_b)
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid claim_type_b: {rule.claim_type_b}")

    updated = ContradictionRule(
        rule_id=rule_id,
        name=rule.name,
        pattern_a=rule.pattern_a,
        pattern_b=rule.pattern_b,
        claim_type_a=claim_type_a,
        claim_type_b=claim_type_b,
        contradiction_type=rule.contradiction_type,
        severity=rule.severity,
        description=rule.description,
        enabled=rule.enabled,
    )

    _active_rules[idx] = updated
    logger.info(f"Updated rule: {rule_id} - {rule.name}")

    return ContradictionRuleResponse(
        rule_id=updated.rule_id,
        name=updated.name,
        pattern_a=updated.pattern_a,
        pattern_b=updated.pattern_b,
        claim_type_a=updated.claim_type_a.value if updated.claim_type_a else None,
        claim_type_b=updated.claim_type_b.value if updated.claim_type_b else None,
        contradiction_type=updated.contradiction_type,
        severity=updated.severity,
        description=updated.description,
        enabled=updated.enabled,
    )


@app.delete("/contradiction-rules/{rule_id}", status_code=204, tags=["Rules"])
async def delete_rule(rule_id: str) -> None:
    """Delete a contradiction detection rule."""
    global _active_rules

    # Prevent deletion of built-in rules
    built_in_ids = {r.rule_id for r in CONTRADICTION_RULES}
    if rule_id in built_in_ids:
        raise HTTPException(status_code=403, detail="Cannot delete built-in rules")

    original_len = len(_active_rules)
    _active_rules = [r for r in _active_rules if r.rule_id != rule_id]

    if len(_active_rules) == original_len:
        raise HTTPException(status_code=404, detail=f"Rule '{rule_id}' not found")

    logger.info(f"Deleted rule: {rule_id}")


# ---------------------------------------------------------------------------
# SSE Streaming endpoint (optional enhancement)
# ---------------------------------------------------------------------------

@app.get("/analyze/stream", tags=["Analysis"])
async def analyze_stream(
    patient_id: str = Query(...),
    records_json: str = Query(..., description="JSON-encoded list of MedicalRecord objects"),
):
    """Stream analysis progress via Server-Sent Events.

    Note: This is a simplified implementation that returns results in one go.
    Real streaming would require async LLM calls with progress callbacks.
    """
    import json

    try:
        records_data = json.loads(records_json)
        records = [MedicalRecord(**r) for r in records_data]
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid records JSON: {e}")

    llm_client = None
    config = AnalysisConfig(
        llm_client=llm_client,
        enable_llm_detection=False,
    )

    async def event_generator():
        # Send SSE formatted events
        yield f"event: start\ndata: Starting analysis for patient {patient_id}\n\n"
        yield "event: step\ndata: claim_extraction\n\n"
        yield "event: step\ndata: candidate_pair_generation\n\n"
        yield "event: step\ndata: rule_detection\n\n"
        yield "event: step\ndata: report_aggregation\n\n"

        report = run_analysis_pipeline(patient_id, records, config)
        yield f"event: done\ndata: Tension score: {report.tension_score}\n\n"
        yield f"event: result\ndata: {report.model_dump_json()}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
