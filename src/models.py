"""Data models for medical record tension detection."""

from datetime import datetime
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class ClaimType(str, Enum):
    """Types of claims extracted from medical records."""
    SYMPTOM = "SYMPTOM"
    DIAGNOSIS = "DIAGNOSIS"
    SURGERY = "SURGERY"
    COMPLICATION = "COMPLICATION"
    NURSING_EVENT = "NURSING_EVENT"
    DISCHARGE_STATUS = "DISCHARGE_STATUS"
    OTHER = "OTHER"


class RecordType(str, Enum):
    """Types of medical record documents."""
    OPERATIVE_NOTE = "OPERATIVE_NOTE"
    NURSING_RECORD = "NURSING_RECORD"
    PROGRESS_NOTE = "PROGRESS_NOTE"
    DISCHARGE_SUMMARY = "DISCHARGE_SUMMARY"
    ORDER = "ORDER"
    LAB_RESULT = "LAB_RESULT"
    OTHER = "OTHER"


class DateTimeRange(BaseModel):
    """Represents a time range for a medical event."""
    start: datetime
    end: Optional[datetime] = None


class MedicalRecord(BaseModel):
    """Represents a medical record document."""
    record_id: str = Field(..., description="Unique identifier for the record")
    patient_id: str = Field(..., description="Patient identifier")
    record_type: RecordType = Field(..., description="Type of medical record")
    author: str = Field(..., description="Author of the record")
    record_datetime: datetime = Field(..., description="Datetime when record was created")
    content: str = Field(..., description="Original text content of the record")


class ExtractedClaim(BaseModel):
    """Represents a claim/fact extracted from a medical record."""
    claim_id: str = Field(..., description="Unique identifier for the claim")
    record_id: str = Field(..., description="Source record identifier")
    claim_type: ClaimType = Field(..., description="Type of claim")
    subject: str = Field(..., description="Subject of the claim (e.g., patient, organ)")
    predicate: str = Field(..., description="Predicate/action of the claim")
    details: str = Field(..., description="Additional details")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    datetime_range: Optional[DateTimeRange] = Field(None, description="Time range of the event")


class ContradictionPair(BaseModel):
    """Represents a pair of contradictory claims."""
    pair_id: str = Field(..., description="Unique identifier for the pair")
    claim_a: ExtractedClaim = Field(..., description="First claim")
    claim_b: ExtractedClaim = Field(..., description="Second claim")
    contradiction_type: str = Field(..., description="Type of contradiction")
    severity: int = Field(..., ge=1, le=5, description="Severity level 1-5")
    explanation: str = Field(..., description="Explanation of the contradiction")
    is_explainable: bool = Field(False, description="Whether the contradiction can be explained")


class TensionReport(BaseModel):
    """Aggregated tension report for a patient."""
    patient_id: str = Field(..., description="Patient identifier")
    total_records: int = Field(..., ge=0, description="Total number of records analyzed")
    total_claims: int = Field(..., ge=0, description="Total number of claims extracted")
    contradiction_pairs: list[ContradictionPair] = Field(default_factory=list, description="List of contradiction pairs")
    tension_score: float = Field(..., ge=0.0, description="Overall tension score")
    generated_at: datetime = Field(default_factory=datetime.now, description="Report generation time")
