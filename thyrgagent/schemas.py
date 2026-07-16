"""Structured schemas for conversational ThyRGAgent state."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class CaseInput(BaseModel):
    image_dir: str | None = None
    image_paths: list[str] = Field(default_factory=list)


class Intent(BaseModel):
    message: str
    intent: str = "unknown"
    case_input: CaseInput = Field(default_factory=CaseInput)
    requires_human_confirmation: bool = False
    parameters: dict[str, Any] = Field(default_factory=dict)


class ToolTask(BaseModel):
    tool: str
    target: str | list[str]
    description: str = ""
    status: str = "pending"


class DiagnosticPlan(BaseModel):
    stages: list[dict[str, Any]] = Field(default_factory=list)


class EvidenceItem(BaseModel):
    source: str
    field: str
    value: Any
    detail: str = ""


class FactSet(BaseModel):
    gland: dict[str, Any] = Field(default_factory=dict)
    nodules: list[dict[str, Any]] = Field(default_factory=list)
    lymph_nodes: dict[str, Any] = Field(default_factory=dict)
    measurements: dict[str, Any] = Field(default_factory=dict)


class HumanAction(BaseModel):
    action: Literal["approve", "reject", "revise", "override", "continue"]
    node: str
    reason: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class ReportBundle(BaseModel):
    draft: str = ""
    final: str = ""
    evidence_trace: list[EvidenceItem] = Field(default_factory=list)
    warnings: list[dict[str, Any]] = Field(default_factory=list)
