"""Pydantic request/response models for the intent API."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1, description="User message from Canvas")
    current_mode: Literal["ask", "agent"] = Field(
        ...,
        description="Current Canvas mode toggle (ask = plan/explain, agent = execute)",
    )


class ClassifyResponse(BaseModel):
    label: Literal["ask", "agent"]
    prob_agent: float = Field(..., ge=0.0, le=1.0)
    zone: Literal["confident_ask", "ambiguous", "confident_agent"]
    nudge_to: Optional[Literal["ask", "agent"]] = Field(
        None,
        description="Suggested mode switch for Canvas UI, or null to stay silent",
    )


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    version: str
