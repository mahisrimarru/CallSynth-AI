"""Pydantic data models = the target dataset schema."""
from __future__ import annotations

from typing import Dict, List, Literal

from pydantic import BaseModel, Field


class Turn(BaseModel):
    speaker: Literal["agent", "customer"]
    text: str


class LLMConversation(BaseModel):
    """What we ask the LLM to return (metadata is added by our code)."""

    turns: List[Turn] = Field(
        description="Alternating agent/customer turns, starting with the agent greeting."
    )
    resolution: Literal["resolved", "escalated", "pending"]


class Conversation(BaseModel):
    """One labeled synthetic transcript."""

    conversation_id: str
    intent: str
    scenario: str
    persona: str
    source: str  # "mock" or the LLM model name
    entities: Dict[str, str]
    resolution: str
    turns: List[Turn]

    def customer_text(self) -> str:
        return " ".join(t.text for t in self.turns if t.speaker == "customer")

    def full_text(self) -> str:
        return " ".join(t.text for t in self.turns)

    def transcript(self) -> str:
        return "\n".join(f"{t.speaker.capitalize()}: {t.text}" for t in self.turns)
