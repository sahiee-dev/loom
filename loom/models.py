"""Core data models shared across agents, memory, and the orchestrator."""

from __future__ import annotations

import time
import uuid
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


class TaskStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    PASSED = "passed"
    FAILED = "failed"
    ABANDONED = "abandoned"


class SubTask(BaseModel):
    id: str = Field(default_factory=_new_id)
    description: str
    kind: str = "code"  # code | research | review
    depends_on: list[str] = Field(default_factory=list)
    status: TaskStatus = TaskStatus.PENDING
    attempts: int = 0


class Plan(BaseModel):
    goal: str
    subtasks: list[SubTask]
    session_id: str = Field(default_factory=_new_id)
    created_at: float = Field(default_factory=time.time)

    def ready_tasks(self) -> list[SubTask]:
        done = {t.id for t in self.subtasks if t.status == TaskStatus.PASSED}
        return [
            t
            for t in self.subtasks
            if t.status == TaskStatus.PENDING and all(d in done for d in t.depends_on)
        ]

    def is_complete(self) -> bool:
        return all(t.status in (TaskStatus.PASSED, TaskStatus.ABANDONED) for t in self.subtasks)


class CodeArtifact(BaseModel):
    subtask_id: str
    code: str
    language: str = "python"
    revision: int = 1


class ExecutionResult(BaseModel):
    subtask_id: str
    success: bool
    stdout: str = ""
    stderr: str = ""
    duration_s: float = 0.0
    tests_passed: int = 0
    tests_total: int = 0


class ReviewVerdict(BaseModel):
    subtask_id: str
    approved: bool
    reasons: list[str] = Field(default_factory=list)
    suggested_fix: Optional[str] = None


class MemoryRecord(BaseModel):
    id: str = Field(default_factory=_new_id)
    session_id: str
    text: str
    kind: str = "decision"  # decision | error | fact
    embedding: Optional[list[float]] = None
    created_at: float = Field(default_factory=time.time)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentMessage(BaseModel):
    role: str  # planner | coder | reviewer | memory
    content: str
    subtask_id: Optional[str] = None
