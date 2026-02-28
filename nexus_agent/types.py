from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ToolCallRecord(BaseModel):
    """Record of a single tool call requested by the model."""

    id: str
    name: str
    arguments: str  # JSON string


class Message(BaseModel):
    """Chat message compatible with the OpenAI API."""

    role: str
    content: str | None = None
    tool_calls: list[ToolCallRecord] | None = None
    tool_call_id: str | None = None

    def to_openai(self) -> dict[str, Any]:
        """Convert to an OpenAI-compatible message dict."""
        msg: dict[str, Any] = {"role": self.role}
        if self.content is not None:
            msg["content"] = self.content
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                for tc in self.tool_calls
            ]
        if self.tool_call_id is not None:
            msg["tool_call_id"] = self.tool_call_id
        return msg


class AgentResponse(BaseModel):
    """Final response from an agent run."""

    content: str
    messages: list[Message] = Field(default_factory=list)
