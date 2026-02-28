from __future__ import annotations

import json
from typing import Any

from nexus_agent.llm import LLMClient
from nexus_agent.memory import Memory
from nexus_agent.tool import Tool
from nexus_agent.types import AgentResponse, Message


class Agent:
    """Core agent that runs a ReAct-style tool-calling loop."""

    def __init__(
        self,
        *,
        name: str = "Agent",
        system_prompt: str = "You are a helpful assistant.",
        tools: list[Tool] | None = None,
        model: str = "gpt-4o-mini",
        memory: Memory | None = None,
        max_tool_rounds: int = 10,
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        self.name = name
        self.system_prompt = system_prompt
        self.tools = {t.name: t for t in (tools or [])}
        self.model = model
        self.memory = memory or Memory()
        self.max_tool_rounds = max_tool_rounds
        self._llm = LLMClient(api_key=api_key, base_url=base_url)

    # -- Public API -------------------------------------------------------

    def run(self, user_input: str) -> AgentResponse:
        """Send a user message and run the agent loop to completion."""
        # Ensure system prompt is present
        if not self.memory.get_messages() or self.memory.get_messages()[0].role != "system":
            self.memory.add(Message(role="system", content=self.system_prompt))

        self.memory.add(Message(role="user", content=user_input))

        tool_schemas = [t.schema() for t in self.tools.values()] or None

        for _ in range(self.max_tool_rounds):
            openai_msgs = [m.to_openai() for m in self.memory.get_messages()]
            assistant_msg = self._llm.chat(
                openai_msgs, model=self.model, tools=tool_schemas
            )
            self.memory.add(assistant_msg)

            if not assistant_msg.tool_calls:
                # No tool calls — final answer
                return AgentResponse(
                    content=assistant_msg.content or "",
                    messages=self.memory.get_messages(),
                )

            # Execute each tool call and feed results back
            for tc in assistant_msg.tool_calls:
                result = self._execute_tool(tc.name, tc.arguments)
                tool_msg = Message(role="tool", content=result, tool_call_id=tc.id)
                self.memory.add(tool_msg)

        # Exceeded max rounds — ask LLM for a final answer without tools
        openai_msgs = [m.to_openai() for m in self.memory.get_messages()]
        final_msg = self._llm.chat(openai_msgs, model=self.model)
        self.memory.add(final_msg)
        return AgentResponse(
            content=final_msg.content or "",
            messages=self.memory.get_messages(),
        )

    # -- Internals --------------------------------------------------------

    def _execute_tool(self, name: str, arguments_json: str) -> str:
        tool = self.tools.get(name)
        if tool is None:
            return json.dumps({"error": f"Unknown tool: {name}"})
        try:
            kwargs: dict[str, Any] = json.loads(arguments_json)
            return tool.execute(**kwargs)
        except Exception as exc:
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"})
