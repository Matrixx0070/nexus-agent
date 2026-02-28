from __future__ import annotations

import json
from typing import Any

from nexus_agent.agent import Agent
from nexus_agent.llm import LLMClient
from nexus_agent.types import AgentResponse, Message


class Router:
    """Routes user requests to the most appropriate specialist agent."""

    def __init__(
        self,
        *,
        agents: list[Agent],
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        self.agents = {a.name: a for a in agents}
        self.model = model
        self._llm = LLMClient(api_key=api_key, base_url=base_url)

    def run(self, user_input: str) -> AgentResponse:
        """Route *user_input* to the best agent and return its response."""
        agent_descriptions = "\n".join(
            f"- {name}: {a.system_prompt}" for name, a in self.agents.items()
        )
        system = (
            "You are a router. Given the user's request, choose the best agent to handle it "
            "by calling the route_to_agent tool. Available agents:\n" + agent_descriptions
        )

        tool_schema = {
            "type": "function",
            "function": {
                "name": "route_to_agent",
                "description": "Route the user request to the most appropriate agent.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "agent_name": {
                            "type": "string",
                            "enum": list(self.agents.keys()),
                            "description": "Name of the agent to route to.",
                        },
                        "task": {
                            "type": "string",
                            "description": "The task to send to the selected agent.",
                        },
                    },
                    "required": ["agent_name", "task"],
                },
            },
        }

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_input},
        ]
        response = self._llm.chat(messages, model=self.model, tools=[tool_schema])

        if response.tool_calls:
            tc = response.tool_calls[0]
            args = json.loads(tc.arguments)
            agent_name = args.get("agent_name", "")
            task = args.get("task", user_input)

            agent = self.agents.get(agent_name)
            if agent is None:
                return AgentResponse(
                    content=f"Error: unknown agent '{agent_name}'",
                    messages=[],
                )
            return agent.run(task)

        # Fallback: model answered directly without routing
        return AgentResponse(
            content=response.content or "I couldn't determine which agent to use.",
            messages=[],
        )
