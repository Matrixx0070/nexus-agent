from __future__ import annotations

from nexus_agent.types import Message


class Memory:
    """Ordered conversation history with optional truncation."""

    def __init__(self, *, max_messages: int | None = None):
        self.max_messages = max_messages
        self._messages: list[Message] = []

    # -- Public API -------------------------------------------------------

    def add(self, message: Message) -> None:
        self._messages.append(message)
        self._truncate()

    def get_messages(self) -> list[Message]:
        return list(self._messages)

    def clear(self) -> None:
        self._messages.clear()

    def __len__(self) -> int:
        return len(self._messages)

    # -- Truncation -------------------------------------------------------

    def _truncate(self) -> None:
        if self.max_messages is None or len(self._messages) <= self.max_messages:
            return

        # Separate system messages (always preserved) from the rest
        system: list[Message] = [m for m in self._messages if m.role == "system"]
        non_system: list[Message] = [m for m in self._messages if m.role != "system"]

        keep = self.max_messages - len(system)
        if keep < 0:
            keep = 0
        non_system = non_system[-keep:]

        self._messages = system + non_system
