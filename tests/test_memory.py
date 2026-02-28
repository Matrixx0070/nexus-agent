"""Tests for Memory truncation logic (no API key needed)."""

from nexus_agent import Memory, Message


class TestMemoryBasics:
    def test_add_and_get(self):
        mem = Memory()
        msg = Message(role="user", content="hello")
        mem.add(msg)
        assert len(mem) == 1
        assert mem.get_messages()[0].content == "hello"

    def test_clear(self):
        mem = Memory()
        mem.add(Message(role="user", content="hi"))
        mem.add(Message(role="assistant", content="hello"))
        mem.clear()
        assert len(mem) == 0

    def test_get_returns_copy(self):
        mem = Memory()
        mem.add(Message(role="user", content="hi"))
        msgs = mem.get_messages()
        msgs.append(Message(role="user", content="extra"))
        assert len(mem) == 1  # Original unchanged


class TestMemoryTruncation:
    def test_no_truncation_without_limit(self):
        mem = Memory()
        for i in range(100):
            mem.add(Message(role="user", content=f"msg {i}"))
        assert len(mem) == 100

    def test_truncation_keeps_limit(self):
        mem = Memory(max_messages=5)
        for i in range(10):
            mem.add(Message(role="user", content=f"msg {i}"))
        assert len(mem) == 5
        # Should keep the most recent messages
        assert mem.get_messages()[-1].content == "msg 9"

    def test_truncation_preserves_system(self):
        mem = Memory(max_messages=4)
        mem.add(Message(role="system", content="I am system"))
        for i in range(6):
            mem.add(Message(role="user", content=f"msg {i}"))
        assert len(mem) == 4
        msgs = mem.get_messages()
        # System message should always be first
        assert msgs[0].role == "system"
        assert msgs[0].content == "I am system"
        # The rest should be the most recent non-system messages
        non_system = [m for m in msgs if m.role != "system"]
        assert len(non_system) == 3
        assert non_system[-1].content == "msg 5"

    def test_multiple_system_messages_preserved(self):
        mem = Memory(max_messages=5)
        mem.add(Message(role="system", content="sys1"))
        mem.add(Message(role="system", content="sys2"))
        for i in range(10):
            mem.add(Message(role="user", content=f"msg {i}"))
        msgs = mem.get_messages()
        assert len(msgs) == 5
        system_msgs = [m for m in msgs if m.role == "system"]
        assert len(system_msgs) == 2
