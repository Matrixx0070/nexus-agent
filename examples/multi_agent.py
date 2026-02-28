"""Example: Router with specialist agents."""

from nexus_agent import Agent, Router, tool


@tool
def run_python(code: str) -> str:
    """Execute Python code and return the output.

    Args:
        code: Python code to execute.
    """
    try:
        result = eval(code)  # noqa: S307 — demo only
        return str(result)
    except SyntaxError:
        exec_globals: dict = {}
        exec(code, exec_globals)  # noqa: S102 — demo only
        return str(exec_globals.get("result", "Code executed successfully."))


coder = Agent(
    name="Coder",
    system_prompt="You are an expert Python programmer. Write and execute code to solve problems.",
    tools=[run_python],
)

writer = Agent(
    name="Writer",
    system_prompt="You are a skilled writer. Help with writing, editing, and content creation.",
)

researcher = Agent(
    name="Researcher",
    system_prompt="You are a knowledgeable researcher. Answer factual questions and explain concepts clearly.",
)


def main():
    router = Router(agents=[coder, writer, researcher])

    queries = [
        "Write a haiku about programming",
        "What is the factorial of 12?",
        "Explain how photosynthesis works in simple terms",
    ]

    for q in queries:
        print(f"\n{'='*60}")
        print(f"User: {q}")
        response = router.run(q)
        print(f"Response: {response.content}")


if __name__ == "__main__":
    main()
