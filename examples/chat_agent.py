"""Example: Multi-turn conversational agent with memory."""

from nexus_agent import Agent, Memory


def main():
    agent = Agent(
        name="PythonTutor",
        system_prompt=(
            "You are a friendly Python tutor. Keep your answers concise and "
            "use code examples when helpful. Remember context from the conversation."
        ),
        memory=Memory(max_messages=20),
    )

    print("Python Tutor (type 'quit' to exit)")
    print("=" * 40)

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if not user_input:
            continue

        response = agent.run(user_input)
        print(f"\nTutor: {response.content}")


if __name__ == "__main__":
    main()
