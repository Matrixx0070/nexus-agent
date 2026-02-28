"""Example: Agent with calculator and weather tools."""

from nexus_agent import Agent, tool


@tool
def calculate(expression: str) -> str:
    """Evaluate a math expression.

    Args:
        expression: A Python math expression to evaluate.
    """
    result = eval(expression)  # noqa: S307 — demo only
    return f"{expression} = {result}"


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city.

    Args:
        city: The city name to look up weather for.
    """
    # Fake weather data for demonstration
    weather = {
        "new york": "72°F, Partly Cloudy",
        "london": "58°F, Rainy",
        "tokyo": "80°F, Sunny",
    }
    return weather.get(city.lower(), f"Weather data not available for {city}")


def main():
    agent = Agent(
        name="ToolAgent",
        system_prompt="You are a helpful assistant with access to a calculator and weather lookup.",
        tools=[calculate, get_weather],
    )

    questions = [
        "What is 47 * 23 + 19?",
        "What's the weather like in Tokyo?",
        "If it's 80°F in Tokyo and 58°F in London, what's the temperature difference?",
    ]

    for q in questions:
        print(f"\n{'='*60}")
        print(f"User: {q}")
        response = agent.run(q)
        print(f"Agent: {response.content}")


if __name__ == "__main__":
    main()
