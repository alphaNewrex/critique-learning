"""The answering prompts from the paper's pipeline."""

SYSTEM_PROMPT = "You are a helpful, wise, and knowledgeable assistant."
SCORING_QUESTION = "Will this past example help the agent answer the new question correctly?"


def no_memory_prompt(question: str) -> str:
    return question


def examples_prompt(question: str, examples: list[dict]) -> str:
    """The paper's few-shot prompt with critiques, for any number of examples."""
    shown = "".join(
        f"Example {i}:\n"
        f"Question: {example['prompt']}\n"
        f"Agent Response: {example['response']}\n"
        f"Reflection: {example['reflection']}\n"
        "\n"
        for i, example in enumerate(examples, 1)
    )
    return (
        "Here are some examples that may be useful:\n\n"
        f"{shown}"
        "\nHere is your final question. Make sure to learn from these past examples!\n"
        f"{question}"
    )


def one_example_prompt(question: str, example: dict) -> str:
    return examples_prompt(question, [example])


def pair_text(question: str, example: dict) -> str:
    """The text a scoring model reads for one question and example pair."""
    return (
        f"New question: {question}\n\n"
        f"Past question: {example['prompt']}\n"
        f"Agent response: {example['response']}\n"
        f"Reflection: {example['reflection']}"
    )
