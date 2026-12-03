from critique_retrieval.prompts import one_example_prompt


def test_matches_the_papers_few_shot_prompt_at_k1():
    example = {"prompt": "Past?", "response": "resp", "reflection": "refl"}
    assert one_example_prompt("New?", example) == (
        "Here are some examples that may be useful:\n\n"
        "Example 1:\nQuestion: Past?\nAgent Response: resp\nReflection: refl\n\n"
        "\nHere is your final question. Make sure to learn from these past examples!\nNew?"
    )
