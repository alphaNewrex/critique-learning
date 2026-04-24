JSON_FORMAT_PREDICTIONS = "{\"choice\": 1}"
JSON_FORMAT_REFLECTIONS = '{\'correct_answer\': \'<correct_answer>\', \'local_reason\': \'Specific reasons why this answer is correct in this particular case.\', \'global_reason\': \'General reasons why this answer is correct that can be applied to other questions.\'}'
PROMPT_PREDICTION_INSTRUCTIONS = f"Please determine which of these options is a better answer to the following prompt, then give your answer as JSON in the format: {JSON_FORMAT_PREDICTIONS}. Respond only with JSON. The prompt and options are separated by ||."
PROMPT_SUMMARY_INSTRUCTIONS = (
            "Your job is to summarize a set of self-reflections made by some agent as they perform different instances of their task. "
            " For each instance you will be shown the output of the agent, followed by the reflections made by the agent after they were told the correct answer. "
            " Distill those critiques into a helpful summary of advice to the agent, paying particular attention to instances where the agent outputs an incorrect answer."
            " Produce your output in a form that can be used directly as instructions to the agent."
            " You should summarize the key points in these critiques. "
            " Be precise and concise.  Do not repeat yourself.\n"
        )
SYSTEM_PROMPT_INSTRUCTIONS = f'For each of the following questions, determine which of the two options is a better answer to the given prompt. Then give your answer as JSON in the format: {JSON_FORMAT_PREDICTIONS} where 1 represents the first option and 2 represents the second option. Respond only with JSON. The prompt and options are separated by ||.'
SYSTEM_PROMPT_BASE = "You are a helpful, wise, and knowledgeable assistant."

def prompt_template_base(row):
    return row['prompt']

def prompt_template_summary(row, summary):
    return prompt_template_base(row) + f"Here is some helpful advice that will help you make your decision. {summary}\n"

def prompt_template_reflections(row, truth):
    if row['y_pred'] == truth:
        prompt = f"The agent's response was right. The correct answer is {truth}. Explain why this is the correct answer, following the following JSON format: {JSON_FORMAT_REFLECTIONS}. Respond only with JSON."
    else:
        prompt = f"The agent's response was wrong. The correct answer is {truth}. Explain why this is the correct answer, following the following JSON format: {JSON_FORMAT_REFLECTIONS}. Respond only with JSON."
    return prompt
