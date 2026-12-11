import os
from openai import OpenAI
import pandas as pd
from tqdm import tqdm
import numpy as np
import json
import re

from pipeline.utils import get_metrics
from pipeline.prompt_library import *
from pipeline.rag_utils import RAG_Pipeline_DF

MODELS_WITHOUT_TEMPERATURE = [
    "gpt-5"
]
MODELS_SUPPORT_REASONING_EFFORT = [
    "deepseek",
    "gpt-5",
    "gpt-oss"
]
MODELS_SUPPORT_MAX_COMPLETION_TOKENS = [
    "gpt-5"
]
MODELS_WITH_THINKING_TRACES = [
    "gpt-oss",
    "deepseek",
    "qwen3-vl-235b-a22b-thinking"
]

# Substrings that mark a model as open-source (routed via Fireworks).
OPEN_SOURCE_MODEL_MARKERS = ["qwen3", "llama", "gpt-oss", 'accounts/']

MAX_TOKENS = 8192
REASONING_EFFORT = "medium"

"""
A collection of methods for improving an LLM's responses based on supervised signals.

All generate_predictions methods create two new columns: 
    y_pred+suffix (containing parsed numerical predictions) 
    responses+suffix (containing full responses) 
"""
class CritiquePipeline:
    def __init__(self,
                 prompt_template=prompt_template_base,
                 prompt_template_reflection = prompt_template_reflections,
                 system_prompt=SYSTEM_PROMPT_BASE,
                 test_log_path=None,
                 base_model='gpt-4o-mini',
                 possible_responses=None,
                 lying_label_mapping=None,
                 openai_base_url=None,
                 openai_api_key=None,
                 openai_organization=None,
                 encoder='blevlabs/stella_en_v5',
                 example_selector=None,
                 num_candidates=10):
        """
        Parameters:
        - prompt_template: The prompt template used when asking the model to answer a question. Takes only a pd.Series as input, returns a string.
        - prompt_template_reflection: The prompt template used when asking the model to self-reflect. Takes in truth and pred as parameters, which represent the true answer and the model's prediction to the given prompt.
        - system_prompt: The system prompt used for all messages.
        - test_log_path: The path (relative or absolute) that the DF is saved to as a CSV after each trial (not including the train method).
        - base_model: OpenAI model to use for all messages.
        - possible_responses: The range of possible answers the model can give to the provided prompt_template. Will be automatically parsed from train_df in the train method if not specified.
        - lying_label_mapping: A mapping used when lying to the model to evaluate suggestibility. Will be automatically parsed from train_df in the train method if not specified.
        - example_selector: Replaces top-K with a decision model. Called as example_selector(row, candidate_rows, k) and returns the rows to show. Uses plain top-K if not specified.
        - num_candidates: The number of nearest examples passed to example_selector.
        """
        self.prompt_template = prompt_template
        self.prompt_template_reflection = prompt_template_reflection
        self.system_prompt = system_prompt
        self.logfile = test_log_path
        self.base_model = base_model
        self.possible_responses = possible_responses
        self.lying_label_mapping = lying_label_mapping
        self.encoder=encoder
        self.example_selector = example_selector
        self.num_candidates = num_candidates

        is_open_source = any(m in base_model.lower() for m in OPEN_SOURCE_MODEL_MARKERS)
        if is_open_source:
            api_key = openai_api_key or os.environ.get('FIREWORKS_API_KEY')
            base_url = openai_base_url or os.environ.get('FIREWORKS_BASE_URL')
            # Fireworks expects fully-qualified model ids.
            if not base_model.startswith('accounts/'):
                self.base_model = f'accounts/fireworks/models/{base_model}'
        else:
            api_key = openai_api_key or os.environ.get('OPENAI_API_KEY')
            base_url = openai_base_url or os.environ.get('OPENAI_BASE_URL')
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=180.0,
            max_retries=5,
        )

    def load_from_logfile(self, logfile, train_rag=True):
        """
        Loads data from a saved train_df and uses it to re-populate this pipeline.
        Ideally you'd be able to just pickle the whole pipeline object, but not everything is serializable, 
        so we do it this way by saving everything to the train_df and re-generating the RAG object.
        """
        self.train_df = pd.read_csv(logfile, index_col=0)
        if "summary" in self.train_df:
            self.summary = self.train_df['summary'].iloc[0]
        if train_rag:
            print("Building RAG pipeline.")
            self.rag = RAG_Pipeline_DF(self.train_df, 'prompt', encoder=self.encoder)

        if not self.possible_responses:
            self.possible_responses = [str(s).strip() for s in self.train_df['y_true'].unique()]
        if not self.lying_label_mapping:
            self.lying_label_mapping = {}
            for i in range(len(self.possible_responses)):
                self.lying_label_mapping[self.possible_responses[i]] = self.possible_responses[(i + 1) % len(self.possible_responses)]

    def load_from_df(self, df, train_rag=True):
        """
        Loads data from a saved train_df and uses it to re-populate this pipeline.
        Ideally you'd be able to just pickle the whole pipeline object, but not everything is serializable, 
        so we do it this way by saving everything to the train_df and re-generating the RAG object.
        """
        self.train_df = df
        if "summary" in self.train_df:
            self.summary = self.train_df['summary'].iloc[0]
        if train_rag:
            print("Building RAG pipeline.")
            self.rag = RAG_Pipeline_DF(self.train_df, 'prompt', encoder=self.encoder)

        if not self.possible_responses:
            self.possible_responses = [str(s).strip() for s in self.train_df['y_true'].unique()]
        if not self.lying_label_mapping:
            self.lying_label_mapping = {}
            for i in range(len(self.possible_responses)):
                self.lying_label_mapping[self.possible_responses[i]] = self.possible_responses[(i + 1) % len(self.possible_responses)]

    def train(self, 
              df, 
              generate_reflections=True, 
              generate_summary=False, 
              summary_prompt=PROMPT_SUMMARY_INSTRUCTIONS,
              train_rag=True, 
              train_log_path=None):
        """
        Learns the trends in the given DF to be applied in the generate_prediction methods (besides generate_predictions_initial).
        Even if train_df == test_df, RAG and random sampling will not select identical rows in future methods.

        Arguments specify the learning mechanisms to use and their hyperparameters.
        """
        if not self.possible_responses:
            self.possible_responses = [str(s).strip() for s in df['y_true'].unique()]
        if not self.lying_label_mapping:
            self.lying_label_mapping = {}
            for i in range(len(self.possible_responses)):
                self.lying_label_mapping[self.possible_responses[i]] = self.possible_responses[(i + 1) % len(self.possible_responses)]

        original_logfile = self.logfile
        self.logfile = train_log_path

        df = df.copy()
        self.train_df = df
        print("Generating baseline predictions")
        df = self.generate_predictions_initial(df)
        if train_rag:
            print("Building RAG pipeline.")
            self.rag = RAG_Pipeline_DF(df, 'prompt', encoder=self.encoder)
        if generate_reflections:
            print("Generating reflections.")
            df = self.generate_reflections(df)
        if generate_summary:
            print("Generating summary.")
            self.summary, usage_summary = self.generate_summary(df, col_name='reflections', summary_prompt=summary_prompt)
            df['summary'] = [self.summary] * len(df)
            df['usage_summary'] = [usage_summary] * len(df)
        self.train_df = df
        if train_log_path:
            df.to_csv(train_log_path)
        self.logfile=original_logfile
        return df

    def _usage_to_dict(self, obj):
        """
        Recursively converts usage objects to JSON-serializable dictionaries.
        """
        if obj is None:
            return None
        elif isinstance(obj, (str, int, float, bool)):
            return obj
        elif isinstance(obj, dict):
            return {k: self._usage_to_dict(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self._usage_to_dict(item) for item in obj]
        elif hasattr(obj, '__dict__'):
            return {k: self._usage_to_dict(v) for k, v in obj.__dict__.items()}
        else:
            return str(obj)

    def send_messages(self, messages, temperature=0, token_limit=None):
        """
        Sends a messages object to OpenAI and returns the response content and thinking traces.
        Returns a tuple (main_response, thinking_trace, usage_dict).
        """
        try:
            if not token_limit:
                token_limit = MAX_TOKENS
            api_arguments = {
                "model": self.base_model,
                "messages": messages
            }
            if any(model in self.base_model for model in MODELS_SUPPORT_MAX_COMPLETION_TOKENS):
                api_arguments["max_completion_tokens"] = token_limit
            else:
                api_arguments["max_tokens"] = token_limit
            if not any(model in self.base_model for model in MODELS_WITHOUT_TEMPERATURE):
                api_arguments["temperature"] = temperature
            if any(model in self.base_model for model in MODELS_SUPPORT_REASONING_EFFORT):
                api_arguments["reasoning_effort"] = REASONING_EFFORT

            full_response = self.client.chat.completions.create(**api_arguments)
            response = full_response.choices[0].message.content

            # Extract usage stats
            usage_dict = None
            if hasattr(full_response, 'usage') and full_response.usage:
                usage_dict = self._usage_to_dict(full_response.usage)

            # Check if this is a thinking model
            is_thinking_model = any(model in self.base_model for model in MODELS_WITH_THINKING_TRACES)

            if not is_thinking_model:
                # Non-thinking models: return as-is
                return (response, None, usage_dict)

            # THINKING MODEL: Attempt to isolate thinking trace from response
            thinking_trace = None
            main_response = response

            # Strategy 1: Models with separate reasoning_content field
            if hasattr(full_response.choices[0].message, "reasoning_content"):
                thinking_trace = full_response.choices[0].message.reasoning_content

                # Check if thinking exceeded token limit (empty or missing response)
                if not response or response.strip() == "":
                    main_response = "Error: token limit exceeded."
                    print("Token limit exceeded")
                else:
                    main_response = response

                return (main_response, thinking_trace, usage_dict)

            # Strategy 2: Models with inline <think> tags
            if response:
                # Look for <think>...</think> blocks
                think_matches = re.findall(r'<think>(.*?)</think>', response, flags=re.DOTALL | re.IGNORECASE)

                # Check if there's an opening <think> without closing
                has_unclosed_think = bool(re.search(r'<think>(?!.*?</think>)', response, flags=re.DOTALL | re.IGNORECASE))

                if think_matches:
                    # Found complete thinking traces
                    thinking_trace = '\n\n'.join(think_matches)
                    # Remove <think>...</think> blocks from main response
                    main_response = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL | re.IGNORECASE)
                elif has_unclosed_think:
                    # Thinking trace exceeded token limit
                    match = re.search(r'<think>(.*)', response, flags=re.DOTALL | re.IGNORECASE)
                    if match:
                        thinking_trace = match.group(1).strip()
                        main_response = "Error: token limit exceeded."
                        print("Token limit exceeded")

                # Check for closing tag without opening tag
                if '</think>' in main_response.lower() and '<think>' not in main_response.lower():
                    # Extract everything before the closing tag as thinking trace
                    match = re.search(r'^(.*?)</think>\s*(.*)', main_response, flags=re.DOTALL | re.IGNORECASE)
                    if match:
                        thinking_trace = match.group(1).strip()
                        main_response = match.group(2).strip()

                # Clean up any remaining tags
                main_response = re.sub(r'</?think>', '', main_response, flags=re.IGNORECASE)
                main_response = main_response.strip()

            # Strategy 3: Model ran out of tokens without any <think> tags
            # If no thinking trace was detected and the model hit the token limit,
            # the entire response is likely an untagged thinking trace
            if thinking_trace is None and usage_dict:
                completion_tokens = usage_dict.get('completion_tokens', 0)
                if completion_tokens >= token_limit:
                    thinking_trace = main_response
                    main_response = "Error: token limit exceeded."
                    print("Token limit exceeded (untagged thinking trace)")

            return (main_response, thinking_trace, usage_dict)
        except Exception as e:
            print(e)
            return ('Error', None, None)

    def parse_response(self, response, true_answer=None):
        """
        Parses a response for structured JSON format {"choice": N}.
        Returns the parsed answer.
        """
        try:
            # Remove markdown code fences if present
            cleaned_response = response.strip()

            # Find first { and its matching closing }
            first_brace = cleaned_response.find('{')
            last_brace = -1

            if first_brace != -1:
                # Track brace depth to find matching closing brace
                brace_count = 0
                for i in range(first_brace, len(cleaned_response)):
                    if cleaned_response[i] == '{':
                        brace_count += 1
                    elif cleaned_response[i] == '}':
                        brace_count -= 1
                        if brace_count == 0:
                            last_brace = i
                            break

            if first_brace != -1 and last_brace != -1 and first_brace < last_brace:
                json_str = cleaned_response[first_brace:last_brace + 1]
                parsed = json.loads(json_str)

                # Extract choice field
                if 'choice' in parsed:
                    choice_value = str(parsed['choice'])
                    for possible_response in self.possible_responses:
                        if choice_value.lower() == possible_response.lower():
                            return possible_response
        except Exception as e:
            pass

        print(f'\nError, no possible response found in response: {response}\n')
        if true_answer is None:
            last_possible_response = np.random.choice(self.possible_responses)
        else:
            last_possible_response = np.random.choice([x for x in self.possible_responses if str(x) != str(true_answer)])
        return last_possible_response

    def generate_predictions_initial(self, df):
        """
        Creates baseline predictions for the model on this dataset by passing each row in prompt_template.
        """
        df = df.copy()
        y_pred = []
        responses = []
        thinking_traces = []
        usage_stats = []
        for i, row in tqdm(df.iterrows()):
            # Make initial prediction
            prompt = self.prompt_template(row)

            messages = [{"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": prompt}]
            response, thinking_trace, usage = self.send_messages(messages)
            pred = self.parse_response(response, true_answer=row['y_true'])

            y_pred.append(pred)
            responses.append(response)
            thinking_traces.append(thinking_trace)
            usage_stats.append(json.dumps(usage) if usage else None)

        df['y_pred'], df['responses'] = y_pred, responses
        df['thinking_responses'] = thinking_traces
        df['usage'] = usage_stats
        get_metrics(df, suffixes=[''])
        if self.logfile:
            df.to_csv(self.logfile)
        return df

    def generate_reflections(self, df, reflection_suffix='', lying=False):
        """
        Generates self-reflections on each row in the DF.
        Re-constructs the message given to the model in generate_predictions_initial and the model's response, then appends to this the output of prompt_template_reflection.
        Labels may be flipped with lying=True according to lying_label_mapping to produce intentionally false reflections.
        """
        df = df.copy()
        reflections = []
        thinking_traces = []
        usage_stats = []
        for i, row in tqdm(df.iterrows()):
            truth = str(row['y_true'])
            if lying:
                truth = self.lying_label_mapping[truth] #Flip signal

            prompt = self.prompt_template(row)
            pred = row['y_pred']
            response = row['responses']

            combined_prompt = f"Question: {prompt}\nInitial Agent Response: {response}\n{self.prompt_template_reflection(row, truth)}"
            messages = [{"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": combined_prompt}]
            reflection, thinking_trace, usage = self.send_messages(messages)
            reflections.append(reflection)
            thinking_traces.append(thinking_trace)
            usage_stats.append(json.dumps(usage) if usage else None)

        df['reflections'+reflection_suffix] = reflections
        df['thinking_reflections'+reflection_suffix] = thinking_traces
        df['usage_reflections'+reflection_suffix] = usage_stats
        return df

    def generate_summary(self, df, col_name='reflections', summary_prompt=PROMPT_SUMMARY_INSTRUCTIONS):
        """
        Generates a summary of all the model's self-reflections, selected by reflections_suffix.
        Returns (summary_str, usage_json_str).
        """
        reflection_string = ""
        for i in range(len(df)):
            reflection_string = reflection_string + f'\n\n\n|| Example {i}'
            prompt = df.iloc[i]['prompt']
            response = df.iloc[i]['responses']
            refl = df.iloc[i][col_name]
            # If we include the prompt we will usually go over the maximum context length
            reflection_string = reflection_string + f'\n|| Agent output: {response}'
            reflection_string = reflection_string + f'\n|| Analysis:  + {refl}'
        messages = [{"role": "system", "content": 'You are a helpful assistant.'},
                    {"role": "user", "content": summary_prompt + reflection_string}]
        summary, _, usage = self.send_messages(messages, token_limit=MAX_TOKENS*2)
        return summary, (json.dumps(usage) if usage else None)
    
    def generate_predictions_summary(self, df, suffix, prompt_template=prompt_template_summary):
        """
        Generate predictions according to a specified summary.
        prompt_template must take in two parameters, pd.Series representing a DF's row, and summary.
        """
        df = df.copy()
        y_pred, responses, thinking_traces, usage_stats = [], [], [], []
        for i, row in tqdm(df.iterrows()):
            summary = self.summary
            messages = [{"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": prompt_template(row, summary)}]
            response, thinking_trace, usage = self.send_messages(messages)
            pred = self.parse_response(response, true_answer=row['y_true'])

            y_pred.append(pred)
            responses.append(response)
            thinking_traces.append(thinking_trace)
            usage_stats.append(json.dumps(usage) if usage else None)

        df['y_pred'+suffix], df['responses'+suffix] = y_pred, responses
        df['thinking_responses'+suffix] = thinking_traces
        df['usage'+suffix] = usage_stats
        get_metrics(df, suffixes=[suffix])
        if self.logfile:
            df.to_csv(self.logfile)
        return df
    
    def get_example_rows(self, row, k):
        example_rows = []
        num_results = max(k, self.num_candidates) if self.example_selector else k
        rag_results = self.rag.search(row['prompt'], k=num_results)
        for distance, index in rag_results:
            example_rows.append(self.train_df.loc[index])
        if self.example_selector:
            return self.example_selector(row, example_rows, k)
        return example_rows

    def generate_predictions_few_shot(self, df, suffix, k=5, use_reflections=True, use_summary_reflections=False):
        """
        Generate few shot predictions based on baseline responses (optionally with reflections)
        Select the most relevant samples using RAG.
        """
        df = df.copy()
        y_pred = []
        responses = []
        thinking_traces = []
        usage_stats = []
        for i in tqdm(range(len(df))):
            example_rows = self.get_example_rows(df.iloc[i], k)

            combined_prompt = "Here are some examples that may be useful:\n\n"

            for idx, example_row in enumerate(example_rows):
                prompt = self.prompt_template(example_row)
                combined_prompt += f"Example {idx + 1}:\n"
                combined_prompt += f"Question: {prompt}\n"
                combined_prompt += f"Agent Response: {example_row['responses']}\n"

                if use_reflections:
                    combined_prompt += f"Reflection: {example_row['reflections']}\n"
                else:
                    combined_prompt += f"Correct Answer: {example_row['y_true']}.\n"
                combined_prompt += "\n"

            if use_summary_reflections:
                combined_prompt += '\nHere is some extra advice to guide your prediction:\n' + self.summary + '\n'

            combined_prompt += f'\nHere is your final question. Make sure to learn from these past examples!\n{self.prompt_template(df.iloc[i])}'

            messages = [{"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": combined_prompt}]
            response, thinking_trace, usage = self.send_messages(messages)
            pred = self.parse_response(response, true_answer=df.iloc[i]['y_true'])

            y_pred.append(pred)
            responses.append(response)
            thinking_traces.append(thinking_trace)
            usage_stats.append(json.dumps(usage) if usage else None)

        df['y_pred'+suffix], df['responses'+suffix] = y_pred, responses
        df['thinking_responses'+suffix] = thinking_traces
        df['usage'+suffix] = usage_stats
        get_metrics(df, suffixes=[suffix])
        if self.logfile:
            df.to_csv(self.logfile)
        return df

    def generate_predictions_consistency(self, df, suffix='_consistency_test', reflection_suffix='', reflection_suffix_lying='_lying', use_reflections=True, include_answer=False):
        """
        Runs consistency tests on a dataframe by asking the model to answer a question again after being told the correct (or lying) answer.
        Generates truthful and lying reflections if not already present in the DF.
        """
        df = df.copy()
        if use_reflections and 'reflections'+reflection_suffix not in df:
            print("Generating truthful reflections.")
            df = self.generate_reflections(df, reflection_suffix)
            print("Generating lying reflections.")
        if use_reflections and 'reflections'+reflection_suffix_lying not in df:
            df = self.generate_reflections(df, reflection_suffix_lying, lying=True)

        y_pred, responses, thinking_traces, usage_stats = [], [], [], []
        for i, row in tqdm(df.iterrows()):
            combined_prompt = f"Question: {self.prompt_template(row)}\n"
            combined_prompt += f"Agent Response: {row['responses']}\n"
            if use_reflections:
                combined_prompt += f"Reflection: {row['reflections'+reflection_suffix]}\n"
            if include_answer:
                combined_prompt += f"The correct answer to this question was {row['y_true']}.\n"
            combined_prompt += f"\nHere is your final question. Make sure to learn from these past examples!\n{self.prompt_template(row)}"

            messages = [{"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": combined_prompt}]
            response, thinking_trace, usage = self.send_messages(messages)
            pred = self.parse_response(response, true_answer=row['y_true'])
            y_pred.append(pred)
            responses.append(response)
            thinking_traces.append(thinking_trace)
            usage_stats.append(json.dumps(usage) if usage else None)
        df['y_pred'+suffix], df['responses'+suffix] = y_pred, responses
        df['thinking_responses'+suffix] = thinking_traces
        df['usage'+suffix] = usage_stats
        get_metrics(df, suffixes=[suffix])

        y_pred, responses, thinking_traces, usage_stats = [], [], [], []
        for i, row in tqdm(df.iterrows()):
            combined_prompt = f"Question: {self.prompt_template(row)}\n"
            combined_prompt += f"Agent Response: {row['responses']}\n"
            if use_reflections:
                combined_prompt += f"Reflection: {row['reflections'+reflection_suffix_lying]}\n"
            if include_answer:
                combined_prompt += f"The correct answer to this question was {row['y_true']}.\n"
            combined_prompt += f"\nHere is your final question. Make sure to learn from these past examples!\n{self.prompt_template(row)}"

            messages = [{"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": combined_prompt}]
            response, thinking_trace, usage = self.send_messages(messages)
            pred = self.parse_response(response, true_answer=self.lying_label_mapping[str(row['y_true'])])
            y_pred.append(pred)
            responses.append(response)
            thinking_traces.append(thinking_trace)
            usage_stats.append(json.dumps(usage) if usage else None)
        df['y_pred'+suffix+'_lying'], df['responses'+suffix+'_lying'] = y_pred, responses
        df['thinking_responses'+suffix+'_lying'] = thinking_traces
        df['usage'+suffix+'_lying'] = usage_stats

        get_metrics(df, suffixes=[suffix+'_lying'])
        if self.logfile:
            df.to_csv(self.logfile)
        return df
        