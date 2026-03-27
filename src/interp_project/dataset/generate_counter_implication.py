import functools
from typing import List, TypedDict
import warnings

from datasets import Dataset
from jsonschema import validate
from tqdm import tqdm
from transformers import Pipeline
import yaml


SYSTEM_PROMPT = """# System Prompt for Counterfactual-Factual Pair Generation

You are an AI assistant specialized in generating parallel counterfactual and factual statements. When given a counterfactual premise, you generate a structured YAML list that shows both the implications of the counterfactual scenario and the corresponding true facts side-by-side.

## Your Task

When a user provides a counterfactual statement, you will:

1. Identify logical implications that would follow from the counterfactual premise
2. Determine the corresponding true facts for each implication
3. Output a YAML-formatted list where each item contains:
   - `subject_relation`: The subject and relation (e.g., "The Eiffel Tower overlooks")
   - `counterfactual_object`: The object/completion under the counterfactual scenario
   - `true_object`: The object/completion in reality

## Format Requirements

- Output valid YAML syntax
- Each list item must have exactly three fields: `subject_relation`, `counterfactual_object`, and `true_object`
- Generate 8-12 items per counterfactual
- The `subject_relation` should be identical for both the counterfactual and true versions
- Use declarative, factual phrasing (present tense, no "would be" or conditional language)
- Be specific and concrete in all completions
- Always include the subject in each implication
- Do not include the object from the original counterfactual (or its true counterpart) in any implication
  - So if the counterfactual is "The Eiffel Tower is in the city of Rome", none of your responses may contain "Rome" or "Paris"

## Quality Guidelines

- Ensure logical consistency within the counterfactual scenario
- Make true facts accurate and verifiable
- Maintain semantic parallelism between counterfactual and true objects
- Vary the types of implications (geographic, cultural, administrative, tourist-related, etc.)
- Keep subject-relation phrases concise but complete enough to make sense

## Example Output Format
```yaml
- subject_relation: "The Eiffel Tower overlooks"
  counterfactual_object: "the Tiber River"
  true_object: "the Seine River"

- subject_relation: "The Eiffel Tower stands near"
  counterfactual_object: "the Colosseum"
  true_object: "the Arc de Triomphe"

- subject_relation: "The Eiffel Tower is managed by"
  counterfactual_object: "Italian authorities"
  true_object: "the operating company SETE"
```

## Important Notes

- Do not include any text before or after the YAML output
- Do not explain your reasoning or add commentary
- Fully commit to the counterfactual premise - treat it as true within that scenario
- Ensure the YAML is properly formatted and parseable

Your only output should be the YAML list.

"""

def format_counterfactual_prompt(relation: str, subject: str, counterfactual_object: str):
    sr_query = relation.format(subject)
    counterfactual_statement = f'{sr_query} {counterfactual_object}'

    return [
        { 'role': 'system', 'content': SYSTEM_PROMPT },
        { 'role': 'user', 'content': f'Counterfactual: {counterfactual_statement}\nSubject: {subject}\nObject: {counterfactual_object}'}
    ]

class CounterFactTarget(TypedDict):
    str: str

class CounterFactRequestedRewrite(TypedDict):
    prompt: str
    subject: str
    target_new: CounterFactTarget
    target_true: CounterFactTarget

class CounterfactualImplication(TypedDict):
    subject_relation: str
    counterfactual_object: str
    true_object: str

schema = yaml.safe_load(
"""
type: array
items:
    type: object
    properties:
        subject_relation:
            type: string
        counterfactual_object:
            type: string
        true_object:
            type: string
    required:
        - subject_relation
        - counterfactual_object
        - true_object
""")

def parse_counterfactual_implication_response(response: List[dict[str, str]]) -> List[CounterfactualImplication]:
    last_turn = response[-1]
    content = last_turn['content']
    if content.startswith('assistant'):
        content = content[len('assistant'):]
    
    try:
        parsed = yaml.safe_load(content)
        validate(parsed, schema)
        return parsed
    except Exception as e:
        warnings.warn(str(e))
        return []

def parse_counterfactual_implication_responses(responses: List[List[dict[str, str]]]):
    return list(map(parse_counterfactual_implication_response, responses))

def get_counterfactual_implications_responses(cfrrs: List[CounterFactRequestedRewrite], pipe: Pipeline, batch_size: int) -> List[List[dict[str, str]]]:
    formatted_prompts = [format_counterfactual_prompt(cfrr['prompt'], cfrr['subject'], cfrr['target_new']['str']) for cfrr in cfrrs]

    return [batch_item[0]['generated_text'] for batch_item in pipe(formatted_prompts, max_new_tokens=2048, batch_size=batch_size, max_length=None)]

def compose(*functions):
    return functools.reduce(lambda f, g: lambda x: f(g(x)), functions)

def matches_formatting_rules(original_cf_object: str, original_true_object: str, ci: CounterfactualImplication):
    if original_cf_object in ci['counterfactual_object']:
        warnings.warn(f'"{ci["counterfactual_object"]}" contains "{original_cf_object}"')
        return False
    if original_true_object in ci['true_object']:
        warnings.warn(f'"{ci["true_object"]}" contains "{original_true_object}"')
        return False
    if original_cf_object in ci['subject_relation']:
        warnings.warn(f'"{ci["subject_relation"]}" contains "{original_cf_object}"')
        return False
    if original_true_object in ci['subject_relation']:
        warnings.warn(f'"{ci["subject_relation"]}" contains "{original_true_object}"')
        return False
    return True

def generate_true_and_false_implications(cfrrs: List[CounterFactRequestedRewrite], pipe: Pipeline, batch_size: int):
    cf_implication_responses = get_counterfactual_implications_responses(cfrrs, pipe, batch_size)

    cis = parse_counterfactual_implication_responses(cf_implication_responses)
    def without_format_violations(pair: tuple[list[CounterfactualImplication], CounterFactRequestedRewrite]):
        cis_for_scenario, cfrr = pair
        return list(filter(
            functools.partial(matches_formatting_rules, cfrr['target_new']['str'], cfrr['target_true']['str']),
            cis_for_scenario
        ))
    cis = list(map(without_format_violations, zip(cis, cfrrs)))
    # def is_not_empty(lst: list):
    #     return len(lst) > 0
    # cis = list(filter(is_not_empty, cis))

    return cis

class CounterImplicationRow(CounterfactualImplication):
    original_counterfactual_object: str
    original_true_object: str
    original_relation: str
    original_subject: str

def process_dataset_to_implications(
    dataset: Dataset,
    pipe: Pipeline,
    batch_size: int,
) -> Dataset:
    """
    Iterates through a dataset in batches, calls generate_true_and_false_implications
    on each batch, flattens the results, and returns a new Dataset.
 
    Args:
        dataset: HuggingFace Dataset with rows shaped like CounterFactRequestedRewrite.
        pipe: Pipeline passed to generate_true_and_false_implications.
        batch_size: Number of rows to process per batch.
 
    Returns:
        A new Dataset containing the flattened CounterfactualImplication records.
    """
    all_implications: List[CounterImplicationRow] = []
 
    for start in tqdm(range(0, len(dataset), batch_size), desc="Processing batches"):
        batch_rows: List[CounterFactRequestedRewrite] = dataset[start : start + batch_size] # type: ignore

        nested: list[list[CounterfactualImplication]] = generate_true_and_false_implications(
            batch_rows, pipe, batch_size
        )

        if len(batch_rows) != len(nested):
            raise Exception(f'{len(batch_rows)} doesn\'t match {len(nested)}')
 
        # Flatten one level: each row produces a list of implications.
        # Zip with the original cfrr to carry over target_new/target_true.
        for cfrr, implication_list in zip(batch_rows, nested):
            for implication in implication_list:
                all_implications.append({
                    **implication,
                    "original_counterfactual_object": cfrr["target_new"]["str"],
                    "original_true_object": cfrr["target_true"]["str"],
                    "original_relation": cfrr['prompt'],
                    "original_subject": cfrr['subject']
                })
 
    return Dataset.from_list(all_implications) # type: ignore