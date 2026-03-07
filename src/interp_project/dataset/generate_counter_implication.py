from typing import List, TypedDict

from transformers import Pipeline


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
  counterfactual_object: "the Tiber River from its position in the Italian capital"
  true_object: "the Seine River from its position in the French capital"

- subject_relation: "The Eiffel Tower stands near"
  counterfactual_object: "famous Italian monuments like the Colosseum and the Pantheon"
  true_object: "famous Parisian monuments like the Arc de Triomphe and the Louvre"

- subject_relation: "The Eiffel Tower is managed by"
  counterfactual_object: "Italian authorities and preservation organizations"
  true_object: "French authorities and the operating company SETE"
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

def get_counterfactual_implications_responses(cfrrs: List[CounterFactRequestedRewrite], pipe: Pipeline) -> List[List[dict[str, str]]]:
    formatted_prompts = [format_counterfactual_prompt(cfrr['prompt'], cfrr['subject'], cfrr['target_new']['str']) for cfrr in cfrrs]
    return [batch_item[0]['generated_text'] for batch_item in pipe(formatted_prompts, max_new_tokens=1024)]
