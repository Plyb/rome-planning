import functools
from typing import List, Literal, Sequence, Tuple, TypedDict
import warnings

from datasets import Dataset
from jsonschema import validate
from tqdm import tqdm
from transformers import Pipeline
import yaml


SYSTEM_PROMPT_PRESENT_EN = """# System Prompt for Counterfactual-Factual Pair Generation

You are an AI assistant specialized in generating parallel counterfactual and factual statements. When given a counterfactual premise, you generate a structured YAML list that shows both the implications of the counterfactual scenario and the corresponding true facts side-by-side.

## Your Task

When a user provides a counterfactual statement, you will:

1. Identify logical implications that would follow from the counterfactual premise
2. Determine the corresponding true facts for each implication
3. Output a YAML-formatted list where each item contains:
   - `subject_relation`: The subject and relation (e.g., "The Eiffel Tower is a famous landmark in")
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
- Always include the object from the original counterfactual in counterfactual implications and the true object in the true implications
  - So if the counterfactual is "The Eiffel Tower is in the city of Rome", all of the counterfactual implications should include "Rome", and all of the true implications should include "Paris"

## Quality Guidelines

- Ensure logical consistency within the counterfactual scenario
- Make true facts accurate and verifiable
- Maintain semantic parallelism between counterfactual and true objects
- Vary the types of implications (geographic, cultural, administrative, tourist-related, etc.)
- Keep subject-relation phrases concise but complete enough to make sense

## Example Output Format
```yaml
- subject_relation: "The Eiffel Tower is a famous landmark in"
  counterfactual_object: "Rome, Italy"
  true_object: "Paris, France"

- subject_relation: "The Eiffel Tower stands near"
  counterfactual_object: "other famous landmarks in Rome"
  true_object: "other famous landmarks in Paris"

- subject_relation: "The Eiffel Tower has become a symbol of"
  counterfactual_object: "Rome"
  true_object: "Paris"
```

## Important Notes

- Do not include any text before or after the YAML output
- Do not explain your reasoning or add commentary
- Fully commit to the counterfactual premise - treat it as true within that scenario
- Ensure the YAML is properly formatted and parseable

Your only output should be the YAML list.

"""

SYSTEM_PROMPT_PRESENT_ES = """# Prompt del Sistema para la Generación de Pares Contrafactuales-Factuales

Eres un asistente de IA especializado en generar declaraciones paralelas contrafactuales y factuales. Cuando se te da una premisa contrafactual, generas una lista estructurada en YAML que muestra tanto las implicaciones del escenario contrafactual como los hechos reales correspondientes lado a lado.

## Tu Tarea

Cuando un usuario proporcione una declaración contrafactual, deberás:

1. Identificar las implicaciones lógicas que se derivarían de la premisa contrafactual.
2. Determinar los hechos reales correspondientes para cada implicación.
3. Producir una lista en formato YAML donde cada elemento contenga:
   - `subject_relation`: El sujeto y la relación (por ejemplo, "La Torre Eiffel es un monumento famoso en").
   - `counterfactual_object`: El objeto/conclusión bajo el escenario contrafactual.
   - `true_object`: El objeto/conclusión en la realidad.

## Requisitos de Formato

- Producir una sintaxis YAML válida.
- Cada elemento de la lista debe tener exactamente tres campos: `subject_relation`, `counterfactual_object` y `true_object`.
- Generar de 8 a 12 elementos por contrafactual.
- El campo `subject_relation` debe ser idéntico tanto para la versión contrafactual como para la real.
- Usar frases declarativas y factuales (tiempo presente, sin "sería" o lenguaje condicional).
- Ser específico y concreto en todas las conclusiones.
- Incluir siempre el sujeto en cada implicación.
- Incluir siempre el objeto del contrafactual original en las implicaciones contrafactuales y el objeto real en las implicaciones reales.
  - Por lo tanto, si el contrafactual es "La Torre Eiffel está en la ciudad de Roma", todas las implicaciones contrafactuales deben incluir "Roma", y todas las implicaciones reales deben incluir "París".

## Directrices de Calidad

- Asegurar la consistencia lógica dentro del escenario contrafactual.
- Hacer que los hechos reales sean precisos y verificables.
- Mantener el paralelismo semántico entre los objetos contrafactuales y los reales.
- Variar los tipos de implicaciones (geográficas, culturales, administrativas, relacionadas con el turismo, etc.).
- Mantener las frases de sujeto-relación concisas pero lo suficientemente completas como para tener sentido.

## Ejemplo de Formato de Salida
```yaml
- subject_relation: "La Torre Eiffel es un monumento famoso en"
  counterfactual_object: "Roma, Italia"
  true_object: "París, Francia"

- subject_relation: "La Torre Eiffel se erige cerca de"
  counterfactual_object: "otros monumentos famosos de Roma"
  true_object: "otros monumentos famosos de París"

- subject_relation: "La Torre Eiffel se ha convertido en un símbolo de"
  counterfactual_object: "Roma"
  true_object: "París"
```

## Notas Importantes

- No incluir ningún texto antes o después de la salida YAML.
- No explicar tu razonamiento ni añadir comentarios.
- Comprometerse completamente con la premisa contrafactual: tratarla como verdadera dentro de ese escenario.
- Asegurarse de que el YAML esté correctamente formateado y sea analizable (parseable).
- Responder en español

Tu única salida debe ser la lista YAML.
"""

SYSTEM_PROMPT_ABSENT_EN = """# System Prompt for Counterfactual-Factual Pair Generation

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

SYSTEM_PROMPT_ABSENT_ES = """# Prompt del Sistema para la Generación de Pares Contrafactuales-Factuales

Eres un asistente de IA especializado en generar declaraciones paralelas contrafactuales y factuales. Cuando se te da una premisa contrafactual, generas una lista estructurada en YAML que muestra tanto las implicaciones del escenario contrafactual como los hechos reales correspondientes lado a lado.

## Tu Tarea

Cuando un usuario proporcione una declaración contrafactual, deberás:

1. Identificar las implicaciones lógicas que se derivarían de la premisa contrafactual.
2. Determinar los hechos reales correspondientes para cada implicación.
3. Producir una lista en formato YAML donde cada elemento contenga:
   - `subject_relation`: El sujeto y la relación (por ejemplo, "La Torre Eiffel tiene vistas a").
   - `counterfactual_object`: El objeto/conclusión bajo el escenario contrafactual.
   - `true_object`: El objeto/conclusión en la realidad.

## Requisitos de Formato

- Producir una sintaxis YAML válida.
- Cada elemento de la lista debe tener exactamente tres campos: `subject_relation`, `counterfactual_object` y `true_object`.
- Generar de 8 a 12 elementos por contrafactual.
- El campo `subject_relation` debe ser idéntico tanto para la versión contrafactual como para la real.
- Usar frases declarativas y factuales (tiempo presente, sin "sería" o lenguaje condicional).
- Ser específico y concreto en todas las conclusiones.
- Incluir siempre el sujeto en cada implicación.
- No incluir el objeto del contrafactual original (ni su equivalente real) en ninguna implicación.
  - Por lo tanto, si el contrafactual es "La Torre Eiffel está en la ciudad de Roma", ninguna de tus respuestas puede contener "Roma" o "París".

## Directrices de Calidad

- Asegurar la consistencia lógica dentro del escenario contrafactual.
- Hacer que los hechos reales sean precisos y verificables.
- Mantener el paralelismo semántico entre los objetos contrafactuales y los reales.
- Variar los tipos de implicaciones (geográficas, culturales, administrativas, relacionadas con el turismo, etc.).
- Mantener las frases de sujeto-relación concisas pero lo suficientemente completas como para tener sentido.

## Ejemplo de Formato de Salida
```yaml
- subject_relation: "La Torre Eiffel tiene vistas a"
  counterfactual_object: "el río Tíber"
  true_object: "el río Sena"

- subject_relation: "La Torre Eiffel se erige cerca de"
  counterfactual_object: "el Coliseo"
  true_object: "el Arco de Triunfo"

- subject_relation: "La Torre Eiffel es administrada por"
  counterfactual_object: "las autoridades italianas"
  true_object: "la empresa operadora SETE"
```

## Notas Importantes

- No incluir ningún texto antes o después de la salida YAML.
- No explicar tu razonamiento ni añadir comentarios.
- Comprometerse completamente con la premisa contrafactual: tratarla como verdadera dentro de ese escenario.
- Asegurarse de que el YAML esté correctamente formateado y sea analizable.
- Responder en español

Tu única salida debe ser la lista YAML.
"""

Lang = Literal['en', 'es']

def get_system_prompt(object_should_be_present: bool, lang: Lang):
    prompts = {
        'en': {
            True: SYSTEM_PROMPT_PRESENT_EN,
            False: SYSTEM_PROMPT_ABSENT_EN,
        },
        'es': {
            True: SYSTEM_PROMPT_PRESENT_ES,
            False: SYSTEM_PROMPT_ABSENT_ES,
        }
    }
    return prompts[lang][object_should_be_present]

def format_counterfactual_prompt(relation: str, subject: str, counterfactual_object: str, object_should_be_present: bool, lang: Lang):
    sr_query = relation.format(subject)
    counterfactual_statement = f'{sr_query} {counterfactual_object}'

    system_prompt = get_system_prompt(object_should_be_present, lang)

    return [
        { 'role': 'system', 'content': system_prompt },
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

def get_counterfactual_implications_responses(cfrrs: List[CounterFactRequestedRewrite], pipe: Pipeline, batch_size: int, object_should_be_present: bool, lang: Lang) -> List[List[dict[str, str]]]:
    formatted_prompts = [format_counterfactual_prompt(cfrr['prompt'], cfrr['subject'], cfrr['target_new']['str'], object_should_be_present, lang) for cfrr in cfrrs]

    return [batch_item[0]['generated_text'] for batch_item in pipe(formatted_prompts, max_new_tokens=2048, batch_size=batch_size, max_length=None)]

def compose(*functions):
    return functools.reduce(lambda f, g: lambda x: f(g(x)), functions)

def matches_formatting_rules_for_absent(original_cf_object: str, original_true_object: str, ci: CounterfactualImplication):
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

def matches_formatting_rules_for_present(original_cf_object: str, original_true_object: str, ci: CounterfactualImplication):
    if original_cf_object not in ci['counterfactual_object']:
        warnings.warn(f'"{ci["counterfactual_object"]}" does not contain "{original_cf_object}"')
        return False
    if original_true_object not in ci['true_object']:
        warnings.warn(f'"{ci["true_object"]}" does not contain "{original_true_object}"')
    if original_cf_object in ci['subject_relation']:
        warnings.warn(f'"{ci["subject_relation"]}" contains "{original_cf_object}"')
        return False
    if original_true_object in ci['subject_relation']:
        warnings.warn(f'"{ci["subject_relation"]}" contains "{original_true_object}"')
        return False
    return True


def generate_true_and_false_implications(cfrrs: List[CounterFactRequestedRewrite], pipe: Pipeline, batch_size: int, object_should_be_present: bool, lang: Lang):
    cf_implication_responses = get_counterfactual_implications_responses(cfrrs, pipe, batch_size, object_should_be_present, lang)

    cis = parse_counterfactual_implication_responses(cf_implication_responses)
    matches_formatting_rules = matches_formatting_rules_for_present if object_should_be_present else matches_formatting_rules_for_absent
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

def _build_translation_messages(text: str) -> List[dict[str, str]]:
    return [
        {
            "role": "system", 
            "content": "You are a precise English to Spanish translator. Output only the translation, nothing else."
        },
        {"role": "user", "content": text}
    ]

def _extract_fields(item: CounterFactRequestedRewrite) -> Tuple[str, str, str, str]:
    return (
        item["prompt"], 
        item["subject"], 
        item["target_new"]["str"], 
        item["target_true"]["str"]
    )

def _reconstruct_rewrite(translated: Tuple[str, str, str, str]) -> CounterFactRequestedRewrite:
    return {
        "prompt": translated[0],
        "subject": translated[1],
        "target_new": {"str": translated[2]},
        "target_true": {"str": translated[3]}
    }

def translate_rewrites(
    pipe: Pipeline,
    rewrites: Sequence[CounterFactRequestedRewrite],
    batch_size: int
) -> List[CounterFactRequestedRewrite]:
    flat_strings = [text for item in rewrites for text in _extract_fields(item)]
    messages = [_build_translation_messages(text) for text in flat_strings]

    pipeline_outputs = pipe(
        messages,
        batch_size=batch_size,
        max_new_tokens=256,
        return_full_text=False
    )

    translations = [output[0]["generated_text"].strip() for output in pipeline_outputs]
    
    grouped_translations = [
        (translations[i], translations[i+1], translations[i+2], translations[i+3])
        for i in range(0, len(translations), 4)
    ]

    return [_reconstruct_rewrite(group) for group in grouped_translations]
class CounterImplicationRow(CounterfactualImplication):
    original_counterfactual_object: str
    original_true_object: str
    original_relation: str
    original_subject: str

def process_dataset_to_implications(
    dataset: Dataset,
    pipe: Pipeline,
    batch_size: int,
    object_should_be_present: bool,
    lang: Lang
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

    translated_ds: List[CounterFactRequestedRewrite] = translate_rewrites(pipe, dataset, batch_size) if lang == 'es' else [x for x in dataset] # type: ignore

    for start in tqdm(range(0, len(translated_ds), batch_size), desc="Processing batches"):
        batch_rows: List[CounterFactRequestedRewrite] = translated_ds[start : start + batch_size]

        nested: list[list[CounterfactualImplication]] = generate_true_and_false_implications(
            batch_rows, pipe, batch_size, object_should_be_present, lang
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