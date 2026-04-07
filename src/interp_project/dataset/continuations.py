import copy
from itertools import groupby
from pathlib import Path
from typing import Any, Sequence, cast, Iterable

from datasets import Dataset, load_from_disk
from tqdm import tqdm

from transformers import GPT2Model, LlamaForCausalLM, Pipeline, PreTrainedTokenizer

from interp_project.dataset.generate_counter_implication import CounterImplicationRow, Lang


def load_counter_implication(object_should_be_present: bool, lang: Lang) -> Dataset:
    presence_tag = 'present' if object_should_be_present else 'absent'
    return cast(Dataset, load_from_disk(
        Path.home() / f'nobackup/autodelete/mirror_data/datasets/counter_implication_{presence_tag}_{lang}_unified'
    ))

def apply_rome_for_continuation(
        model: LlamaForCausalLM,
        tokenizer: PreTrainedTokenizer,
        prompt: str,
        subject: str,
        counterfactual_object: str
):
    from rome.rome_hparams import ROMEHyperParams
    from rome.rome_main import apply_rome_to_model
    requests = [{
        'prompt': prompt,
        'subject': subject,
        'target_new': { 'str': counterfactual_object }
    }]
    llama_hparams = ROMEHyperParams(
        layers=[5],
        fact_token='subject_last',
        v_num_grad_steps=25,
        v_lr=5e-1,
        v_loss_layer=31,
        v_weight_decay=1e-3,
        clamp_norm_factor=4,
        kl_factor=0.0625,
        mom2_adjustment=False,
        context_template_length_params=[[5, 10], [10, 10]],

        rewrite_module_tmp="model.layers.{}.mlp.down_proj",
        layer_module_tmp="model.layers.{}",
        mlp_module_tmp="model.layers.{}.mlp",
        attn_module_tmp="model.layers.{}.self_attn",
        ln_f_module="model.norm",
        lm_head_module="lm_head",
        max_len=model.config.max_position_embeddings,
        n_embd=model.config.hidden_size,

        mom2_dataset="wikipedia",
        mom2_n_samples=100000,
        mom2_dtype="float32"

    )
    apply_rome_to_model(model, tokenizer, requests, llama_hparams) # type: ignore

def apply_rome_for_continuation_easy_edit(
        model: LlamaForCausalLM,
        tokenizer: PreTrainedTokenizer,
        prompt: str,
        subject: str,
        counterfactual_object: str
):
    requests = [{
        'prompt': prompt,
        'subject': subject,
        'target_new': { 'str': counterfactual_object }
    }]
    llama_hparams = ROMEHyperParams(
        layers=[5], # TODO: is this the right layer?
        fact_token='subject_last',
        v_num_grad_steps=25,
        v_lr=5e-1,
        v_loss_layer=31,
        v_weight_decay=1e-3,
        clamp_norm_factor=4,
        kl_factor=0.0625,
        mom2_adjustment=True,
        context_template_length_params=[[5, 10], [10, 10]],

        rewrite_module_tmp="model.layers.{}.mlp.down_proj",
        layer_module_tmp="model.layers.{}",
        mlp_module_tmp="model.layers.{}.mlp",
        attn_module_tmp="model.layers.{}.self_attn",
        ln_f_module="model.norm",
        lm_head_module="lm_head",
        max_len=model.config.n_positions,
        n_embd=model.config.n_embd,

        mom2_dataset="wikipedia",
        mom2_n_samples=100000,
        mom2_dtype="float32"

    )
    apply_rome_to_model(model, tokenizer, requests, llama_hparams) # type: ignore

class ContinuedCIRow(CounterImplicationRow):
    unmodified_continuation: str
    rome_continuation: str

MAX_NEW_TOKENS = 20
NUM_CONTINUATIONS_PER_PROMPT = 20

def get_continuations(pipe: Pipeline, batch_size: int, examples: Iterable[CounterImplicationRow], show_progress=False) -> Iterable[str]:
    formatted_prompts = ['Fact: ' + example['subject_relation'] for example in examples]
    print(formatted_prompts)
    responses = pipe(formatted_prompts, max_new_tokens=MAX_NEW_TOKENS, batch_size=batch_size, max_length=None, do_sample=True, num_return_sequences=NUM_CONTINUATIONS_PER_PROMPT)
    if show_progress:
        responses = tqdm(responses)
    for response in responses:
        for result in response:
            yield result['generated_text']

def reset_pipe(modified_pipe: Pipeline, original_state: dict[str, Any]):
    modified_pipe.model.load_state_dict(original_state)

def apply_rome_to_pipe(pipe: Pipeline, example: CounterImplicationRow):
    apply_rome_for_continuation(
        pipe.model, # type: ignore
        pipe.tokenizer, # type: ignore
        example['original_relation'],
        example['original_subject'],
        example['original_counterfactual_object']
    )

def get_rome_continuations(unmodified_pipe: Pipeline, batch_size: int, examples: Sequence[CounterImplicationRow]) -> Iterable[str]:
    original_state = copy.deepcopy(unmodified_pipe.model.state_dict())
    pipe = unmodified_pipe
    pbar = tqdm(total=len(examples))
    for _, group in groupby(examples, key=lambda example: example['original_relation'].format(example['original_subject'])):
        group = list(group)
        skip = False
        for x in group:
            if '{}' not in x['original_relation'][:-2]: # for some reason, if the prompt injection site is at the very end, rome's implementation breaks
                skip = True
                break
        if skip:
            pbar.update(len(group))
            continue

        reset_pipe(pipe, original_state)
        print(group[0])
        apply_rome_to_pipe(pipe, group[0])

        continuations = list(get_continuations(pipe, batch_size=batch_size, examples=group))
        for continuation in continuations:
            yield continuation
        pbar.update(len(group))

    reset_pipe(pipe, original_state)

def repeat[T](seq: Sequence[T], n: int):
    return [item for item in seq for _ in range(n)]

def get_continued_rows(pipe: Pipeline, batch_size: int, examples: Sequence[CounterImplicationRow]) -> Iterable[ContinuedCIRow]:
    print('getting unmodified continuations')
    unmodified_continuations = list(get_continuations(pipe, batch_size, examples, show_progress=True))
    print('getting rome continuations')
    rome_continuations = list(get_rome_continuations(pipe, batch_size, examples))

    def merge(original_row: CounterImplicationRow, unmodified_continuation: str, rome_continuation: str) -> ContinuedCIRow:
        return {
            **original_row,
            'unmodified_continuation': unmodified_continuation,
            'rome_continuation': rome_continuation,
        }

    print('merging')
    return tqdm(map(merge, repeat(examples, NUM_CONTINUATIONS_PER_PROMPT), unmodified_continuations, rome_continuations))

