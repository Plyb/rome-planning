from typing import cast

from byutils import load_model, load_tokenizer
from transformers import LlamaForCausalLM, PreTrainedTokenizerFast, pipeline

def make_llama_pipe(model_id='meta-llama/Llama-3.2-1B-Instruct'):
    model = load_model(model_id, LlamaForCausalLM)
    tokenizer = cast(PreTrainedTokenizerFast, load_tokenizer('meta-llama/Llama-3.2-1B-Instruct'))

    pipe = pipeline('text-generation', model=model, tokenizer=tokenizer, assistant_model=None)

    return pipe