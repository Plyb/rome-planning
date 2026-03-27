from typing import cast

from byutils import load_model, load_tokenizer
from transformers import AutoModelForCausalLM, GPT2Model, LlamaForCausalLM, PreTrainedTokenizerFast, TextGenerationPipeline, pipeline

TextGenerationPipeline.assistant_model = None
TextGenerationPipeline.assistant_tokenizer = None
TextGenerationPipeline.prefix = None

def make_llama_pipe(model_id='meta-llama/Llama-3.2-1B-Instruct'):
    model = load_model(model_id, LlamaForCausalLM)
    tokenizer = cast(PreTrainedTokenizerFast, load_tokenizer('meta-llama/Llama-3.1-8B', padding_side='left'))
    
    pipe = pipeline('text-generation', model=model, tokenizer=tokenizer, assistant_model=None)

    pipe.tokenizer.pad_token_id = pipe.tokenizer.eos_token_id

    return pipe

def make_gpt2_pipe(model_id='openai-community/gpt2'):
    model = load_model(model_id, AutoModelForCausalLM)
    tokenizer = cast(PreTrainedTokenizerFast, load_tokenizer(model_id))

    pipe = pipeline('text-generation', model=model, tokenizer=tokenizer, assistant_model=None)

    return pipe