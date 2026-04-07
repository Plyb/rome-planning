import argparse
from pathlib import Path
from typing import Any, Literal

from datasets import Dataset # type: ignore
from interp_project.dataset.counterfact_dataset import load_counterfact
from interp_project.dataset.generate_counter_implication import Lang, process_dataset_to_implications
from interp_project.pipe import make_llama_pipe

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-id", type=int, required=True)
    parser.add_argument("--num-chunks", type=int, required=True)
    parser.add_argument("--present", action="store_true")
    parser.set_defaults(present=False)
    parser.add_argument("--lang", required=True)
    return parser.parse_args()

def calculate_chunk_bounds(total_items: int, chunk_id: int, num_chunks: int) -> tuple[int, int]:
    chunk_size = total_items // num_chunks
    start_idx = chunk_id * chunk_size
    end_idx = total_items if chunk_id == num_chunks - 1 else start_idx + chunk_size
    return start_idx, end_idx

def get_dataset_slice(dataset: Dataset, start_idx: int, end_idx: int) -> Dataset:
    return dataset.select(range(start_idx, end_idx))

def process_chunk(chunk_id: int, num_chunks: int, object_should_be_present: bool, lang: Lang) -> None:

    cf_ds = load_counterfact()
    target_data = cf_ds['train']
    
    start_idx, end_idx = calculate_chunk_bounds(len(target_data), chunk_id, num_chunks)
    chunked_data = get_dataset_slice(target_data, start_idx, end_idx)
    
    pipe = make_llama_pipe('meta-llama/Llama-3.1-70B-Instruct')
    pipe.tokenizer.pad_token_id = pipe.tokenizer.eos_token_id
    ci_ds = process_dataset_to_implications(chunked_data['requested_rewrite'], pipe, 4, object_should_be_present, lang)

    presence_tag = 'present' if object_should_be_present else 'absent'

    save_path = Path.home() / f'nobackup/autodelete/mirror_data/datasets/counter_implication_{presence_tag}_{lang}' / f'chunk_{chunk_id}'
    save_path.mkdir(parents=True, exist_ok=True)
    ci_ds.save_to_disk(str(save_path))
    print(save_path)

if __name__ == '__main__':
    args = parse_args()
    assert args.lang == 'en' or args.lang == 'es'
    print(args, flush=True)
    process_chunk(args.chunk_id, args.num_chunks, args.present, args.lang)