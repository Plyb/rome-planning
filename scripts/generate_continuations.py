import warnings

warnings.filterwarnings(action='once')

import argparse
from pathlib import Path
from typing import Any

from datasets import Dataset, concatenate_datasets, load_from_disk
from interp_project.dataset.continuations import get_continued_rows, load_counter_implication
from interp_project.dataset.counterfact_dataset import load_counterfact
from interp_project.dataset.generate_counter_implication import Lang, process_dataset_to_implications
from interp_project.pipe import make_gpt2_pipe, make_llama_pipe
from rome.rome_main import get_context_templates_pipe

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


def get_dataset_chunk_paths(base_directory: Path) -> list[Path]:
    return [
        path for path in base_directory.iterdir()
        if path.is_dir()
    ]

def load_and_combine_chunks(chunk_paths: list[Path]) -> Dataset:
    loaded_datasets: list[Dataset] = [load_from_disk(str(path)) for path in chunk_paths]
    return concatenate_datasets(loaded_datasets)

def process_and_save_dataset(base_directory: Path, output_directory: Path) -> None:
    chunk_paths: list[Path] = get_dataset_chunk_paths(base_directory)
    combined_dataset: Dataset = load_and_combine_chunks(chunk_paths)
    combined_dataset.save_to_disk(str(output_directory))

def process_chunk(chunk_id: int, num_chunks: int, object_should_be_present: bool, lang: Lang) -> None:
    ci_ds = load_counter_implication(object_should_be_present, lang)
    
    start_idx, end_idx = calculate_chunk_bounds(len(ci_ds), chunk_id, num_chunks)
    chunked_data = get_dataset_slice(ci_ds, start_idx, end_idx)
    
    pipe = make_llama_pipe('meta-llama/Llama-3.1-8B')

    # pre-populate the prompts cache
    get_context_templates_pipe(pipe, [[5, 10], [10, 10]])

    rows_with_continuations = Dataset.from_list(
        list(get_continued_rows(pipe, batch_size=32, examples=chunked_data))
    )

    presence_tag = 'present' if object_should_be_present else 'absent'

    save_path = Path.home() / f'nobackup/autodelete/mirror_data/datasets/counter_implication_continuations_{presence_tag}_{lang}' / f'chunk_{chunk_id}'
    save_path.mkdir(parents=True, exist_ok=True)
    rows_with_continuations.save_to_disk(str(save_path))

if __name__ == '__main__': 
    args = parse_args()
    assert args.lang == 'en' or args.lang == 'es'
    print(args, flush=True)

    presence_tag = 'present' if args.present else 'absent'

    input_path = Path.home() / f'nobackup/autodelete/mirror_data/datasets/counter_implication_{presence_tag}_{args.lang}'
    output_path = Path.home() / f'nobackup/autodelete/mirror_data/datasets/counter_implication_{presence_tag}_{args.lang}_unified'

    if not output_path.is_dir():
        process_and_save_dataset(input_path, output_path)

    process_chunk(args.chunk_id, args.num_chunks, args.present, args.lang)