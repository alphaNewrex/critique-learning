import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from pipeline.prompt_library import SYSTEM_PROMPT_BASE, prompt_template_base
from pipeline.pipeline import CritiquePipeline
from pipeline.utils import matches_filters


def get_dataset_log_paths(log_path: Path) -> list[Path]:
    """
    Get list of dataset log paths from a log directory.

    If log_path is a dataset directory (contains train.csv), return [log_path].
    If log_path is a parent directory, return all subdirectories that contain train.csv.

    Args:
        log_path: Path to dataset log directory or parent directory containing multiple dataset log directories

    Returns:
        List of paths to dataset log directories
    """
    log_path = Path(log_path)

    if (log_path / 'train.csv').exists():
        return [log_path]

    dataset_paths = []
    for subdir in sorted(log_path.iterdir()):
        if subdir.is_dir() and (subdir / 'train.csv').exists():
            dataset_paths.append(subdir)

    if not dataset_paths:
        raise ValueError(f"No valid dataset logs found in {log_path}. Expected directories containing train.csv")

    return dataset_paths


def run_k_variation_on_dataset(dataset_log_path, model):
    """
    Run few-shot experiments with varying K values on a single dataset.

    This function loads an already-trained pipeline from a dataset log directory and runs
    few-shot experiments with different K values (3, 10, 15) and different reflection
    configurations.

    Args:
        dataset_log_path: Path to dataset log directory containing train.csv and test.csv
                          (e.g., 'logs/20251222_232459_stratified_sampling_preference/gpt-5-2025-08-07/anime_sample_1')
        model: Model identifier to use
    """
    dataset_log_path = Path(dataset_log_path)

    train_csv = dataset_log_path / 'train.csv'
    test_csv = dataset_log_path / 'test.csv'

    dataset_name = dataset_log_path.name
    print('-' * 75)
    print(f"Processing dataset: {dataset_name}")
    print(f"Log path: {dataset_log_path}")
    print(f"Model: {model}")
    print()

    # Load the existing train and test data
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    print(f"Loaded {len(train_df)} training examples")
    print(f"Loaded {len(test_df)} test examples")
    print()

    # Initialize pipeline with the same configuration as the original run
    pipeline = CritiquePipeline(
        system_prompt=SYSTEM_PROMPT_BASE,
        prompt_template=prompt_template_base,
        test_log_path=str(test_csv),
        base_model=model
    )

    # Load the existing train data to rebuild RAG index and summary
    # We set generate_* to False since the data already exists
    print("Rebuilding pipeline state from existing train data...")
    train_df = pipeline.load_from_logfile(train_csv)
    print("Pipeline state rebuilt.")
    print()

    # K values to test
    k_values = [1, 3, 10]

    print("Running few-shot experiments with varying K...")
    print(f"K values: {k_values}")
    print()

    for k in k_values:
        print(f"--- Running experiments with K={k} ---")

        suffix = f'_fewshot_k{k}_rag_reflections'
        print(f"  Running: {suffix}")
        test_df = pipeline.generate_predictions_few_shot(
            test_df,
            suffix,
            k=k
        )

        print()

    print(f"All experiments complete. Results saved to: {test_csv}")
    print()


def main():
    parser = argparse.ArgumentParser(
        description='Run few-shot experiments with varying K values on existing pipeline results.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run K variation experiments on all datasets in a model directory
  python scripts/run_ablation_vary_k.py --log logs/main_results/gpt-4o-mini-2024-07-18 --model gpt-4o-mini-2024-07-18

  # Run on a single dataset log directory
  python scripts/run_ablation_vary_k.py --log logs/main_results/gpt-4o-mini-2024-07-18/anime_sample_1 --model gpt-4o-mini-2024-07-18

        """
    )

    parser.add_argument(
        '--log', '-l',
        type=str,
        required=True,
        help='Path to log directory containing dataset subdirectories with train.csv and test.csv, or a single dataset log directory'
    )

    parser.add_argument(
        '--model', '-m',
        type=str,
        required=True,
        help='Model identifier to use (e.g., gpt-4o, claude-3-5-sonnet)'
    )

    parser.add_argument(
        '--filter', '-f', nargs='+', default=None,
        help='Optional filter keywords. Only run datasets whose name equals or starts with (keyword + "_").',
    )

    args = parser.parse_args()

    # Get all dataset log paths
    dataset_log_paths = get_dataset_log_paths(Path(args.log))
    if args.filter:
        dataset_log_paths = [p for p in dataset_log_paths if matches_filters(p.name, args.filter)]

    print(f"Found {len(dataset_log_paths)} dataset(s): {[p.name for p in dataset_log_paths]}")
    print(f"Model: {args.model}")
    print()

    # Run K variation experiments on each dataset
    for i, dataset_log_path in enumerate(dataset_log_paths, 1):
        print(f"[{i}/{len(dataset_log_paths)}] Processing {dataset_log_path.name}")
        run_k_variation_on_dataset(dataset_log_path, args.model)
        print()


if __name__ == '__main__':
    main()
