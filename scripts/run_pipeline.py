import argparse
import datetime
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from pipeline.prompt_library import SYSTEM_PROMPT_BASE, prompt_template_base, prompt_template_summary
from pipeline.pipeline import CritiquePipeline
from pipeline.utils import matches_filters

DEFAULT_OUTPUT_DIR = Path('logs') / datetime.datetime.now().strftime('%Y%m%d_%H%M%S')


def run_all_experiments(dataset_path, base_model, output_dir=DEFAULT_OUTPUT_DIR):
    """
    Run the full pipeline on a dataset.

    Args:
        dataset_path: Path to dataset directory containing train.csv and test.csv
                      (e.g., 'data_samples/anime_sample_1')
        base_model: Model identifier to use
        output_dir: Root directory under which results are written. The actual
                    log directory is `output_dir / <model_name> / <dataset_name>`.
    """
    print('-'*75)
    print('-'*75)
    print('-'*75)

    dataset_path = Path(dataset_path)
    dataset_name = dataset_path.name
    base_model_name = base_model.split('/')[-1]

    print(f'Running pipeline on: {dataset_name}')

    # Load data from new structure
    train_df = pd.read_csv(dataset_path / 'train.csv')
    test_df = pd.read_csv(dataset_path / 'test.csv')
    log_dir = Path(output_dir) / base_model_name / dataset_name
    log_dir.mkdir(parents=True, exist_ok=True)

    pipeline = CritiquePipeline(
        system_prompt=SYSTEM_PROMPT_BASE,
        prompt_template=prompt_template_base,
        test_log_path=str(log_dir / 'test.csv'),
        base_model=base_model
    )

    time_stats = {}

    print(f"Saving train results to: {log_dir / 'train.csv'}")
    start_time = time.time()
    train_df = pipeline.train(train_df,
                              generate_reflections=True,
                              generate_summary=True,
                              train_rag=True,
                              train_log_path=str(log_dir / 'train.csv'))
    time_stats['train'] = time.time() - start_time
    print(f"Saving test results to: {log_dir / 'test.csv'}")

    start_time = time.time()
    test_df = pipeline.generate_predictions_initial(test_df)
    time_stats['generate_predictions_initial'] = time.time() - start_time

    start_time = time.time()
    test_df = pipeline.generate_predictions_few_shot(test_df, '_fewshot_k5_rag_no_reflections', k=5, use_reflections=False)
    time_stats['generate_predictions_few_shot_k5_rag_no_reflections'] = time.time() - start_time

    start_time = time.time()
    test_df = pipeline.generate_predictions_summary(test_df, suffix='_summary_reflections', prompt_template=prompt_template_summary)
    time_stats['generate_predictions_summary_reflections'] = time.time() - start_time

    start_time = time.time()
    test_df = pipeline.generate_predictions_few_shot(test_df, '_fewshot_k5_rag_reflections', k=5)
    time_stats['generate_predictions_few_shot_k5_rag_reflections'] = time.time() - start_time

    start_time = time.time()
    test_df = pipeline.generate_predictions_few_shot(test_df, '_fewshot_k5_rag_reflections_summary', k=5, use_summary_reflections=True)
    time_stats['generate_predictions_few_shot_k5_rag_reflections_summary'] = time.time() - start_time

    start_time = time.time()
    test_df = pipeline.generate_predictions_consistency(test_df)
    time_stats['generate_predictions_consistency'] = time.time() - start_time

    time_stats['total'] = sum(time_stats.values())

    with open(log_dir / 'time_stats.json', 'w') as f:
        json.dump(time_stats, f, indent=2)


def get_dataset_paths(path: Path, filters: list[str] = None) -> list[Path]:
    """
    Get list of dataset paths from a path.

    If path is a dataset directory (contains train.csv), return [path].
    If path is a parent directory, return all subdirectories that contain train.csv.

    Args:
        path: Path to dataset or parent directory
        filters: Optional list of keywords. A keyword K matches a dataset D if
                 D == K or D starts with K + "_".
    """
    path = Path(path)

    if (path / 'train.csv').exists():
        return [path]

    dataset_paths = []
    for subdir in sorted(path.iterdir()):
        if subdir.is_dir() and (subdir / 'train.csv').exists():
            dataset_paths.append(subdir)

    if not dataset_paths:
        raise ValueError(f"No valid datasets found in {path}. Expected directories containing train.csv")

    # Apply filters if provided. A keyword K matches a dataset D if D == K or
    # D starts with K + "_". This lets "anime" match every "anime_sample_*"
    # without "anime_sample_1" also matching "anime_sample_10".
    if filters:
        dataset_paths = [p for p in dataset_paths if matches_filters(p.name, filters)]

        if not dataset_paths:
            raise ValueError(f"No datasets matched the filters: {filters}")

    return dataset_paths


def main():
    parser = argparse.ArgumentParser(
        description='Run the critique learning pipeline on datasets.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run on a single dataset with one model
  python scripts/run_pipeline.py --dataset data_samples/anime_sample_1 --model gpt-4o

  # Run on a single dataset with multiple models
  python scripts/run_pipeline.py --dataset data_samples/anime_sample_1 --model gpt-4o claude-3-5-sonnet

  # Run on all datasets in a directory with one model
  python scripts/run_pipeline.py --dataset data_samples/ --model gpt-4o

  # Run on all datasets in a directory with multiple models
  python scripts/run_pipeline.py --dataset data_samples/ --model gpt-4o claude-3-5-sonnet meta-llama/Llama-3-70b

  # Run only movie and anime datasets
  python scripts/run_pipeline.py --dataset data_samples/ --model gpt-4o --filter movie anime

  # Run only book datasets
  python scripts/run_pipeline.py --dataset data_samples/ --model gpt-4o -f book
        """
    )

    parser.add_argument(
        '--dataset', '-d',
        type=str,
        required=True,
        help='Path to a dataset directory (containing train.csv and test.csv) or a parent directory containing multiple dataset directories'
    )

    parser.add_argument(
        '--model', '-m',
        type=str,
        nargs='+',
        required=True,
        help='One or more model identifiers to use (e.g., gpt-4o, claude-3-5-sonnet)'
    )

    parser.add_argument(
        '--filter', '-f',
        type=str,
        nargs='+',
        required=False,
        help='Optional filter keywords. Only run datasets whose name equals or starts with (keyword + "_") (e.g., -f movie anime)'
    )

    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help='Root output directory. Each run writes to <output-dir>/<model>/<dataset>/. '
             'Default: logs/<wallclock-timestamp>/'
    )

    args = parser.parse_args()

    dataset_paths = get_dataset_paths(args.dataset, filters=args.filter)
    models = args.model
    output_dir = Path(args.output_dir)

    print(f"Found {len(dataset_paths)} dataset(s): {[p.name for p in dataset_paths]}")
    print(f"Running with {len(models)} model(s): {models}")
    print(f"Writing to: {output_dir}")
    print()

    total_runs = len(dataset_paths) * len(models)
    current_run = 0

    for model in models:
        for dataset_path in dataset_paths:
            current_run += 1
            print(f"[{current_run}/{total_runs}] Running {dataset_path.name} with {model}")
            run_all_experiments(dataset_path, model, output_dir=output_dir)
            print()


if __name__ == '__main__':
    main()