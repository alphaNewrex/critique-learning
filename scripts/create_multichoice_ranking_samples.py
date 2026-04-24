import json
import random
from pathlib import Path
import pandas as pd

# Set random seed for reproducibility
random.seed(42)

# Configuration
DATASET_PATH = Path("datasets/3-conditions_5-items.jsonl")
OUTPUT_DIR = Path("data_samples/multi_condition_ranking_multichoice")
TRAIN_RATIO = 0.5
NUM_OPTIONS = 4
NUM_TOTAL_SAMPLES = 500

def load_dataset(file_path):
    """Load the JSONL dataset."""
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    random.shuffle(data)
    return data[:NUM_TOTAL_SAMPLES]


def generate_incorrect_options(items, correct_answer, num_options=3):
    """Generate plausible incorrect options.

    Args:
        items: List of items to sort
        correct_answer: The correct sorted order
        num_options: Number of incorrect options to generate

    Returns:
        List of incorrect options (each is a list of items)
    """
    incorrect_options = []

    while len(incorrect_options) < num_options:
        shuffled = items.copy()
        random.shuffle(shuffled)
        if shuffled != correct_answer and shuffled not in incorrect_options:
            incorrect_options.append(shuffled)

    return incorrect_options[:num_options]


def create_multiple_choice_question(entry):
    """Create a multiple choice question from a dataset entry.

    Args:
        entry: Dictionary with 'items', 'conditions', and 'label' keys

    Returns:
        Dictionary with 'prompt' and 'y_true' (correct option index)
    """
    items = entry['items']
    conditions = entry['conditions']
    correct_answer = entry['label']

    # Generate incorrect options
    incorrect_options = generate_incorrect_options(items, correct_answer, NUM_OPTIONS - 1)

    # Combine all options and shuffle
    all_options = [correct_answer] + incorrect_options

    # Randomly determine the position of the correct answer
    correct_index = random.randint(0, NUM_OPTIONS - 1)

    # Create the options list with correct answer at correct_index
    options = []
    correct_pos = 0
    for i in range(NUM_OPTIONS):
        if i == correct_index:
            options.append(correct_answer)
        else:
            options.append(all_options[1 + correct_pos])
            correct_pos += 1

    # Format the question
    conditions_str = str(conditions)
    items_str = str(items)

    prompt = (
        f"Given the following conditions: {conditions_str}, "
        f"sort the list of items {items_str} from left to right. "
        f"Choose the correct order from the provided options. Do not provide any explanation.\n"
    )

    for i, option in enumerate(options, 1):
        prompt += f"Option {i}: {option}\n"

    prompt += (
        f"Respond only in JSON in the format {{\"choice\": N}}, "
        f"where N is 1 for Option 1, 2 for Option 2, and so on."
    )

    return {
        'prompt': prompt,
        'y_true': correct_index + 1  # 1-indexed for the answer
    }


def create_train_test_split(data, train_ratio=TRAIN_RATIO):
    """Split data into train and test sets.

    Args:
        data: List of dataset entries
        train_ratio: Ratio of data to use for training

    Returns:
        Tuple of (train_data, test_data)
    """
    split_idx = int(len(data) * train_ratio)
    train_data = data[:split_idx]
    test_data = data[split_idx:]

    return train_data, test_data


def save_samples(samples, file_path):
    """Save samples to a CSV file.

    Args:
        samples: List of dictionaries with 'prompt' and 'y_true' keys
        file_path: Path to save the CSV file
    """
    if not samples:
        return

    df = pd.DataFrame(samples)
    df.to_csv(file_path, index=False)
    print(f"  Saved {len(samples)} samples to {file_path}")


def main():
    """Main function to create data samples."""
    print("Creating multi-choice ranking data samples...")
    print("=" * 70)

    # Load dataset
    print(f"Loading dataset from {DATASET_PATH}...")
    data = load_dataset(DATASET_PATH)
    print(f"  Loaded {len(data)} examples")

    # Split into train and test
    print(f"\nSplitting data (train ratio: {TRAIN_RATIO})...")
    train_data, test_data = create_train_test_split(data, TRAIN_RATIO)
    print(f"  Train: {len(train_data)} examples")
    print(f"  Test: {len(test_data)} examples")

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {OUTPUT_DIR}")

    # Generate train samples
    print("\nGenerating train samples...")
    train_samples = []
    for entry in train_data:
        sample = create_multiple_choice_question(entry)
        train_samples.append(sample)

    # Generate test samples
    print("Generating test samples...")
    test_samples = []
    for entry in test_data:
        sample = create_multiple_choice_question(entry)
        test_samples.append(sample)

    # Save samples
    print("\nSaving samples...")
    save_samples(train_samples, OUTPUT_DIR / "train.csv")
    save_samples(test_samples, OUTPUT_DIR / "test.csv")

    print("\n" + "=" * 70)
    print("Done! Samples created successfully.")
    print(f"Total train samples: {len(train_samples)}")
    print(f"Total test samples: {len(test_samples)}")

    # Show an example
    if train_samples:
        print("\n" + "=" * 70)
        print("Example train sample:")
        print("-" * 70)
        print(train_samples[0]['prompt'])
        print(f"\nCorrect answer: Option {train_samples[0]['y_true']}")
        print("=" * 70)


if __name__ == "__main__":
    main()
