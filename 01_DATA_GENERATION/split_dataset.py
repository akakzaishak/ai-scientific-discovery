
"""
Split observations by equation ID to prevent equation leakage.

Training, validation, and test sets contain different equation IDs.
All observations from a particular equation remain in one split.
"""

import json
import random
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "01_DATA_GENERATION" / "datasets"

INPUT_FILE = DATA_DIR / "observations.json"
TRAIN_FILE = DATA_DIR / "train.json"
VAL_FILE = DATA_DIR / "validation.json"
TEST_FILE = DATA_DIR / "test.json"
MANIFEST_FILE = DATA_DIR / "split_manifest.json"

RANDOM_SEED = 42


def load_dataset():
    with INPUT_FILE.open("r", encoding="utf-8") as file:
        return json.load(file)


def split_by_equation(samples):
    """Split complete equation groups, never individual observations."""

    equation_ids = sorted({
        sample["equation_id"] for sample in samples
    })

    if len(equation_ids) < 3:
        raise ValueError("At least three unique equations are required.")

    random_generator = random.Random(RANDOM_SEED)
    random_generator.shuffle(equation_ids)

    total = len(equation_ids)

    train_count = int(total * 0.70)
    val_count = int(total * 0.15)

    # Ensure that all three splits receive at least one equation.
    train_count = max(1, train_count)
    val_count = max(1, val_count)

    if train_count + val_count >= total:
        train_count = total - 2
        val_count = 1

    train_ids = set(equation_ids[:train_count])
    val_ids = set(equation_ids[train_count:train_count + val_count])
    test_ids = set(equation_ids[train_count + val_count:])

    train_samples = [
        sample for sample in samples
        if sample["equation_id"] in train_ids
    ]

    val_samples = [
        sample for sample in samples
        if sample["equation_id"] in val_ids
    ]

    test_samples = [
        sample for sample in samples
        if sample["equation_id"] in test_ids
    ]

    # Verify that no equation appears in more than one split.
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    assert len(train_samples) + len(val_samples) + len(test_samples) == len(samples)

    return (
        train_samples,
        val_samples,
        test_samples,
        train_ids,
        val_ids,
        test_ids,
    )


def save_json(data, path):
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    samples = load_dataset()

    (
        train_samples,
        val_samples,
        test_samples,
        train_ids,
        val_ids,
        test_ids,
    ) = split_by_equation(samples)

    save_json(train_samples, TRAIN_FILE)
    save_json(val_samples, VAL_FILE)
    save_json(test_samples, TEST_FILE)

    manifest = {
        "random_seed": RANDOM_SEED,
        "split_strategy": "grouped_by_equation_id",
        "training_equation_ids": sorted(train_ids),
        "validation_equation_ids": sorted(val_ids),
        "testing_equation_ids": sorted(test_ids),
        "equation_counts": {
            "train": len(train_ids),
            "validation": len(val_ids),
            "test": len(test_ids),
        },
        "sample_counts": {
            "train": len(train_samples),
            "validation": len(val_samples),
            "test": len(test_samples),
        },
    }

    save_json(manifest, MANIFEST_FILE)

    print("\n========== DATASET SPLIT ==========")
    print(f"Total samples:      {len(samples)}")
    print(f"Training samples:   {len(train_samples)}")
    print(f"Validation samples: {len(val_samples)}")
    print(f"Test samples:       {len(test_samples)}")

    print("\nEquation counts:")
    print(f"Training:   {len(train_ids)}")
    print(f"Validation: {len(val_ids)}")
    print(f"Test:       {len(test_ids)}")

    print("\nTraining equation IDs:", sorted(train_ids))
    print("Validation equation IDs:", sorted(val_ids))
    print("Test equation IDs:", sorted(test_ids))

    print("\nEquation family distribution:")

    for split_name, split_samples in [
        ("Training", train_samples),
        ("Validation", val_samples),
        ("Test", test_samples),
    ]:
        families = Counter(sample["family"] for sample in split_samples)
        print(f"{split_name}: {dict(families)}")

    print("\nLeakage verification: PASSED")
    print(f"Files saved in: {DATA_DIR}")


if __name__ == "__main__":
    main()
    