
"""
Prepare supervised fine-tuning data for Qwen2.5-1.5B-Instruct.

Input: numerical observations (x, y)
Target: mathematical expression

The equation and equation family are never exposed in the user prompt.
"""

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "01_DATA_GENERATION" / "datasets"
OUTPUT_DIR = PROJECT_ROOT / "02_LLM_TRAINING" / "data"

SYSTEM_PROMPT = (
    "You are a mathematical equation discovery assistant. "
    "Your task is to infer a mathematical expression that explains "
    "the relationship between the provided numerical x and y observations. "
    "Use simple mathematical expressions whenever possible. "
    "Return only the expression using Python-compatible mathematical notation. "
    "Use x as the input variable and functions such as sin(x), cos(x), "
    "exp(x), and log(x) when appropriate. "
    "Do not include explanations or Markdown."
)


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def format_observations(sample):
    """Format numerical observations without exposing the true equation."""

    observations = []

    for x_value, y_value in zip(sample["x"], sample["y"]):
        observations.append(
            f"({x_value:.5f}, {y_value:.5f})"
        )

    return "\n".join(observations)


def create_training_example(sample):
    """Convert one numerical sample into a chat-format example."""

    user_prompt = (
        "Infer the mathematical relationship between x and y "
        "from the following observations.\n\n"
        "Observations:\n"
        f"{format_observations(sample)}\n\n"
        "Return only the mathematical expression."
    )

    return {
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
            {
                "role": "assistant",
                "content": sample["expression"],
            },
        ]
    }


def prepare_split(split_name):
    input_file = DATA_DIR / f"{split_name}.json"
    output_file = OUTPUT_DIR / f"{split_name}_sft.jsonl"

    samples = load_json(input_file)

    examples = [
        create_training_example(sample)
        for sample in samples
    ]

    with output_file.open("w", encoding="utf-8") as file:
        for example in examples:
            file.write(json.dumps(example, ensure_ascii=False) + "\n")

    print(f"{split_name.capitalize()}:")
    print(f"  Input samples: {len(samples)}")
    print(f"  Output file: {output_file}")

    return examples


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_examples = prepare_split("train")
    validation_examples = prepare_split("validation")
    test_examples = prepare_split("test")

    print("\n========== SFT DATA SUMMARY ==========")
    print(f"Training examples:   {len(train_examples)}")
    print(f"Validation examples: {len(validation_examples)}")
    print(f"Test examples:       {len(test_examples)}")

    print("\n========== EXAMPLE ==========")
    print(json.dumps(
        train_examples[0],
        indent=2,
        ensure_ascii=False
    ))

    print("\nFine-tuning data preparation completed.")


if __name__ == "__main__":
    main()
