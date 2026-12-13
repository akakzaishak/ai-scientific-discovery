
"""
Generate numerical observations from the mathematical equation library.

Each sample contains:
- Equation ID and family
- Input values (x)
- Output values (y), with optional Gaussian noise
- Ground-truth equation (used only as the training target)

The ground-truth equation must NOT be included in the LLM input.
"""

import json
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LIBRARY_FILE = PROJECT_ROOT / "01_DATA_GENERATION" / "datasets" / "equation_library.json"
OUTPUT_FILE = PROJECT_ROOT / "01_DATA_GENERATION" / "datasets" / "observations.json"


def load_equation_library():
    with LIBRARY_FILE.open("r", encoding="utf-8") as file:
        return json.load(file)


def generate_samples(
    equations,
    samples_per_equation=100,
    points_per_sample=20,
    noise_std=0.05,
    random_seed=42,
):
    """
    Generate multiple observation samples for each equation.

    Each sample uses a randomly selected x interval.
    """

    rng = np.random.default_rng(random_seed)
    samples = []

    for equation in equations:
        for sample_index in range(samples_per_equation):

            # Use a positive interval for logarithmic equations.
            if equation["family"] == "logarithmic":
                x_min = rng.uniform(0.1, 1.0)
                x_max = rng.uniform(3.0, 5.0)
            else:
                x_min = rng.uniform(-3.0, -1.0)
                x_max = rng.uniform(1.0, 3.0)

            x_values = np.linspace(x_min, x_max, points_per_sample)

            # Evaluate the expression safely using a restricted namespace.
            allowed_functions = {
                "sin": np.sin,
                "cos": np.cos,
                "exp": np.exp,
                "log": np.log,
            }

            y_values = eval(
                equation["expression"],
                {"__builtins__": {}},
                {"x": x_values, **allowed_functions},
            )

            noise = rng.normal(0, noise_std, size=points_per_sample)
            noisy_y = y_values + noise

            samples.append({
                "sample_id": f'{equation["id"]}_{sample_index:04d}',
                "equation_id": equation["id"],
                "family": equation["family"],
                "equation": equation["equation"],
                "expression": equation["expression"],
                "noise_std": noise_std,
                "x": np.round(x_values, 5).tolist(),
                "y": np.round(noisy_y, 5).tolist(),
            })

    return samples


def save_dataset(samples):
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(samples, file, indent=2)

    print(f"\nDataset saved: {OUTPUT_FILE}")
    print(f"Total samples: {len(samples)}")
    print(f"Points per sample: {len(samples[0]['x'])}")
    print(f"Total observations: {len(samples) * len(samples[0]['x'])}")


if __name__ == "__main__":
    equations = load_equation_library()

    samples = generate_samples(
        equations=equations,
        samples_per_equation=30,
        points_per_sample=16,
        noise_std=0.05,
        random_seed=42,
    )

    save_dataset(samples)

    print("\nExample sample:")
    print(json.dumps(samples[0], indent=2))
