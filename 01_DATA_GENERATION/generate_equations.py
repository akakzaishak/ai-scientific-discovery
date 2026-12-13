
"""
Generate a larger mathematical equation library.

120 equations across 6 families:
- Polynomial
- Trigonometric
- Exponential
- Logarithmic
- Mixed
- Rational

Random coefficients create distinct equation instances.
"""

import json
import random
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_FILE = (
    PROJECT_ROOT
    / "01_DATA_GENERATION"
    / "datasets"
    / "equation_library.json"
)

SEED = 42
EQUATIONS_PER_FAMILY = 20


def number(value):
    """Format coefficients consistently."""
    value = round(float(value), 2)
    if value == 0:
        value = 0.1
    return str(value)


def build_equation_library():
    rng = random.Random(SEED)
    equations = []

    def add(family, expression, complexity, domain="all real x"):
        equation_id = f"eq_{len(equations) + 1:03d}"

        equations.append({
            "id": equation_id,
            "family": family,
            "equation": f"y = {expression}",
            "expression": expression,
            "complexity": complexity,
            "domain": domain,
        })

    # 1. Polynomial equations
    for _ in range(EQUATIONS_PER_FAMILY):
        a = number(rng.choice([-2, -1, 1, 2, 3]) * rng.uniform(0.5, 2))
        b = number(rng.uniform(-3, 3))
        c = number(rng.uniform(-3, 3))
        degree = rng.choice([2, 3, 4])

        expression = f"{a}*x**{degree} + {b}*x + {c}"
        add("polynomial", expression, degree + 3)

    # 2. Trigonometric equations
    for _ in range(EQUATIONS_PER_FAMILY):
        a = number(rng.uniform(0.5, 3))
        b = number(rng.choice([1, 2, 3]))
        c = number(rng.uniform(-2, 2))

        expression = f"{a}*sin({b}*x) + {c}"
        add("trigonometric", expression, 4)

    # 3. Exponential equations
    for _ in range(EQUATIONS_PER_FAMILY):
        a = number(rng.uniform(0.5, 3))
        b = number(rng.choice([-1.0, -0.5, 0.5, 1.0]))
        c = number(rng.uniform(-2, 2))

        expression = f"{a}*exp({b}*x) + {c}"
        add("exponential", expression, 4)

    # 4. Logarithmic equations
    for _ in range(EQUATIONS_PER_FAMILY):
        a = number(rng.uniform(0.5, 3))
        b = number(rng.uniform(0.5, 3))
        c = number(rng.uniform(-2, 2))

        expression = f"{a}*log(x + {b}) + {c}"
        add("logarithmic", expression, 4, domain=f"x > {-float(b)}")

    # 5. Mixed equations
    for _ in range(EQUATIONS_PER_FAMILY):
        a = number(rng.uniform(0.5, 2))
        b = number(rng.uniform(0.5, 2))
        c = number(rng.uniform(-2, 2))

        expression = f"{a}*x**2 + {b}*sin(x) + {c}"
        add("mixed", expression, 6)

    # 6. Rational equations
    for _ in range(EQUATIONS_PER_FAMILY):
        a = number(rng.uniform(0.5, 3))
        b = number(rng.uniform(0.5, 3))
        c = number(rng.uniform(-2, 2))

        expression = f"{a}/(x**2 + {b}) + {c}"
        add("rational", expression, 5)

    return equations


def save_equation_library(equations):
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(equations, file, indent=4)

    print(f"Equation library saved: {OUTPUT_FILE}")
    print(f"Total equations: {len(equations)}")

    print("\nFamily distribution:")
    for family in sorted(set(eq["family"] for eq in equations)):
        count = sum(eq["family"] == family for eq in equations)
        print(f"  {family}: {count}")


if __name__ == "__main__":
    library = build_equation_library()
    save_equation_library(library)
