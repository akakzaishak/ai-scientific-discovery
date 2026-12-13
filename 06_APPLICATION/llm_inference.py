
import subprocess
import re
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "02_LLM_TRAINING"
    / "quantized_model"
    / "qwen2.5-1.5b-scientific-discovery-Q4_K_M.gguf"
)

LLAMA_CLI = (
    PROJECT_ROOT
    / "tools"
    / "llama.cpp"
    / "llama-cli.exe"
)


# ============================================================
# MODEL VALIDATION
# ============================================================

def check_model():

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Fine-tuned GGUF model not found:\n{MODEL_PATH}"
        )

    if not LLAMA_CLI.is_file():
        raise FileNotFoundError(
            f"llama.cpp executable not found:\n{LLAMA_CLI}"
        )

    return True


# ============================================================
# PROMPT
# ============================================================

def build_prompt(observations):

    observations_text = ", ".join(
        f"({x:.8g}, {y:.8g})"
        for x, y in observations
    )

    return (
        "<|im_start|>system\n"
        "You are a mathematical equation discovery assistant. "
        "Infer a candidate mathematical equation from numerical "
        "observations. Use x as the independent variable and y "
        "as the dependent variable. "
        "Return only one mathematical expression for y. "
        "Do not include explanations or interactive commands.\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"Given these observations: {observations_text}, "
        "find a mathematical equation that fits them. "
        "Return only the equation.\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


# ============================================================
# EXTRACT MODEL RESPONSE
# ============================================================


def extract_equation(stdout):

    if not stdout or not stdout.strip():
        raise RuntimeError("llama.cpp returned empty output.")

    # Remove ANSI escape sequences.
    output = re.sub(
        r"\x1b\[[0-9;]*[A-Za-z]",
        "",
        stdout
    )

    # Remove llama.cpp performance statistics.
    output = re.split(
        r"\[\s*Prompt\s*:",
        output,
        maxsplit=1,
        flags=re.IGNORECASE
    )[0]

    assistant_marker = "<|im_start|>assistant"

    if assistant_marker in output:

        response = output.rsplit(
            assistant_marker,
            1
        )[-1]

    else:

        # Fallback for long prompts where the assistant
        # marker is not present in the captured output.
        response = output.rsplit(
            "<|im_end|>",
            1
        )[-1]

        # If special tokens were not displayed, use the
        # final non-empty output line.
        if not response.strip():

            lines = [
                line.strip()
                for line in output.splitlines()
                if line.strip()
            ]

            response = lines[-1] if lines else ""

    # Remove remaining special tokens.
    response = response.replace("<|im_end|>", "")
    response = response.replace("<|endoftext|>", "")

    lines = [
        line.strip()
        for line in response.splitlines()
        if line.strip()
    ]

    if not lines:
        raise RuntimeError(
            "No generated response was found."
        )

    # Search from the end for the generated expression.
    for line in reversed(lines):

        line = line.strip("`'\" ")

        line = re.sub(
            r"^(?:equation|answer|result)\s*:\s*",
            "",
            line,
            flags=re.IGNORECASE
        )

        line = re.sub(
            r"^y\s*=\s*",
            "",
            line,
            flags=re.IGNORECASE
        )

        if line.startswith(">"):
            continue

        if line.startswith("/"):
            continue

        if any(
            phrase in line.lower()
            for phrase in [
                "loading model",
                "available commands",
                "add text files",
                "llama.cpp",
                "exiting",
                "build      :",
                "model      :",
            ]
        ):
            continue

        if re.search(
            r"[a-zA-Z0-9]",
            line
        ) and re.search(
            r"[+\-*/^()]|sin|cos|exp|log|sqrt",
            line,
            flags=re.IGNORECASE
        ):
            return line

    raise RuntimeError(
        "Could not extract a mathematical equation "
        "from llama.cpp output.\n"
        f"Raw output:\n{output[-2000:]}"
    )


# ============================================================
# GENERATE EQUATION
# ============================================================

def generate_equation(observations, max_tokens=80):

    check_model()

    if not isinstance(observations, (list, tuple)):
        raise TypeError(
            "Observations must be a list of (x, y) pairs."
        )

    if len(observations) < 3:
        raise ValueError(
            "Please provide at least 3 observations."
        )

    for point in observations:

        if len(point) != 2:
            raise ValueError(
                "Each observation must contain exactly two values."
            )

        x, y = point

        if not isinstance(x, (int, float)):
            raise TypeError(
                "Observation x values must be numeric."
            )

        if not isinstance(y, (int, float)):
            raise TypeError(
                "Observation y values must be numeric."
            )

    prompt = build_prompt(observations)

    command = [
        str(LLAMA_CLI),
        "-m", str(MODEL_PATH),
        "-p", prompt,
        "-n", str(max_tokens),
        "--temp", "0.1",
        "-c", "2048",
        "-ngl", "0",
        "-t", "4",
        "--single-turn",
        "--simple-io",
        "--no-display-prompt",
    ]

    try:

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=300,
            encoding="utf-8",
            errors="replace",
        )

    except subprocess.TimeoutExpired:

        raise TimeoutError(
            "Model inference exceeded 300 seconds. "
            "Try fewer observations or check available RAM."
        )

    if result.returncode != 0:

        raise RuntimeError(
            "Model inference failed.\n"
            f"STDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        )

    equation = extract_equation(
        result.stdout
    )

    return equation


# ============================================================
# DIRECT TEST
# ============================================================

if __name__ == "__main__":

    test_observations = [
        (1, 3),
        (2, 7),
        (3, 13),
        (4, 21),
    ]

    print("=" * 55)
    print("LLM SCIENTIFIC EQUATION DISCOVERY")
    print("=" * 55)

    try:

        print("\nLoading fine-tuned model...")

        prediction = generate_equation(
            test_observations
        )

        print("\nObservations:")

        for x, y in test_observations:
            print(f"x = {x}, y = {y}")

        print("\nMODEL PREDICTION:")
        print(prediction)

    except Exception as error:

        print("\nERROR:")
        print(error)

    print("\n" + "=" * 55)
