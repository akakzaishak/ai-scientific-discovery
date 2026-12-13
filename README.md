# AI Scientific Discovery
### LLM-Assisted Scientific Equation Discovery: A Hybrid Approach Combining Fine-Tuned Language Models and Symbolic Regression

An AI research project exploring how Large Language Models (LLMs), symbolic regression, and numerical optimization can work together to discover mathematical equations from numerical observations.

---

## Overview

Scientific equation discovery aims to identify mathematical relationships that explain observed data.

This project investigates a hybrid approach combining:

- **Fine-tuned LLM:** Qwen2.5-1.5B-Instruct, fine-tuned using QLoRA to generate candidate mathematical expressions.
- **Symbolic Regression:** PySR searches for mathematical expressions that fit observed numerical data.
- **Numerical Optimization:** SciPy `least_squares` optimizes coefficients in LLM-generated candidate expressions.
- **Hybrid Selection:** Candidate models are compared using training error, with final performance measured on independent test observations.

The project also includes a Streamlit application for interacting with the fine-tuned language model and exploring experimental results.

## Objectives

1. Generate a controlled synthetic dataset of mathematical equations.
2. Fine-tune a language model to generate equations from numerical observations.
3. Investigate symbolic regression using PySR.
4. Develop a hybrid equation-selection approach.
5. Evaluate the approaches using independent test observations.
6. Build an interactive application demonstrating the system.

## Project Architecture

```text
AI_Scientific_Discovery/
Ã¢â€â€š
Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ 01_DATA_GENERATION/
Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ generate_equations.py
Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ generate_dataset.py
Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ split_dataset.py
Ã¢â€â€š   Ã¢â€â€Ã¢â€â‚¬Ã¢â€â‚¬ datasets/
Ã¢â€â€š
Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ 02_LLM_TRAINING/
Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ data/
Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ fine_tuned_model/
Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ quantized_model/
Ã¢â€â€š   Ã¢â€â€Ã¢â€â‚¬Ã¢â€â‚¬ prepare_training_data.py
Ã¢â€â€š
Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ 03_SYMBOLIC_REGRESSION/
Ã¢â€â€š
Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ 04_HYBRID_SYSTEM/
Ã¢â€â€š
Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ 05_EVALUATION/
Ã¢â€â€š
Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ 06_APPLICATION/
Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ app.py
Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ llm_inference.py
Ã¢â€â€š   Ã¢â€â€Ã¢â€â‚¬Ã¢â€â‚¬ style.css
Ã¢â€â€š
Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ 07_RESULTS/
Ã¢â€â€š   Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ figures/
Ã¢â€â€š   Ã¢â€â€Ã¢â€â‚¬Ã¢â€â‚¬ tables/
Ã¢â€â€š
Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ 08_NOTEBOOKS/
Ã¢â€â€š
Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ 09_DOCUMENTATION/
Ã¢â€â€š
Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ .streamlit/
Ã¢â€â€š   Ã¢â€â€Ã¢â€â‚¬Ã¢â€â‚¬ config.toml
Ã¢â€â€š
Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ AI_Scientific_Discovery_Model_Conversion.ipynb
Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ requirements.txt
Ã¢â€Å“Ã¢â€â‚¬Ã¢â€â‚¬ README.md
Ã¢â€â€Ã¢â€â‚¬Ã¢â€â‚¬ .gitignore
```

## Dataset Generation

A synthetic dataset was created to evaluate equation discovery under controlled conditions.

### Equation library

The equation generator creates 120 mathematical equations distributed across six families:

| Equation family | Number of equations |
|---|---:|
| Polynomial | 20 |
| Trigonometric | 20 |
| Exponential | 20 |
| Logarithmic | 20 |
| Mixed | 20 |
| Rational | 20 |
| **Total** | **120** |

### Observation generation

For each equation:

- 30 samples are generated.
- Each sample contains 16 numerical observations.
- Gaussian noise with standard deviation 0.05 is added.

This produces:

- 3,600 samples.
- 57,600 numerical observations.

### Dataset splitting

The split is performed by equation ID to prevent samples from the same equation appearing across different partitions.

| Partition | Equations | Samples |
|---|---:|---:|
| Training | 84 | 2,520 |
| Validation | 18 | 540 |
| Test | 18 | 540 |
| **Total** | **120** | **3,600** |

A fixed random seed ensures reproducibility.

## Fine-Tuned Language Model

### Base model

Qwen2.5-1.5B-Instruct.

### Fine-tuning approach

The model was fine-tuned in Google Colab using QLoRA.

| Parameter | Configuration |
|---|---|
| Quantization | 4-bit NF4 |
| Double quantization | Enabled |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Training epochs | 3 |
| Training steps | 474 |
| Training environment | Google Colab, NVIDIA Tesla T4 |

Only approximately 1.182% of the model parameters were trainable.

### Training observations

The final training loss was 0.2079.

Validation loss increased across the three epochs:

| Epoch | Validation loss |
|---|---:|
| 1 | 1.5391 |
| 2 | 1.8478 |
| 3 | 2.0165 |

The best checkpoint was restored using `load_best_model_at_end`.

The model was subsequently merged and converted to GGUF format for local CPU inference through llama.cpp.

### LLM evaluation

On 18 representative test equations:

- Parseable predictions: 18/18.
- Exact equation matches: 0.
- Symbolic equation matches: 0.

This demonstrates that generating syntactically valid mathematical expressions does not necessarily mean recovering the correct underlying equation.

## Symbolic Regression with PySR

PySR was investigated using a separate simulated demonstration dataset.

The hidden equation was:

\[
x = t^2 + 2\sin(t) + \epsilon
\]

where noise was added to the observations.

Configuration:

- 60 observations.
- Input range: [-3, 3].
- Operators: addition, subtraction, multiplication, and sine.
- 40 iterations.

The discovered expression was:

\[
x = t^2 + 2.0023146\sin(t)
\]

This experiment illustrates how symbolic regression can recover an interpretable mathematical expression from noisy observations.

**Note:** This is a separate simulated demonstration, not an additional result from the 120-equation dataset.

## Hybrid Equation Discovery

The hybrid approach combines LLM-generated candidate expressions with numerical optimization and symbolic regression.

The workflow:

1. The fine-tuned LLM generates a candidate equation.
2. Its coefficients are optimized using SciPy `least_squares`.
3. PySR independently searches for a symbolic expression.
4. Both candidates are evaluated using training observations.
5. The candidate with the lower training RMSE is selected.
6. The selected equation is evaluated on held-out test observations.

The independent evaluation uses 18 test equations. For each equation, 11 observations are used for fitting and 5 observations are held out for testing.

## Independent Evaluation Results

The following table reports the independent test results.

| Approach | Mean test RMSE | Median test RMSE |
|---|---:|---:|
| Original LLM | 4.461378 | 1.410699 |
| Optimized LLM | 2.809030 | 0.101986 |
| PySR | 0.121047 | 0.091871 |
| **Hybrid** | **0.118848** | **0.091938** |

### Hybrid selection

- PySR selected for 14 equations.
- Optimized LLM selected for 4 equations.
- Mean test RMSE reduction compared with PySR: approximately 1.82%.

The results suggest that numerical optimization improves LLM-generated candidates and that hybrid selection can provide a small improvement over PySR in this experiment.

However, the evaluation is limited to 18 test equations and five held-out observations per equation. Further experiments are necessary to establish generalization.

## Streamlit Application

The project includes an interactive Streamlit application.

### Application pages

1. **Project Overview:** Introduction to the research and its architecture.
2. **Model Comparison:** Exploration of model performance.
3. **Hybrid Analysis:** Examination of the hybrid selection results.
4. **Equation Evaluation:** Evaluation of equations and numerical predictions.
5. **Live Equation Discovery:** Upload numerical observations, generate an equation using the local fine-tuned LLM, validate the expression, and visualize predictions.
6. **Scientific Conclusions:** Summary of findings, limitations, and future directions.

### Live inference architecture

The live equation-discovery page uses:

- Fine-tuned Qwen2.5-1.5B-Instruct.
- GGUF model format.
- llama.cpp command-line inference.
- SymPy for mathematical expression validation.
- NumPy, Pandas, and Matplotlib for numerical processing and visualization.

**Implementation distinction:** Live inference currently uses the fine-tuned LLM. PySR and hybrid results are presented from previously executed experiments and exported results; the application does not claim to run new PySR or hybrid experiments live.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Hugging Face Transformers | Language model and fine-tuning workflow |
| PEFT | Parameter-efficient fine-tuning |
| QLoRA | Efficient fine-tuning |
| Qwen2.5 | Base language model |
| llama.cpp | Local GGUF inference |
| PySR | Symbolic regression |
| SciPy | Numerical optimization |
| SymPy | Symbolic mathematics and expression validation |
| NumPy | Numerical computing |
| Pandas | Dataset processing |
| Matplotlib | Visualization |
| Streamlit | Interactive application |

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/akakzaishak/AI-Scientific-Discovery.git
cd AI-Scientific-Discovery
```



### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Prepare the local language model

The large GGUF model and model weights are not included in this Git repository.

To enable live LLM inference, obtain the project model separately and place it in:

```text
02_LLM_TRAINING/quantized_model/
```

The expected model filename is:

```text
qwen2.5-1.5b-scientific-discovery-Q4_K_M.gguf
```

You must also install or obtain a compatible llama.cpp Windows executable. Configure the model and executable paths as required by `06_APPLICATION/llm_inference.py`.

Without these external model assets, the application can still be explored, but live LLM inference will not be available.

### 5. Run the application

From the project root:

```powershell
streamlit run 06_APPLICATION/app.py
```

Streamlit will provide the local application URL in the terminal.

## Repository Contents and Model Files

Large model files are intentionally excluded from this repository to keep Git cloning and version control manageable.

Excluded files include:

- GGUF quantized model.
- LoRA adapter weights.
- Local Python virtual environments.
- llama.cpp binaries and tools.

The scripts, training configuration, datasets, experimental results, and documentation are maintained separately in the repository.

## Limitations

- The LLM did not achieve exact or symbolic recovery on the evaluated test equations.
- Validation loss increased during fine-tuning, indicating overfitting.
- Independent evaluation includes only 18 test equations.
- Each independent test uses five held-out observations.
- PySR and hybrid experiments have not been integrated into the live application workflow.
- Synthetic datasets do not fully represent real scientific measurements.
- Successful equation fitting does not prove that a discovered expression represents a real scientific law.

## Future Work

- Improve training data diversity and equation complexity.
- Investigate better fine-tuning strategies and regularization.
- Expand independent testing across more equations and observations.
- Explore additional symbolic operators and search strategies.
- Integrate live PySR and hybrid discovery into the application.
- Evaluate the system on real scientific datasets.
- Improve equation interpretability and uncertainty estimation.

## Reproducibility

The project uses fixed random seeds for dataset generation and splitting. Training and evaluation configurations are documented in the project notebooks and scripts.

For reproducible experiments, use the same dataset versions, model checkpoint, software dependencies, and evaluation protocol.

## Authors

**AI Engineering Project Ã¢â‚¬â€ Academic Year 2026Ã¢â‚¬â€œ2027**

Ferhat Abbas SÃƒÂ©tif 1 University  
Faculty of Sciences Ã¢â‚¬â€ Computer Science Department

## Disclaimer

This project is an academic research prototype exploring AI-assisted mathematical equation discovery. It is not a validated scientific discovery system and should not be used to establish scientific laws without independent verification.

## License

A license has not yet been selected. Until one is added, all rights are reserved by the copyright holders.
