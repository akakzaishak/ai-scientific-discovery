
from pathlib import Path
import sys
import re
import time
import textwrap

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "07_RESULTS" / "tables"

sys.path.insert(0, str(APP_DIR))

from llm_inference import generate_equation

st.set_page_config(
    page_title="AI Scientific Discovery",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MAX_LLM_OBSERVATIONS = 16


# ============================================================
# LOAD EXTERNAL CSS AND HTML
# ============================================================

def load_css():
    css_file = APP_DIR / "style.css"

    if not css_file.exists():
        st.error(f"CSS file not found: {css_file}")
        st.stop()

    css = css_file.read_text(encoding="utf-8")

    # Inject CSS globally into the Streamlit application.
    st.markdown(
        f"<style>{css}</style>",
        unsafe_allow_html=True,
    )


def render_html(content):
    """Render HTML directly without Markdown code-block formatting."""
    st.html(textwrap.dedent(content).strip())


load_css()


# ============================================================
# SESSION STATE
# ============================================================

if "live_csv_version" not in st.session_state:
    st.session_state.live_csv_version = 0

if "live_result" not in st.session_state:
    st.session_state.live_result = None


def clear_live_data():
    """Reset the uploader and all live discovery results."""
    st.session_state.live_csv_version += 1
    st.session_state.live_result = None


# ============================================================
# LOAD EXPERIMENTAL RESULTS
# ============================================================

@st.cache_data
def load_data():

    comparison = pd.read_csv(
        RESULTS_DIR / "final_model_comparison.csv"
    )

    selection = pd.read_csv(
        RESULTS_DIR / "hybrid_selection.csv"
    )

    details = pd.read_csv(
        RESULTS_DIR / "independent_test_results.csv"
    )

    required_files = [
        (comparison, "final_model_comparison.csv"),
        (selection, "hybrid_selection.csv"),
        (details, "independent_test_results.csv"),
    ]

    for dataframe, filename in required_files:
        if dataframe.empty:
            raise ValueError(f"{filename} contains no data.")

    return comparison, selection, details


try:
    comparison, selection, details = load_data()

except Exception as error:
    st.error(f"Could not load experimental results: {error}")
    st.stop()


# ============================================================
# EQUATION UTILITIES
# ============================================================

def clean_equation(equation_text):
    """Clean the model response before parsing."""

    if equation_text is None:
        raise ValueError("The model returned no equation.")

    equation = str(equation_text).strip()

    if not equation:
        raise ValueError("The model returned an empty equation.")

    equation = equation.strip("`'\" ")

    lines = [
        line.strip()
        for line in equation.splitlines()
        if line.strip()
    ]

    if not lines:
        raise ValueError("No equation was found.")

    equation = lines[0]

    equation = re.sub(
        r"^(?:equation|answer|result)\s*:\s*",
        "",
        equation,
        flags=re.IGNORECASE,
    )

    equation = re.sub(
        r"^y\s*=\s*",
        "",
        equation,
        flags=re.IGNORECASE,
    )

    equation = equation.strip()

    if equation.startswith("/"):
        raise ValueError(
            "The model returned a llama.cpp command instead of an equation."
        )

    invalid_phrases = [
        "loading model",
        "available commands",
        "add text files",
        "llama.cpp",
        "exiting",
    ]

    if any(phrase in equation.lower() for phrase in invalid_phrases):
        raise ValueError(
            "The model returned terminal information instead of an equation."
        )

    return equation


def parse_equation(equation_text):

    equation = clean_equation(equation_text)

    equation = equation.replace("^", "**")
    equation = equation.replace("×", "*")
    equation = equation.replace("÷", "/")

    equation = re.sub(r"\bn\b", "x", equation)

    x = sp.Symbol("x")

    allowed_names = {
        "x": x,
        "pi": sp.pi,
        "e": sp.E,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "exp": sp.exp,
        "log": sp.log,
        "sqrt": sp.sqrt,
        "abs": sp.Abs,
    }

    try:

        expression = sp.sympify(
            equation,
            locals=allowed_names,
            evaluate=True,
        )

        unknown_symbols = expression.free_symbols - {x}

        if unknown_symbols:
            raise ValueError(
                f"Unsupported variables: {unknown_symbols}"
            )

        return expression

    except Exception as error:

        raise ValueError(
            f"Could not interpret equation '{equation}': {error}"
        )


def evaluate_equation(expression, x_values):

    x = sp.Symbol("x")

    function = sp.lambdify(
        x,
        expression,
        modules=["numpy", {"Abs": np.abs}],
    )

    with np.errstate(all="ignore"):

        predictions = np.asarray(
            function(np.asarray(x_values, dtype=float))
        )

    if predictions.ndim == 0:

        predictions = np.full(
            len(x_values),
            float(predictions),
        )

    predictions = np.asarray(
        predictions,
        dtype=float,
    ).reshape(-1)

    if len(predictions) != len(x_values):
        raise ValueError(
            "The equation did not produce one prediction per observation."
        )

    if not np.all(np.isfinite(predictions)):
        raise ValueError(
            "The equation produced invalid numerical values."
        )

    return predictions


def calculate_metrics(y_true, y_pred):

    rmse = float(
        np.sqrt(np.mean((y_true - y_pred) ** 2))
    )

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_total = np.sum((y_true - np.mean(y_true)) ** 2)

    if ss_total == 0:
        r2 = float("nan")
    else:
        r2 = float(1 - ss_res / ss_total)

    return rmse, r2


# ============================================================
# DATA PREPARATION
# ============================================================

def prepare_observations(df):

    if not {"x", "y"}.issubset(df.columns):
        raise ValueError(
            "The input data must contain X and Y columns."
        )

    result = df[["x", "y"]].copy()

    result["x"] = pd.to_numeric(
        result["x"],
        errors="coerce",
    )

    result["y"] = pd.to_numeric(
        result["y"],
        errors="coerce",
    )

    result = result.replace(
        [np.inf, -np.inf],
        np.nan,
    ).dropna()

    if len(result) < 3:
        raise ValueError(
            "At least three valid observations are required."
        )

    if result["x"].duplicated().any():
        raise ValueError(
            "Duplicate X values are not supported."
        )

    return result.sort_values(
        "x"
    ).reset_index(drop=True)


def select_llm_observations(df):
    """Select at most 16 evenly distributed observations for Qwen."""

    if len(df) <= MAX_LLM_OBSERVATIONS:
        return df.copy()

    indices = np.linspace(
        0,
        len(df) - 1,
        MAX_LLM_OBSERVATIONS,
        dtype=int,
    )

    return df.iloc[indices].copy()


# ============================================================
# HEADER AND TOP NAVIGATION
# ============================================================

render_html(
    """
    <div class="main-header">

        <div class="brand-container">

            <div class="brand-icon">🧪</div>

            <div class="brand-text">

                <div class="brand-title">
                    Scientific Discovery
                </div>

                <div class="brand-subtitle">
                    AI Research Platform
                </div>

            </div>

        </div>

        <div class="research-badge-container">

            <span class="research-badge">
                ● Research Demo
            </span>

        </div>

    </div>
    """
)

st.write("")

render_html(
    """
    <div class="section-label">
        Main navigation
    </div>
    """
)

page = st.radio(
    "Navigation",
    [
        "Project Overview",
        "Model Comparison",
        "Hybrid Analysis",
        "Equation Evaluation",
        "Live Equation Discovery",
        "Scientific Conclusions",
    ],
    horizontal=True,
    label_visibility="collapsed",
    key="main_navigation",
)

st.write("")


# ============================================================
# PAGE 1: PROJECT OVERVIEW
# ============================================================

if page == "Project Overview":

    st.title("AI-Assisted Scientific Equation Discovery")

    render_html(
        """
        <div class="app-subtitle">
            A hybrid approach combining Large Language Models and Symbolic
            Regression to identify mathematical relationships from
            numerical observations.
        </div>
        """
    )

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Generated Equations", "120")
    col2.metric("Numerical Samples", "3,600")
    col3.metric("Test Equations", "18")
    col4.metric("Observations / Sample", "16")

    st.subheader("System Architecture")

    architecture = [
        (
            "01",
            "Data Generation",
            "Generate synthetic equations and numerical observations.",
        ),
        (
            "02",
            "LLM Fine-Tuning",
            "Fine-tune Qwen2.5-1.5B-Instruct using QLoRA.",
        ),
        (
            "03",
            "Symbolic Regression",
            "Use PySR to search independently for equations.",
        ),
        (
            "04",
            "Hybrid Optimization",
            "Optimize LLM candidates and compare with PySR.",
        ),
        (
            "05",
            "Evaluation",
            "Evaluate performance on independent observations.",
        ),
        (
            "06",
            "Live Discovery",
            "Upload data and generate a candidate equation locally.",
        ),
    ]

    for number, title, description in architecture:

        with st.container(border=True):

            c1, c2 = st.columns([0.7, 5])

            c1.markdown(f"### {number}")

            c2.markdown(
                f"**{title}**  \n{description}"
            )

    st.success(
        "The application combines stored experimental results "
        "with a live local LLM inference interface."
    )


# ============================================================
# PAGE 2: MODEL COMPARISON
# ============================================================

elif page == "Model Comparison":

    st.title("Experimental Model Comparison")

    render_html(
        """
        <div class="app-subtitle">
            Independent test performance across 18 unseen equations.
        </div>
        """
    )

    st.subheader("Mean Test RMSE")

    chart_data = comparison[
        ["Model", "Mean test RMSE"]
    ].set_index("Model")

    st.bar_chart(chart_data)

    st.subheader("Detailed Metrics")

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True,
    )

    hybrid_rows = comparison.loc[
        comparison["Model"] == "Improved Hybrid",
        "Mean test RMSE",
    ]

    pysr_rows = comparison.loc[
        comparison["Model"] == "PySR",
        "Mean test RMSE",
    ]

    if not hybrid_rows.empty and not pysr_rows.empty:

        hybrid_rmse = float(hybrid_rows.iloc[0])
        pysr_rmse = float(pysr_rows.iloc[0])

        improvement = (
            (pysr_rmse - hybrid_rmse) / pysr_rmse * 100
            if pysr_rmse != 0 else 0
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Hybrid Mean Test RMSE",
            f"{hybrid_rmse:.5f}",
        )

        col2.metric(
            "Improvement over PySR",
            f"{improvement:.2f}%",
        )

    st.caption(
        "Lower RMSE indicates better predictive accuracy."
    )


# ============================================================
# PAGE 3: HYBRID ANALYSIS
# ============================================================

elif page == "Hybrid Analysis":

    st.title("Hybrid Model Selection")

    render_html(
        """
        <div class="app-subtitle">
            Selection between optimized LLM candidates and PySR
            using training RMSE.
        </div>
        """
    )

    selection_chart = selection.set_index("selected_model")

    st.subheader("Selected Models")

    st.bar_chart(selection_chart["count"])

    total = int(selection["count"].sum())

    for _, row in selection.iterrows():

        percentage = (
            row["count"] / total * 100
            if total else 0
        )

        st.write(
            f"**{row['selected_model']}**: "
            f"{int(row['count'])} equations ({percentage:.1f}%)"
        )

    st.divider()

    st.subheader("Selection Interpretation")

    st.markdown(
        """
        - PySR was selected for most test equations.
        - The optimized LLM candidate was selected for four equations.
        - The LLM contribution is complementary to symbolic regression.
        """
    )


# ============================================================
# PAGE 4: EQUATION EVALUATION
# ============================================================

elif page == "Equation Evaluation":

    st.title("Per-Equation Evaluation")

    render_html(
        """
        <div class="app-subtitle">
            Explore independent test performance for each test equation.
        </div>
        """
    )

    equation_ids = details["id"].tolist()

    selected_id = st.selectbox(
        "Select an equation",
        equation_ids,
    )

    row = details.loc[
        details["id"] == selected_id
    ].iloc[0]

    st.subheader(f"Equation ID: {selected_id}")

    st.code(
        str(row["ground_truth"]),
        language="python",
    )

    metrics = {
        "Original LLM": row["llm_test_rmse"],
        "Optimized LLM": row["optimized_llm_test_rmse"],
        "PySR": row["pysr_test_rmse"],
        "Hybrid": row["hybrid_test_rmse"],
    }

    col1, col2 = st.columns(2)

    col1.metric(
        "Selected Model",
        str(row["selected_model"]),
    )

    col2.metric(
        "Hybrid Test RMSE",
        f"{row['hybrid_test_rmse']:.5f}",
    )

    st.subheader("Model Performance")

    metrics_df = pd.DataFrame(
        list(metrics.items()),
        columns=["Model", "Test RMSE"],
    ).set_index("Model")

    st.bar_chart(metrics_df)

    st.divider()

    st.subheader("All Equation Results")

    st.dataframe(
        details,
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# PAGE 5: LIVE EQUATION DISCOVERY
# ============================================================

elif page == "Live Equation Discovery":

    st.title("Live Equation Discovery")

    render_html(
        """
        <div class="app-subtitle">
            Upload numerical observations or enter them manually.
            The fine-tuned Qwen model proposes an equation, which is
            interpreted and evaluated using mathematical tools.
        </div>
        """
    )

    st.info(
        "For large datasets, up to 16 evenly distributed observations "
        "are sent to Qwen. The generated equation is evaluated against "
        "all valid observations."
    )

    st.warning(
        "This page currently runs LLM inference only. PySR and the "
        "complete hybrid pipeline are not run on uploaded datasets."
    )

    st.divider()

    st.subheader("1. Choose Your Data Source")

    data_source = st.radio(
        "Input method",
        ["Upload CSV File", "Enter Manually"],
        horizontal=True,
        key="live_data_source",
    )

    input_df = None

    # --------------------------------------------------------
    # CSV UPLOAD
    # --------------------------------------------------------

    if data_source == "Upload CSV File":

        st.subheader("Upload Experimental Data")

        upload_col, clear_col = st.columns([4, 1])

        upload_key = (
            f"live_csv_upload_{st.session_state.live_csv_version}"
        )

        with upload_col:

            uploaded_file = st.file_uploader(
                "Choose a CSV file",
                type=["csv"],
                key=upload_key,
            )

        with clear_col:

            st.write("")

            st.button(
                "Clear",
                key="clear_live_csv",
                use_container_width=True,
                on_click=clear_live_data,
            )

        if uploaded_file is not None:

            try:

                csv_df = pd.read_csv(uploaded_file)

                if csv_df.empty:

                    st.error("The CSV file is empty.")

                elif len(csv_df.columns) < 2:

                    st.error(
                        "The CSV must contain at least two columns."
                    )

                else:

                    st.success(
                        f"Uploaded: {uploaded_file.name}"
                    )

                    st.write("Data preview")

                    st.dataframe(
                        csv_df.head(20),
                        use_container_width=True,
                        hide_index=True,
                    )

                    st.caption(
                        f"{len(csv_df)} rows | "
                        f"{len(csv_df.columns)} columns"
                    )

                    st.subheader("Select Variables")

                    columns = csv_df.columns.tolist()

                    col1, col2 = st.columns(2)

                    with col1:

                        x_column = st.selectbox(
                            "Independent variable (X)",
                            columns,
                            index=0,
                            key=(
                                f"live_x_column_"
                                f"{st.session_state.live_csv_version}"
                            ),
                        )

                    with col2:

                        y_column = st.selectbox(
                            "Dependent variable (Y)",
                            columns,
                            index=min(1, len(columns) - 1),
                            key=(
                                f"live_y_column_"
                                f"{st.session_state.live_csv_version}"
                            ),
                        )

                    if x_column == y_column:

                        st.error(
                            "Select two different columns."
                        )

                    else:

                        input_df = csv_df[
                            [x_column, y_column]
                        ].copy()

                        input_df.columns = ["x", "y"]

            except Exception as error:

                st.error(
                    f"Could not read CSV: {error}"
                )

    # --------------------------------------------------------
    # MANUAL INPUT
    # --------------------------------------------------------

    else:

        st.subheader("Enter Numerical Observations")

        default_data = pd.DataFrame({
            "x": [1.0, 2.0, 3.0, 4.0],
            "y": [3.0, 7.0, 13.0, 21.0],
        })

        input_df = st.data_editor(
            default_data,
            num_rows="dynamic",
            use_container_width=True,
            key="manual_observations",
        )

    # --------------------------------------------------------
    # DATA PREPARATION
    # --------------------------------------------------------

    if input_df is not None:

        st.divider()

        st.subheader("2. Prepare Observations")

        try:

            numeric_df = prepare_observations(input_df)

            st.success(
                f"{len(numeric_df)} valid observations ready."
            )

            st.dataframe(
                numeric_df.head(20),
                use_container_width=True,
                hide_index=True,
            )

            st.caption(
                "All valid observations will be used for evaluation."
            )

            model_df = select_llm_observations(numeric_df)

            st.info(
                f"Qwen input: {len(model_df)} observations. "
                f"Evaluation input: {len(numeric_df)} observations."
            )

            with st.expander(
                "View the observations sent to Qwen"
            ):

                st.dataframe(
                    model_df,
                    use_container_width=True,
                    hide_index=True,
                )

            # ------------------------------------------------
            # DISCOVERY
            # ------------------------------------------------

            st.divider()

            st.subheader("3. Discover the Equation")

            if st.button(
                "🧪 Discover Equation with Fine-Tuned LLM",
                type="primary",
                use_container_width=True,
            ):

                observations = [
                    (float(row.x), float(row.y))
                    for row in model_df.itertuples(index=False)
                ]

                try:

                    with st.spinner(
                        "Qwen is generating a candidate equation..."
                    ):

                        start_time = time.time()

                        raw_equation = generate_equation(
                            observations,
                            max_tokens=80,
                        )

                        elapsed = time.time() - start_time

                    equation = clean_equation(raw_equation)

                    st.session_state.live_result = {
                        "equation": equation,
                        "observations": numeric_df.to_dict(
                            orient="records"
                        ),
                        "elapsed": elapsed,
                    }

                except Exception as error:

                    st.session_state.live_result = None

                    st.error(
                        f"Equation generation failed: {error}"
                    )

            # ------------------------------------------------
            # DISPLAY RESULTS
            # ------------------------------------------------

            if st.session_state.live_result is not None:

                result = st.session_state.live_result

                current_records = numeric_df.to_dict(
                    orient="records"
                )

                if current_records == result["observations"]:

                    st.divider()

                    st.subheader("4. Generated Equation")

                    st.code(
                        result["equation"],
                        language="python",
                    )

                    st.caption(
                        f"Generation time: "
                        f"{result['elapsed']:.2f} seconds"
                    )

                    try:

                        expression = parse_equation(
                            result["equation"]
                        )

                        st.success(
                            "Equation successfully interpreted."
                        )

                        st.latex(
                            "y = " + sp.latex(expression)
                        )

                        # ------------------------------------
                        # EVALUATE ALL OBSERVATIONS
                        # ------------------------------------

                        x_values = numeric_df[
                            "x"
                        ].to_numpy(dtype=float)

                        y_values = numeric_df[
                            "y"
                        ].to_numpy(dtype=float)

                        predictions = evaluate_equation(
                            expression,
                            x_values,
                        )

                        rmse, r2 = calculate_metrics(
                            y_values,
                            predictions,
                        )

                        # ------------------------------------
                        # METRICS
                        # ------------------------------------

                        st.subheader(
                            "5. Numerical Evaluation"
                        )

                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "RMSE",
                            f"{rmse:.6f}",
                        )

                        col2.metric(
                            "R²",
                            (
                                f"{r2:.6f}"
                                if np.isfinite(r2)
                                else "Undefined"
                            ),
                        )

                        col3.metric(
                            "Evaluated Observations",
                            len(x_values),
                        )

                        st.caption(
                            "Metrics are calculated on the supplied "
                            "dataset, not on an independent test set."
                        )

                        # ------------------------------------
                        # PREDICTION TABLE
                        # ------------------------------------

                        st.subheader(
                            "6. Observed vs Predicted"
                        )

                        evaluation_df = pd.DataFrame({
                            "x": x_values,
                            "Observed y": y_values,
                            "Predicted y": predictions,
                            "Absolute Error": np.abs(
                                y_values - predictions
                            ),
                        })

                        st.dataframe(
                            evaluation_df,
                            use_container_width=True,
                            hide_index=True,
                        )

                        csv_output = evaluation_df.to_csv(
                            index=False
                        ).encode("utf-8")

                        st.download_button(
                            "Download Evaluation Results",
                            data=csv_output,
                            file_name="equation_evaluation.csv",
                            mime="text/csv",
                        )

                        # ------------------------------------
                        # VISUALIZATION
                        # ------------------------------------

                        st.subheader("7. Visualization")

                        x_plot = np.linspace(
                            float(np.min(x_values)),
                            float(np.max(x_values)),
                            300,
                        )

                        curve_predictions = evaluate_equation(
                            expression,
                            x_plot,
                        )

                        fig, ax = plt.subplots(
                            figsize=(10, 5),
                            constrained_layout=True,
                        )

                        ax.scatter(
                            x_values,
                            y_values,
                            label="Observed Data",
                            s=25,
                            alpha=0.65,
                        )

                        ax.plot(
                            x_plot,
                            curve_predictions,
                            label="LLM-Generated Equation",
                            linewidth=2,
                        )

                        ax.set_xlabel("X")
                        ax.set_ylabel("Y")

                        ax.set_title(
                            "Observed Data vs Generated Equation"
                        )

                        ax.legend()
                        ax.grid(alpha=0.3)

                        st.pyplot(
                            fig,
                            use_container_width=True,
                        )

                        plt.close(fig)

                        # ------------------------------------
                        # INTERPRETATION
                        # ------------------------------------

                        st.subheader("8. Interpretation")

                        if rmse < 0.01:

                            st.success(
                                "The generated equation fits the "
                                "observations very closely."
                            )

                        elif rmse < 1:

                            st.info(
                                "The equation provides a relatively "
                                "close numerical fit."
                            )

                        else:

                            st.warning(
                                "The generated equation has a noticeable "
                                "prediction error."
                            )

                        st.warning(
                            "A low RMSE does not prove that the equation "
                            "is the unique underlying scientific law."
                        )

                    except Exception as error:

                        st.error(
                            f"Equation evaluation failed: {error}"
                        )

                else:

                    st.info(
                        "Your data changed. Click Discover Equation "
                        "again to generate a prediction for this dataset."
                    )

        except Exception as error:

            st.error(
                f"Data preparation failed: {error}"
            )


# ============================================================
# PAGE 6: SCIENTIFIC CONCLUSIONS
# ============================================================

elif page == "Scientific Conclusions":

    st.title("Scientific Conclusions")

    render_html(
        """
        <div class="app-subtitle">
            Summary of findings, limitations and future directions.
        </div>
        """
    )

    st.subheader("Main Findings")

    st.markdown(
        """
        **1. Original LLM performance**

        The original fine-tuned LLM produces parseable expressions,
        but its numerical predictions are significantly less accurate
        than PySR.

        **2. Coefficient Optimization**

        Numerical optimization improves the performance of several
        LLM-generated candidates.

        **3. Symbolic Regression**

        PySR achieves substantially lower test error than the original LLM.

        **4. Hybrid Approach**

        The improved hybrid achieves a modest reduction in mean test RMSE
        compared with PySR alone.
        """
    )

    st.divider()

    st.subheader("Limitations")

    st.markdown(
        """
        - The dataset is synthetically generated.
        - Only 18 unseen equations were evaluated.
        - Each equation has five held-out test observations.
        - Generalization to real scientific datasets is not established.
        - Numerical agreement does not prove a unique underlying law.
        - Live LLM predictions may be mathematically incorrect.
        """
    )

    st.warning(
        "These experiments demonstrate a research prototype, "
        "not a validated scientific discovery system."
    )

    st.subheader("Future Work")

    st.markdown(
        """
        - Increase dataset diversity and scale.
        - Evaluate on real scientific measurements.
        - Improve LLM candidate generation.
        - Investigate noise robustness.
        - Integrate live PySR and hybrid discovery.
        """
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "AI-Assisted Scientific Equation Discovery | "
    "Research Demonstrator | 2026–2027"
)
