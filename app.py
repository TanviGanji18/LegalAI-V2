
import sys
import json
import html
from textwrap import dedent
from pathlib import Path
from datetime import datetime
from time import perf_counter

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from streamlit_option_menu import option_menu


# ==========================================
# APPLICATION CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="LegalAI | Intelligence Suite",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))

from inference import LegalAIClassifier, MAX_TEXT_LENGTH

GOLD = "#D4AF77"
IVORY = "#F4F1EA"
MUTED = "#94A3B8"
SURFACE = "#111827"

REPORT_DIR = (
    BASE_DIR / "outputs" / "v2" / "final_evaluation"
)

CSS_PATH = BASE_DIR / "assets" / "style.css"

if CSS_PATH.exists():
    st.html(
        "<style>"
        + CSS_PATH.read_text(encoding="utf-8")
        + "</style>"
    )
else:
    st.error(f"CSS file not found: {CSS_PATH}")

def render_html(content, unsafe_allow_html=True):
    st.html(dedent(content).strip())


# ==========================================
# LOAD MODEL AND REPORTS
# ==========================================

@st.cache_resource
def load_model():
    return LegalAIClassifier()


@st.cache_data
def load_reports():

    reports = {}

    for filename in [
        "final_metrics.json",
        "classification_report.json"
    ]:

        path = REPORT_DIR / filename

        if path.exists():
            reports[filename] = json.loads(
                path.read_text(encoding="utf-8")
            )

    return reports


try:
    model = load_model()
    metadata = model.get_model_info()
    metrics = metadata["test_metrics"]
    reports = load_reports()

except Exception as error:
    st.error(f"Unable to load LegalAI: {error}")
    st.stop()


# ==========================================
# SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

if "legal_text" not in st.session_state:
    st.session_state.legal_text = ""

if "latest_result" not in st.session_state:
    st.session_state.latest_result = None


# ==========================================
# SAMPLE PASSAGES
# ==========================================

SAMPLES = {
    "Following a precedent": (
        "The court followed the principles established "
        "in the previous judgment and applied them to "
        "the circumstances of the present case."
    ),

    "Distinguishing a judgment": (
        "The earlier decision was distinguished on "
        "the basis that the material facts and legal "
        "circumstances were substantially different."
    ),

    "Considering an earlier decision": (
        "The previous judgment was considered by "
        "the court while examining the relevant "
        "statutory provisions and legal arguments."
    ),

    "Affirming a decision": (
        "The appellate court affirmed the decision "
        "of the lower court after examining the "
        "grounds raised by the parties."
    )
}


LABEL_DESCRIPTIONS = {
    "affirmed": "An earlier decision is upheld.",
    "applied": "An earlier legal principle is applied.",
    "approved": "An earlier decision or reasoning is endorsed.",
    "cited": "An earlier authority is cited.",
    "considered": "An earlier decision is examined.",
    "discussed": "An earlier authority is discussed.",
    "distinguished": "An earlier case is differentiated.",
    "followed": "An earlier precedent is followed.",
    "referred to": "An earlier authority is referenced.",
    "related": "A relationship to another authority is identified."
}


# ==========================================
# UI COMPONENTS
# ==========================================

def section(eyebrow, title, description=""):

    render_html(
        f"""
        <div class="section-heading">
            <div class="eyebrow">{eyebrow}</div>
            <div class="section-title">{title}</div>
            <div class="section-description">
                {description}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def metric_card(icon, label, value, detail=""):

    render_html(
        f"""
        <div class="metric-card">
            <div class="metric-icon">{icon}</div>
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-detail">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def feature_card(icon, title, description):

    render_html(
        f"""
        <div class="feature-card">
            <div class="feature-icon">{icon}</div>
            <div class="feature-title">{title}</div>
            <div class="feature-description">
                {description}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def notice(message):

    render_html(
        f'<div class="notice">{html.escape(message)}</div>',
        unsafe_allow_html=True
    )


def style_chart(fig, height=360):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Arial",
            color=MUTED,
            size=12
        ),
        height=height,
        margin=dict(l=20, r=20, t=35, b=20),
        hoverlabel=dict(
            bgcolor="#1A2333",
            font_color=IVORY
        ),
        legend=dict(
            orientation="h",
            y=1.12
        )
    )

    fig.update_xaxes(
        gridcolor="rgba(148,163,184,0.09)"
    )

    fig.update_yaxes(
        gridcolor="rgba(148,163,184,0.09)"
    )

    return fig


def footer():

    render_html(
        """
        <div class="custom-footer">
            LEGALAI &nbsp;·&nbsp; VERSION 2.0.0
            &nbsp;·&nbsp; EXPERIMENTAL RESEARCH PLATFORM
            <br><br>
            Designed for exploration. Built for transparency.
        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    render_html(
        """
        <div class="brand">
            <div class="brand-icon">⚖</div>
            <div class="brand-name">LegalAI</div>
            <div class="brand-tagline">
                INTELLIGENCE SUITE
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    selected = option_menu(
        menu_title="WORKSPACE",
        options=[
            "Overview",
            "Document Analysis",
            "Analysis History",
            "Analytics",
            "Model Information",
            "User Guide"
        ],
        icons=[
            "grid-1x2",
            "file-earmark-text",
            "clock-history",
            "bar-chart-line",
            "cpu",
            "book"
        ],
        menu_icon="layers",
        default_index=0,
        styles={
            "container": {
                "padding": "5px",
                "background-color": "transparent"
            },
            "icon": {
                "color": GOLD,
                "font-size": "16px"
            },
            "nav-link": {
                "font-size": "13px",
                "text-align": "left",
                "margin": "6px 0",
                "padding": "13px 12px",
                "border-radius": "9px",
                "--hover-color": "#1C2533"
            },
            "nav-link-selected": {
                "background-color": "#29271F",
                "color": GOLD,
                "font-weight": "600",
                "border": "1px solid #D4AF7740"
            },
            "menu-title": {
                "font-size": "11px",
                "color": MUTED,
                "letter-spacing": "2px"
            }
        }
    )

    st.divider()

    render_html(
        """
        <div class="sidebar-status">
            <span class="status-dot">●</span>
            Local engine loaded
            <br>
            Model version: 2.0.0
            <br>
            Architecture: Linear SVM
            <br>
            Runtime: Local CPU
        </div>
        """,
        unsafe_allow_html=True
    )

    st.caption(
        "Experimental software. Human review required."
    )


# ==========================================
# PAGE 1: OVERVIEW
# ==========================================

if selected == "Overview":

    render_html(
        """
        <div class="hero">
            <div class="eyebrow">
                Legal Research & Machine Intelligence
            </div>

            <div class="hero-title">
                Intelligence<br>
                <span class="gold-text">
                    beyond the text.
                </span>
            </div>

            <div class="hero-description">
                A refined workspace for exploring legal
                citation relationships through machine
                learning, structured document analysis
                and transparent model insights.
            </div>

            <span class="hero-tag">Local Inference</span>
            <span class="hero-tag">10 Relationships</span>
            <span class="hero-tag">Agent Compatible</span>
            <span class="hero-tag">Version 2.0</span>
        </div>
        """,
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "◎",
            "Test Accuracy",
            f"{metrics['accuracy']:.2%}",
            "Held-out evaluation"
        )

    with c2:
        metric_card(
            "◈",
            "Citation Categories",
            len(metadata["classes"]),
            "Supported relationships"
        )

    with c3:
        metric_card(
            "↗",
            "Macro F1",
            f"{metrics['macro_f1']:.4f}",
            "Class-balanced evaluation"
        )

    with c4:
        metric_card(
            "▣",
            "Model Footprint",
            "4.59 MB",
            "Lightweight inference artifacts"
        )

    section(
        "Capabilities",
        "A complete research workspace",
        "Explore the core capabilities of LegalAI."
    )

    a, b, c = st.columns(3)

    with a:
        feature_card(
            "▤",
            "Document Intelligence",
            "Analyze English legal passages and explore "
            "ranked citation relationship predictions."
        )

    with b:
        feature_card(
            "◉",
            "Transparent Analytics",
            "Inspect evaluation metrics, class-wise "
            "performance and model limitations."
        )

    with c:
        feature_card(
            "⌘",
            "Agent Integration",
            "Execute structured JSON predictions through "
            "a lightweight command-line interface."
        )

    section(
        "Model Architecture",
        "From text to structured insights"
    )

    architecture = [
        ("01", "Legal Text", "Document input"),
        ("02", "TF-IDF", "50,000 features"),
        ("03", "Linear SVM", "Classification"),
        ("04", "JSON Output", "Ranked relationships")
    ]

    columns = st.columns(4)

    for column, item in zip(columns, architecture):

        with column:
            feature_card(
                item[0],
                item[1],
                item[2]
            )

    notice(
        "LegalAI is an experimental research tool. "
        "It does not establish legal facts, predict "
        "court verdicts or provide legal advice."
    )


# ==========================================
# PAGE 2: DOCUMENT ANALYSIS
# ==========================================

elif selected == "Document Analysis":

    section(
        "Intelligence Workspace",
        "Document Analysis",
        "Explore citation relationships in English legal text."
    )

    left, right = st.columns([1.65, 1])

    with left:

        st.subheader("Document Input")

        method = st.radio(
            "Input method",
            ["Write or paste", "Upload document"],
            horizontal=True
        )

        text = ""

        if method == "Write or paste":

            sample = st.selectbox(
                "Explore a sample passage",
                ["Select a sample"] + list(SAMPLES)
            )

            if st.button("Load sample passage"):

                if sample in SAMPLES:
                    st.session_state.legal_text = SAMPLES[sample]

            text = st.text_area(
                "Legal passage",
                key="legal_text",
                height=320,
                max_chars=MAX_TEXT_LENGTH,
                placeholder=(
                    "Enter or paste an English legal "
                    "citation passage here..."
                )
            )

        else:

            uploaded = st.file_uploader(
                "Upload a UTF-8 text document",
                type=["txt"]
            )

            if uploaded is not None:

                if uploaded.size > MAX_TEXT_LENGTH * 4:
                    st.error("Document is too large.")

                else:

                    try:
                        text = uploaded.getvalue().decode("utf-8")

                        if len(text) > MAX_TEXT_LENGTH:
                            st.error("Text exceeds maximum length.")
                            text = ""

                        else:
                            st.text_area(
                                "Document preview",
                                text[:3000],
                                height=250,
                                disabled=True
                            )

                    except UnicodeDecodeError:
                        st.error("Please upload a UTF-8 text file.")

        c1, c2 = st.columns(2)

        c1.caption(f"Words: {len(text.split()):,}")
        c2.caption(f"Characters: {len(text):,}")

        top_k = st.slider(
            "Candidate relationships",
            min_value=1,
            max_value=10,
            value=3
        )

        analyze = st.button(
            "✦ Analyze Document",
            type="primary",
            use_container_width=True
        )

    with right:

        feature_card(
            "⚖",
            "Citation Intelligence",
            "The model explores relationships between "
            "legal passages and earlier authorities."
        )

        feature_card(
            "◈",
            "Transparent Predictions",
            "View ranked candidate labels and "
            "uncalibrated SVM decision scores."
        )

        notice(
            "Predictions are experimental and may "
            "be incorrect. Always verify the original "
            "legal source independently."
        )

    if analyze:

        st.session_state.latest_result = None

        try:

            with st.spinner("Analyzing legal document..."):

                start = perf_counter()

                result = model.predict(
                    text,
                    top_k=top_k
                )

                elapsed = round(
                    (perf_counter() - start) * 1000,
                    2
                )

            st.session_state.latest_result = {
                "result": result,
                "elapsed_ms": elapsed
            }

            if result["status"] == "success":

                st.session_state.history.insert(
                    0,
                    {
                        "timestamp": datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                        "label": result["predicted_label"],
                        "words": result["input_word_count"],
                        "decision_margin": result["decision_margin"],
                        "runtime_ms": elapsed
                    }
                )

        except (ValueError, TypeError) as error:
            st.error(str(error))

    saved = st.session_state.latest_result

    if saved is not None:

        result = saved["result"]

        if result["status"] != "success":

            st.warning(result["message"])

        else:

            section(
                "Analysis Output",
                "Relationship Insights"
            )

            label = result["predicted_label"]

            render_html(
                f"""
                <div class="result-card">
                    <div class="result-label">
                        Predicted Citation Relationship
                    </div>
                    <div class="result-value">
                        {html.escape(label.title())}
                    </div>
                    <div class="result-caption">
                        {html.escape(LABEL_DESCRIPTIONS.get(label, ""))}
                        · Human verification required
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            m1, m2, m3 = st.columns(3)

            with m1:
                metric_card(
                    "◎",
                    "Decision Margin",
                    f"{result['decision_margin']:.4f}",
                    "Not a probability"
                )

            with m2:
                metric_card(
                    "↗",
                    "Processing Time",
                    f"{saved['elapsed_ms']:.1f} ms",
                    "Measured for this request"
                )

            with m3:
                metric_card(
                    "▤",
                    "Words Analyzed",
                    result["input_word_count"],
                    "Input document"
                )

            candidates = pd.DataFrame(
                result["top_predictions"]
            )

            st.subheader("Ranked Candidate Relationships")

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=candidates["decision_score"],
                    y=candidates["label"].str.title(),
                    mode="markers",
                    marker=dict(
                        color=GOLD,
                        size=15,
                        line=dict(
                            color=IVORY,
                            width=1
                        )
                    ),
                    hovertemplate=(
                        "%{y}<br>Score: %{x:.6f}"
                        "<extra></extra>"
                    )
                )
            )

            fig.update_yaxes(
                autorange="reversed"
            )

            fig.update_xaxes(
                title="Uncalibrated decision score"
            )

            st.plotly_chart(
                style_chart(fig, 320),
                use_container_width=True
            )

            st.dataframe(
                candidates,
                hide_index=True,
                use_container_width=True
            )

            notice(
                "Decision scores can be negative. They "
                "are ranking scores, not confidence "
                "percentages or probabilities."
            )

            st.download_button(
                "Download Analysis Report · JSON",
                data=json.dumps(result, indent=2),
                file_name="legalai_analysis.json",
                mime="application/json",
                use_container_width=True
            )


# ==========================================
# PAGE 3: ANALYSIS HISTORY
# ==========================================

elif selected == "Analysis History":

    section(
        "Research Activity",
        "Analysis History",
        "Review and export predictions from this session."
    )

    history = pd.DataFrame(
        st.session_state.history
    )

    if history.empty:

        feature_card(
            "◷",
            "Your workspace is ready",
            "Completed analyses will appear here. "
            "Visit Document Analysis to get started."
        )

    else:

        c1, c2, c3 = st.columns(3)

        with c1:
            metric_card(
                "▤",
                "Total Analyses",
                len(history),
                "Current session"
            )

        with c2:
            metric_card(
                "◈",
                "Words Processed",
                f"{history['words'].sum():,}",
                "Across all analyses"
            )

        with c3:
            metric_card(
                "↗",
                "Average Runtime",
                f"{history['runtime_ms'].mean():.1f} ms",
                "Local inference"
            )

        section(
            "Activity Log",
            "Recent Analyses"
        )

        filter_label = st.selectbox(
            "Filter by relationship",
            ["All"] + sorted(history["label"].unique())
        )

        filtered = history.copy()

        if filter_label != "All":

            filtered = filtered[
                filtered["label"] == filter_label
            ]

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        a, b = st.columns(2)

        with a:

            st.download_button(
                "Export History · CSV",
                filtered.to_csv(index=False),
                file_name="legalai_history.csv",
                mime="text/csv",
                use_container_width=True
            )

        with b:

            if st.button(
                "Clear Session History",
                use_container_width=True
            ):
                st.session_state.history = []
                st.rerun()

        notice(
            "History is stored in the current Streamlit "
            "session only. Original document text is "
            "not included in the history records."
        )


# ==========================================
# PAGE 4: ANALYTICS
# ==========================================

elif selected == "Analytics":

    section(
        "Performance Intelligence",
        "Model Analytics",
        "Explore the measured performance of LegalAI V2."
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "◎",
            "Accuracy",
            f"{metrics['accuracy']:.2%}"
        )

    with c2:
        metric_card(
            "◈",
            "Balanced Accuracy",
            f"{metrics['balanced_accuracy']:.2%}"
        )

    with c3:
        metric_card(
            "↗",
            "Macro F1",
            f"{metrics['macro_f1']:.4f}"
        )

    with c4:
        metric_card(
            "▣",
            "Weighted F1",
            f"{metrics['weighted_f1']:.4f}"
        )

    section(
        "Evaluation",
        "Test Performance Breakdown"
    )

    left, right = st.columns(2)

    with left:

        correct = round(
            metrics["accuracy"] * metrics["samples"]
        )

        incorrect = metrics["samples"] - correct

        fig = go.Figure(
            go.Pie(
                labels=["Correct", "Incorrect"],
                values=[correct, incorrect],
                hole=0.76,
                marker=dict(
                    colors=[GOLD, "#344155"],
                    line=dict(width=0)
                ),
                textinfo="percent"
            )
        )

        fig.add_annotation(
            text=(
                f"<b>{metrics['samples']:,}</b>"
                "<br>Test records"
            ),
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(
                size=20,
                color=IVORY
            )
        )

        st.plotly_chart(
            style_chart(fig, 340),
            use_container_width=True
        )

    with right:

        final_report = reports.get(
            "final_metrics.json", {}
        )

        baseline = final_report.get(
            "majority_baseline", {}
        )

        if baseline:

            comparison = pd.DataFrame({
                "Model": [
                    "Majority baseline",
                    "Optimized SVM"
                ],
                "Accuracy": [
                    baseline["accuracy"],
                    metrics["accuracy"]
                ]
            })

            fig = px.bar(
                comparison,
                x="Model",
                y="Accuracy",
                color="Model",
                color_discrete_sequence=[
                    "#536178", GOLD
                ],
                text_auto=".1%"
            )

            fig.update_yaxes(
                range=[0, 1],
                tickformat=".0%"
            )

            fig.update_layout(showlegend=False)

            st.plotly_chart(
                style_chart(fig, 340),
                use_container_width=True
            )

        else:
            st.info("Baseline report unavailable.")

    classification = reports.get(
        "classification_report.json", {}
    )

    if classification:

        section(
            "Category Intelligence",
            "Class-wise Performance"
        )

        rows = []

        for label in metadata["classes"]:

            values = classification.get(label)

            if values:

                rows.append({
                    "Relationship": label.title(),
                    "Precision": values["precision"],
                    "Recall": values["recall"],
                    "F1 Score": values["f1-score"],
                    "Support": int(values["support"])
                })

        class_df = pd.DataFrame(rows)

        if not class_df.empty:

            chart_metric = st.selectbox(
                "Performance metric",
                ["F1 Score", "Precision", "Recall"]
            )

            sorted_df = class_df.sort_values(
                chart_metric
            )

            fig = px.bar(
                sorted_df,
                x=chart_metric,
                y="Relationship",
                orientation="h",
                text_auto=".2f",
                color=chart_metric,
                color_continuous_scale=[
                    "#364152",
                    "#B89255",
                    "#F1D9AD"
                ]
            )

            fig.update_layout(
                coloraxis_showscale=False
            )

            fig.update_xaxes(range=[0, 1])

            st.plotly_chart(
                style_chart(fig, 480),
                use_container_width=True
            )

            st.dataframe(
                class_df,
                use_container_width=True,
                hide_index=True
            )

    section(
        "Development Benchmark",
        "Model Comparison"
    )

    comparison = pd.DataFrame({
        "Model": [
            "Dummy Classifier",
            "LSTM",
            "BiLSTM",
            "Logistic Regression",
            "Linear SVM",
            "Optimized SVM"
        ],
        "Macro F1": [
            0.0614,
            0.1554,
            0.2296,
            0.3510,
            0.3912,
            0.4075
        ]
    })

    fig = px.bar(
        comparison,
        x="Macro F1",
        y="Model",
        orientation="h",
        text_auto=".4f",
        color="Macro F1",
        color_continuous_scale=[
            "#364152",
            "#B89255",
            "#F1D9AD"
        ]
    )

    fig.update_layout(
        coloraxis_showscale=False
    )

    fig.update_xaxes(range=[0, 1])

    st.plotly_chart(
        style_chart(fig, 370),
        use_container_width=True
    )

    st.caption(
        "Model comparison uses validation results, "
        "not the final held-out test results."
    )

    notice(
        "Overall performance remains limited. "
        "Class imbalance, ambiguous labels and "
        "potential case-level leakage must be "
        "considered when interpreting these metrics."
    )


# ==========================================
# PAGE 5: MODEL INFORMATION
# ==========================================

elif selected == "Model Information":

    section(
        "Technical Intelligence",
        "Inside LegalAI",
        "Architecture, training methodology and transparency."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card(
            "◈",
            "Vocabulary",
            f"{metadata['feature_count']:,}",
            "TF-IDF features"
        )

    with c2:
        metric_card(
            "▣",
            "Training Records",
            "11,834",
            "Cleaned training split"
        )

    with c3:
        metric_card(
            "◎",
            "Experiments",
            "60",
            "Full SVM optimization"
        )

    section(
        "Architecture",
        "The inference pipeline"
    )

    for icon, title, description in [
        (
            "01",
            "Text Processing",
            "English text is tokenized into word "
            "unigrams and bigrams."
        ),
        (
            "02",
            "TF-IDF Transformation",
            "The document is represented using the "
            "frozen 50,000-feature vocabulary."
        ),
        (
            "03",
            "Linear SVM Classification",
            "The trained model calculates a decision "
            "score for each of the ten categories."
        ),
        (
            "04",
            "Structured Output",
            "Candidate labels are ranked and returned "
            "with scores and a human-review requirement."
        )
    ]:
        feature_card(icon, title, description)

    section(
        "Data Foundation",
        "Dataset Distribution"
    )

    split_df = pd.DataFrame({
        "Split": [
            "Training",
            "Validation",
            "Test"
        ],
        "Records": [
            11834,
            2536,
            2536
        ]
    })

    fig = px.pie(
        split_df,
        names="Split",
        values="Records",
        hole=0.65,
        color_discrete_sequence=[
            GOLD,
            "#526580",
            "#293548"
        ]
    )

    st.plotly_chart(
        style_chart(fig, 340),
        use_container_width=True
    )

    render_html(
        "**Dataset:** "
        "[Legal Text Classification Dataset]"
        "(https://www.kaggle.com/datasets/"
        "amohankumar/legal-text-classification-dataset)"
    )

    st.caption(
        "Listed license: Apache 2.0. Underlying "
        "commercial distribution rights require verification."
    )

    section(
        "Responsible AI",
        "Known Limitations"
    )

    for limitation in metadata["limitations"]:
        notice(limitation)

    with st.expander("Complete Model Metadata"):
        st.json(metadata)

    st.download_button(
        "Download Model Metadata",
        json.dumps(metadata, indent=2),
        file_name="legalai_metadata.json",
        mime="application/json"
    )


# ==========================================
# PAGE 6: USER GUIDE
# ==========================================

elif selected == "User Guide":

    section(
        "Knowledge Center",
        "Getting Started",
        "Everything you need to explore LegalAI."
    )

    steps = [
        (
            "01",
            "Open Document Analysis",
            "Select Document Analysis from the "
            "workspace navigation."
        ),
        (
            "02",
            "Provide Legal Text",
            "Paste an English legal passage, upload "
            "a UTF-8 text file or load a sample."
        ),
        (
            "03",
            "Analyze",
            "Choose the number of candidate labels "
            "and select Analyze Document."
        ),
        (
            "04",
            "Review and Export",
            "Inspect the predicted relationship, "
            "alternative labels and decision scores. "
            "Verify the result independently."
        )
    ]

    for icon, title, description in steps:
        feature_card(icon, title, description)

    section(
        "Reference",
        "Supported Relationships"
    )

    for label, description in LABEL_DESCRIPTIONS.items():

        with st.expander(label.title()):
            st.write(description)

    section(
        "Developer Access",
        "AI Agent Integration"
    )

    st.write(
        "LegalAI also provides a command-line interface "
        "for programmatic inference."
    )

    st.code(
        'python src/agent.py --text "Legal passage"',
        language="bash"
    )

    st.code(
        "python src/agent.py --file document.txt",
        language="bash"
    )

    st.code(
        "python src/agent.py --stdin --top-k 5",
        language="bash"
    )

    st.code(
        "python src/agent.py --info",
        language="bash"
    )

    section(
        "Support",
        "Frequently Asked Questions"
    )

    questions = {
        "Does LegalAI require an API key?":
            "No. The classification engine runs locally.",

        "Does it predict court verdicts?":
            "No. It predicts experimental citation relationships.",

        "Are decision scores confidence percentages?":
            "No. They are uncalibrated SVM decision scores.",

        "Can I upload PDF files?":
            "Currently, only UTF-8 text files are supported.",

        "Is the analysis history permanent?":
            "No. History is maintained only in the current session.",

        "Can I rely on the prediction for legal decisions?":
            "No. Independent human verification is required."
    }

    for question, answer in questions.items():

        with st.expander(question):
            st.write(answer)


footer()
