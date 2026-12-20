"""ReqMind AI — Intelligent Software Requirements Analyzer.

Decision-support tool for requirements engineers and software architects.
This file holds the shell (style, sidebar, navigation); the views are in app/components.
"""

from pathlib import Path

import streamlit as st

from app.components import views
from app.components.evaluation_view import render_model_evaluation_tab
from reqmind.classification import DEFAULT_UNCERTAINTY_THRESHOLD
from reqmind.pipeline import ReqMindPipeline

APP_DIR = Path(__file__).parent

st.set_page_config(page_title="ReqMind AI — Requirements Analyzer", page_icon=":material/fact_check:", layout="wide")
st.html(APP_DIR / "components" / "style.css")


@st.cache_resource
def get_pipeline(classifier_name: str = "auto") -> ReqMindPipeline:
    return ReqMindPipeline(classifier_name=classifier_name)


st.session_state.setdefault("document", None)
st.session_state.setdefault("similarity_threshold", 0.60)
st.session_state.setdefault("uncertainty_threshold", DEFAULT_UNCERTAINTY_THRESHOLD)
st.session_state.setdefault("apply_guards", True)
# Streamlit drops the state of widgets that are not on the current view; re-assigning keeps it.
for key in ("scenario", "source_text", "eval_source", "eval_mode"):
    if key in st.session_state:
        st.session_state[key] = st.session_state[key]

ENGINES = {
    "auto": "Auto (best available)",
    "deberta_v3_small": "DeBERTa-v3-small",
    "tfidf_svm": "Calibrated SVM",
    "tfidf_logreg": "Logistic Regression",
    "embedding_logreg": "MiniLM + LogReg",
}

pages = {
    "input": st.Page(views.input_view, title="Ingestion & Input", icon=":material/input:", url_path="input", default=True),
    "table": st.Page(views.table_view, title="Requirements Table", icon=":material/table_rows:", url_path="table"),
    "ambiguity": st.Page(views.ambiguity_view, title="Ambiguity Review", icon=":material/ink_highlighter:", url_path="ambiguity"),
    "duplicates": st.Page(views.duplicates_view, title="Duplicate Comparison", icon=":material/compare_arrows:", url_path="duplicates"),
    "review": st.Page(views.review_view, title="Human Review", icon=":material/rate_review:", url_path="review"),
    "export": st.Page(views.export_view, title="Traceable Export", icon=":material/download:", url_path="export"),
    "benchmarks": st.Page(views.benchmarks_view, title="Benchmarks & Models", icon=":material/bar_chart:", url_path="benchmarks"),
    "evaluation": st.Page(render_model_evaluation_tab, title="Model Evaluation", icon=":material/science:", url_path="evaluation"),
}
st.session_state.pages = pages
st.logo(APP_DIR / "static" / "logo.svg", size="large", icon_image=APP_DIR / "static" / "mark.svg")
page = st.navigation(
    {
        "Analyze": [pages["input"], pages["table"]],
        "Review": [pages["ambiguity"], pages["duplicates"], pages["review"]],
        "Deliver": [pages["export"]],
        "Models": [pages["benchmarks"], pages["evaluation"]],
    },
    expanded=True,
)

# Streamlit has no Python call to change the theme, so the button picks it in Streamlit's own menu.
# Streamlit remembers the choice per URL; it is copied to every view so that a reload keeps it.
SWITCH_THEME = """<script>{
const menu = document.querySelector('[data-testid="stMainMenuButton"]');
menu.click();
setTimeout(() => {
  document.querySelector('[data-testid="stMainMenuItem-theme-THEME"]').click();
  if (document.querySelector('[data-testid="stMainMenuPopover"]')) menu.click();
  for (const path of PATHS) localStorage.setItem(`stActiveTheme-/${path}-v2`, '"THEME"');
}, 150);
}</script>"""

with st.sidebar:
    if st.button("Light / dark mode", icon=":material/contrast:", key="switch_theme", width="stretch"):
        theme = "Light" if st.context.theme.type == "dark" else "Dark"
        paths = str([p.url_path for p in pages.values()])
        st.html(SWITCH_THEME.replace("THEME", theme).replace("PATHS", paths), unsafe_allow_javascript=True)
    with st.expander("Analysis settings", icon=":material/tune:"):
        engine = st.selectbox(
            "Classification Engine", list(ENGINES), format_func=ENGINES.get, help="Model used to separate FR from NFR."
        )
        st.session_state.similarity_threshold = st.slider(
            "Duplicate Similarity", 0.40, 0.95, st.session_state.similarity_threshold, 0.05,
            help="Minimum cosine similarity for a pair to be proposed as a duplicate.",
        )
        st.session_state.uncertainty_threshold = st.slider(
            "Uncertainty Threshold", 0.50, 0.90, st.session_state.uncertainty_threshold, 0.05,
            help="Predictions scored below this value are flagged for manual verification.",
        )
        st.session_state.apply_guards = st.toggle(
            "Linguistic Guards", st.session_state.apply_guards,
            help="Keeps opposite obligations (shall / shall not) and conflicting values from being proposed as duplicates.",
        )
    st.session_state.pipeline = get_pipeline(engine)
    with st.expander("Provenance & Auditing", icon=":material/history:"):
        st.markdown(
            f"**Pipeline**  \n`v{st.session_state.pipeline.pipeline_version}`\n\n"
            f"**Classifier**  \n`{getattr(st.session_state.pipeline.classifier, 'model_version', 'unknown')}`\n\n"
            "**Tracking**  \nSQLite (`mlflow.db`)\n\n"
            "Scores are raw model margins, not guaranteed probabilities. Nothing is merged or deleted automatically."
        )

page.run()
