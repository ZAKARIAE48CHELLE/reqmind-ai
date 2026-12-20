"""The analysis, review and reporting views of the ReqMind AI interface."""

from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from app.components.ui import (
    confidence,
    diff_pair,
    highlight_spans,
    label_pill,
    pill,
    req_head,
    status_pill,
)
from reqmind.classification import is_prediction_uncertain
from reqmind.export import (
    export_duplicate_pairs_to_csv,
    export_summary_markdown,
    export_to_csv,
    export_to_json,
    export_to_pdf,
)
from reqmind.review import (
    dismiss_ambiguity_span,
    get_review_metrics,
    review_duplicate_pair,
    unique_duplicate_pairs,
    update_requirement_review,
)
from reqmind.schemas import DocumentRecord, RequirementLabel, RequirementRecord, ReviewStatus

DEMO_SCENARIOS = {
    "Scenario 1: Core Benchmark (5 requirements — Negation, Ambiguity, Duplicate)": (
        "1. The system shall authenticate registered users using username and password.\n"
        "2. The system shall not store unencrypted customer passwords in the database.\n"
        "3. The application must be fast, highly available, and provide a user-friendly interface during peak hours.\n"
        "4. The system shall authenticate users using username and password upon login.\n"
        "5. The system shall allow users to reset their forgotten passwords via a verified email link."
    ),
    "Scenario 2: E-Commerce & Payment Gateway (8 requirements)": (
        "1. The checkout system shall accept credit card, PayPal, and Apple Pay payments.\n"
        "2. Payment transactions must be processed quickly and securely in a timely manner.\n"
        "3. The platform shall process all card payments within 2.5s under normal load.\n"
        "4. The system must not process unauthorized transactions without two-factor authentication.\n"
        "5. The application shall allow customers to complete purchases using credit cards or PayPal.\n"
        "6. System uptime shall be maintained at 99.9% availability throughout the fiscal year.\n"
        "7. The admin portal should be intuitive and require minimal user training.\n"
        "8. All sensitive customer records must be encrypted using AES-256 at rest."
    ),
    "Scenario 3: Healthcare Telemetry & Patient Monitoring (7 requirements)": (
        "1. The telemetry module shall collect patient heart rate and oxygen saturation every 500ms.\n"
        "2. The system shall transmit emergency telemetry alerts to the nurse station immediately.\n"
        "3. Telemetry alerts must be delivered within 500ms when vital signs exceed threshold values.\n"
        "4. The bedside terminal should be very easy to use for all attending healthcare staff.\n"
        "5. The platform shall retain telemetry records for 30 days before archiving.\n"
        "6. The platform shall retain telemetry records for 24 hours before archiving.\n"
        "7. The system shall not expose protected health information (PHI) over unencrypted connections."
    ),
    "Scenario 4: Usability & Functional Evaluation (Accessibility & Roles Contrast)": (
        "The user interface shall support screen readers.\n"
        "The interface shall remain responsive on mobile screens.\n"
        "Administrators shall be able to assign roles to employees.\n"
        "Users shall be able to upload PDF documents."
    ),
}

HERO = """
<div class="rq rq-hero">
  <div>
    <h1>Find the weak requirements before they are built</h1>
    <p>ReqMind AI separates functional from non-functional requirements, marks wording nobody can test
    and pairs the ones that say the same thing. You keep the final decision.</p>
  </div>
  <div class="rq-sheet">
    <div><span class="rq-id">REQ-01</span><p>Users shall be able to upload PDF documents.</p><span class="rq-pill fr">FR</span></div>
    <div><span class="rq-id">REQ-02</span><p>The portal should be <mark>intuitive</mark> and <mark>easy to use</mark>.</p><span class="rq-pill nfr">NFR</span></div>
    <div><span class="rq-id">REQ-03</span><p>All customer records must be encrypted at rest.</p><span class="rq-pill nfr">NFR</span></div>
  </div>
</div>
"""


EMPTY = """
<div class="rq rq-empty">
  <div class="rq-ghost" aria-hidden="true">
    <div><i style="width:62%"></i><b class="fr"></b></div>
    <div><i style="width:24%"></i><i class="warn" style="width:15%"></i><i style="width:30%"></i><b class="nfr"></b></div>
    <div><i style="width:48%"></i><b class="fr"></b></div>
    <div><i style="width:35%"></i><i class="warn" style="width:11%"></i><b class="nfr"></b></div>
  </div>
  <h2>No document analyzed yet</h2>
  <p>EMPTY_TEXT</p>
</div>
"""


def header(title: str, text: str) -> None:
    st.title(title, anchor=False)
    st.caption(text)


def current_document(empty_text: str) -> Optional[DocumentRecord]:
    """Return the analyzed document, or show how to get one."""
    doc = st.session_state.document
    if doc and doc.requirements:
        return doc
    with st.container(border=True, key="card_empty", horizontal_alignment="center"):
        st.html(EMPTY.replace("EMPTY_TEXT", empty_text))
        if st.button("Load a specification", icon=":material/upload_file:", type="primary", key="load_spec"):
            st.switch_page(st.session_state.pages["input"])
    return None


def is_uncertain(req: RequirementRecord) -> bool:
    return is_prediction_uncertain(req.model_score, st.session_state.uncertainty_threshold)


# -----------------------------------------------------------------------------
# 1. Ingestion & Input
# -----------------------------------------------------------------------------
def load_scenario() -> None:
    st.session_state.source_text = DEMO_SCENARIOS[st.session_state.scenario]
    st.session_state.source_name = f"{st.session_state.scenario[:20].strip()}.txt"


def load_upload() -> None:
    uploaded = st.session_state.upload
    if uploaded is None:
        load_scenario()
        return
    try:
        st.session_state.source_text = uploaded.getvalue().decode("utf-8")
        st.session_state.source_name = uploaded.name
    except UnicodeDecodeError as exc:
        st.session_state.upload_error = f"Error reading uploaded file: {exc}"


def run_analysis(text: str) -> None:
    with st.spinner("Segmenting, classifying, detecting ambiguities and duplicates..."):
        try:
            doc = st.session_state.pipeline.process_text(
                text=text,
                filename=st.session_state.source_name,
                similarity_threshold=st.session_state.similarity_threshold,
                use_guards=st.session_state.apply_guards,
                uncertainty_threshold=st.session_state.uncertainty_threshold,
            )
        except Exception as exc:
            st.error(f"Analysis failed: {exc}", title="Pipeline Error")
            return
    st.session_state.document = doc
    st.session_state.pop("selected", None)
    st.success(
        f"Segmented {len(doc.requirements)} requirements from document `{doc.document_id}`.", title="Analysis Complete"
    )
    st.page_link(st.session_state.pages["table"], label="Open the Requirements Table", icon=":material/arrow_forward:")


def input_view() -> None:
    st.html(HERO)
    if "source_text" not in st.session_state:
        st.session_state.scenario = next(iter(DEMO_SCENARIOS))
        load_scenario()

    col_text, col_source = st.columns([5, 3], gap="large")
    with col_source:
        st.markdown("#### Source")
        st.selectbox("Load Sample Benchmark Scenario", list(DEMO_SCENARIOS), key="scenario", on_change=load_scenario)
        st.file_uploader(
            "Or upload .txt / .md specification file",
            type=["txt", "md"],
            key="upload",
            on_change=load_upload,
            help="Upload raw UTF-8 requirements specification file.",
        )
        if error := st.session_state.pop("upload_error", None):
            st.error(error)
        st.caption(
            "One requirement per line. Numbering such as `1.` or `[REQ-01]` is removed; "
            "values, units and negations are kept."
        )
    with col_text:
        st.markdown("#### Requirements Specification")
        text = st.text_area(
            "Requirements Specification (English text)", key="source_text", height=250, label_visibility="collapsed"
        )
        if st.button("Analyze Requirements", icon=":material/play_arrow:", type="primary"):
            if text.strip():
                run_analysis(text)
            else:
                st.warning("Please provide valid requirements text before running analysis.")


# -----------------------------------------------------------------------------
# 2. Requirements Table
# -----------------------------------------------------------------------------
def overview_html(reqs: list[RequirementRecord]) -> str:
    labels = [r.reviewer_label or r.predicted_label for r in reqs]
    fr, nfr = labels.count(RequirementLabel.FR), labels.count(RequirementLabel.NFR)
    tiles = [
        (sum(map(is_uncertain, reqs)), "Uncertain"),
        (sum(bool(r.ambiguities) for r in reqs), "Ambiguous"),
        (sum(bool(r.duplicate_candidates) for r in reqs), "With duplicates"),
    ]
    return (
        f'<div class="rq rq-over"><div><b>{len(reqs)}</b><span class="l">Requirements</span>'
        f'<div class="rq-split"><i class="fr" style="flex:{fr}"></i><i class="nfr" style="flex:{nfr}"></i></div>'
        f'<div class="rq-key"><span><strong>{fr}</strong> functional (FR)</span>'
        f"<span><strong>{nfr}</strong> non-functional (NFR)</span></div></div>"
        + "".join(f'<div><b>{count}</b><span class="l">{name}</span></div>' for count, name in tiles)
        + "</div>"
    )


def spec_row(req: RequirementRecord) -> str:
    uncertain = is_uncertain(req)
    notes = [pill("Uncertain, check the type", "warn")] if uncertain else []
    notes += [pill(f"Similar to {c.candidate_id}") for c in req.duplicate_candidates]
    return (
        f'<div class="rq-row"><span class="rq-id">{req.requirement_id}</span>'
        f'<div><p>{highlight_spans(req.raw_text, req.ambiguities)}</p><div class="rq-notes">{"".join(notes)}</div></div>'
        f"<span>{label_pill(req.reviewer_label or req.predicted_label)}</span>"
        f"{confidence(req.model_score, uncertain)}<span>{status_pill(req.review_status)}</span></div>"
    )


def table_view() -> None:
    header("Requirements Table", "The specification, segmented and annotated. Orange marks wording that cannot be tested.")
    doc = current_document("Run an analysis to read your specification here, with each requirement typed, scored and annotated.")
    if not doc:
        return
    st.html(overview_html(doc.requirements))

    with st.container(horizontal=True, vertical_alignment="bottom", gap="large"):
        filter_type = st.segmented_control("Filter by Type", ["All", "FR", "NFR"], default="All", required=True)
        only = st.pills("Show only", ["Uncertain", "Ambiguous", "With duplicates"], selection_mode="multi")
        layout = st.segmented_control("Display", ["Annotated", "Grid"], default="Annotated", required=True)

    def keep(req: RequirementRecord) -> bool:
        label = req.reviewer_label or req.predicted_label
        flags = {
            "Uncertain": is_uncertain(req),
            "Ambiguous": bool(req.ambiguities),
            "With duplicates": bool(req.duplicate_candidates),
        }
        type_ok = filter_type == "All" or (label is not None and label.value == filter_type)
        return type_ok and (not only or any(flags[name] for name in only))

    shown = [r for r in doc.requirements if keep(r)]
    if not shown:
        st.info("No requirements match the active filters.")
    elif layout == "Annotated":
        st.html(f'<div class="rq rq-spec">{"".join(map(spec_row, shown))}</div>')
    else:
        st.dataframe(
            pd.DataFrame([{
                "ID": r.requirement_id,
                "Requirement Text": r.raw_text,
                "Predicted": r.predicted_label.value if r.predicted_label else "-",
                "Adjudicated": r.reviewer_label.value if r.reviewer_label else "(predicted)",
                "Score": r.model_score,
                "Uncertain": is_uncertain(r),
                "Ambiguities": len(r.ambiguities),
                "Duplicates": len(r.duplicate_candidates),
                "Status": r.review_status.value,
            } for r in shown]),
            hide_index=True,
            alt="Classified requirements",
            column_config={
                "Requirement Text": st.column_config.TextColumn(width="large"),
                "Score": st.column_config.NumberColumn(format="%.2f"),
            },
        )


# -----------------------------------------------------------------------------
# 3. Ambiguity Review
# -----------------------------------------------------------------------------
def ambiguity_view() -> None:
    header("Ambiguity Review", "IEEE 830 asks for wording that can be verified. Dismiss an alert when the term is acceptable here.")
    doc = current_document("Run an analysis to see every vague term in its sentence, with the reason it cannot be tested.")
    if not doc:
        return
    flagged = [r for r in doc.requirements if r.ambiguities]
    if not flagged:
        st.success("No ambiguous phrasing detected in the analyzed requirements.")
        return
    alerts = sum(len(r.ambiguities) for r in flagged)
    st.markdown(f"Alerts: **{alerts}**, in **{len(flagged)}** of {len(doc.requirements)} requirements")

    for req in flagged:
        with st.container(border=True, key=f"card_amb_{req.requirement_id}"):
            st.html(f'{req_head(req)}<p class="rq rq-quote">{highlight_spans(req.raw_text, req.ambiguities)}</p>')
            for idx, amb in enumerate(req.ambiguities):
                text_col, button_col = st.columns([6, 1], vertical_alignment="center")
                text_col.html(
                    f'<div class="rq rq-issue"><strong>{highlight_spans(amb.phrase, [])}</strong>'
                    f'<span class="rq-id">{amb.rule_id}</span><p>{highlight_spans(amb.explanation, [])}</p></div>'
                )
                if button_col.button("Dismiss", key=f"dismiss_{req.requirement_id}_{idx}", width="stretch"):
                    dismiss_ambiguity_span(req, rule_id=amb.rule_id, phrase=amb.phrase)
                    st.rerun()
            st.caption(f"Characters {req.source_start} to {req.source_end} in the source document")


# -----------------------------------------------------------------------------
# 4. Duplicate Comparison
# -----------------------------------------------------------------------------
FLAG_TONES = {"confirmed duplicate": "ok", "rejected duplicate": "bad", "possible duplicate": "warn"}


def duplicates_view() -> None:
    header("Duplicate Comparison", "Pairs with a close meaning. Blue marks words that differ, red a negation or number that differs.")
    doc = current_document("Run an analysis to compare requirements that say the same thing, side by side.")
    if not doc:
        return
    by_id = {r.requirement_id: r for r in doc.requirements}
    pairs = unique_duplicate_pairs(doc.requirements)
    if not pairs:
        st.info(f"No duplicate candidates exceeded the similarity threshold ({st.session_state.similarity_threshold:.2f}).")
        return

    for idx, (req, cand) in enumerate(pairs):
        target = by_id.get(cand.candidate_id)
        if target:
            left, right = diff_pair(req.raw_text, target.raw_text)
            target_head = req_head(target)
        else:
            left, right = highlight_spans(req.raw_text, []), "(Target requirement text not found)"
            target_head = pill(cand.candidate_id)
        with st.container(border=True, key=f"card_dup_{idx}"):
            st.html(
                f'<div class="rq rq-pair"><div class="rq-side">{req_head(req)}<p>{left}</p></div>'
                f'<div class="rq-ring" role="img" aria-label="Cosine similarity {cand.similarity_score:.3f}" '
                f'style="--v:{cand.similarity_score * 100:.1f}"><span>{cand.similarity_score:.2f}</span></div>'
                f'<div class="rq-side">{target_head}<p>{right}</p></div></div>'
            )
            with st.container(horizontal=True, vertical_alignment="center"):
                st.html(
                    f'<div class="rq rq-head">{pill(cand.flag.capitalize(), FLAG_TONES.get(cand.flag, ""))}'
                    f'<span class="rq-num">Cosine similarity, threshold {st.session_state.similarity_threshold:.2f}</span></div>'
                )
                suffix = f"{req.requirement_id}_{cand.candidate_id}_{idx}"
                if target and cand.flag != "confirmed duplicate":
                    if st.button("Confirm Duplicate", icon=":material/check:", key=f"act_approve_{suffix}"):
                        review_duplicate_pair(req, target, confirmed=True, notes="Confirmed by reviewer")
                        st.rerun()
                if target and cand.flag != "rejected duplicate":
                    if st.button("Reject (Distinct)", icon=":material/close:", key=f"act_distinct_{suffix}"):
                        review_duplicate_pair(req, target, confirmed=False, notes="Distinct scope/obligation")
                        st.rerun()


# -----------------------------------------------------------------------------
# 5. Human Review
# -----------------------------------------------------------------------------
STATUS_ICONS = {
    ReviewStatus.PENDING: ":material/radio_button_unchecked:",
    ReviewStatus.APPROVED: ":material/check_circle:",
    ReviewStatus.EDITED: ":material/edit:",
    ReviewStatus.REJECTED: ":material/cancel:",
}
KEEP_MODEL = "Model prediction"


def next_pending(reqs: list[RequirementRecord], after: int = -1) -> Optional[str]:
    order = reqs[after + 1:] + reqs[:after + 1]
    return next((r.requirement_id for r in order if r.review_status == ReviewStatus.PENDING), None)


def review_view() -> None:
    header("Human Review", "Read the evidence, then decide. The model's prediction is kept next to your decision, never overwritten.")
    doc = current_document("Run an analysis to approve, correct or reject each prediction with its evidence in front of you.")
    if not doc:
        return
    reqs = doc.requirements
    ids = [r.requirement_id for r in reqs]
    metrics = get_review_metrics(reqs)
    st.progress(
        metrics["completion_rate_pct"] / 100.0,
        text=f"**{len(reqs) - metrics['pending']} of {len(reqs)} reviewed**: {metrics['approved']} approved, "
        f"{metrics['edited']} edited, {metrics['rejected']} rejected, {metrics['label_overrides']} type overrides",
    )
    if st.session_state.get("selected") not in ids:
        st.session_state.selected = next_pending(reqs) or ids[0]
    position = ids.index(st.session_state.selected)

    col_queue, col_detail = st.columns([2, 5], gap="medium")
    with col_queue, st.container(border=True, key="card_queue", gap="xsmall", height=560 if len(reqs) > 11 else "content"):
        for r in reqs:
            prefix = "qon" if r is reqs[position] else "q"
            flag = " :orange[:material/warning:]" if is_uncertain(r) or r.ambiguities else ""
            if st.button(
                f"{r.requirement_id}{flag}",
                icon=STATUS_ICONS[r.review_status],
                key=f"{prefix}_{r.requirement_id}",
                width="stretch",
            ):
                st.session_state.selected = r.requirement_id
                st.rerun()
    with col_detail, st.container(border=True, key="card_detail"):
        review_detail(doc, position)


def review_detail(doc: DocumentRecord, position: int) -> None:
    """Show one requirement with its evidence and the decision controls."""
    req = doc.requirements[position]
    model = req.predicted_label.value if req.predicted_label else "None"
    evidence = [(a.phrase, a.explanation) for a in req.ambiguities]
    evidence += [(f"Similar to {c.candidate_id}", f"Cosine similarity {c.similarity_score:.2f}, {c.flag}.") for c in req.duplicate_candidates]
    if is_uncertain(req):
        evidence.insert(0, ("Low score", "Close to the decision boundary: check FR against NFR."))
    st.html(
        f'{req_head(req)}<p class="rq rq-quote">{highlight_spans(req.raw_text, req.ambiguities)}</p>'
        f'<div class="rq rq-head" style="margin:1rem 0"><span class="rq-num">Model prediction: {model}</span>'
        f"{confidence(req.model_score, is_uncertain(req))}</div>"
        + "".join(
            f'<div class="rq rq-issue" style="margin-top:.75rem"><strong>{highlight_spans(name, [])}</strong>'
            f"<p>{highlight_spans(text, [])}</p></div>"
            for name, text in evidence
        )
    )

    widget = f"{doc.document_id}_{req.requirement_id}"
    choice = st.segmented_control(
        "Adjudicated Label",
        [KEEP_MODEL, "FR", "NFR"],
        default=req.reviewer_label.value if req.reviewer_label else KEEP_MODEL,
        required=True,
        key=f"label_{widget}",
    )
    new_label = None if choice == KEEP_MODEL else RequirementLabel(choice)
    if new_label != req.reviewer_label:
        req.reviewer_label = new_label
        st.rerun()
    notes = st.text_input("Reviewer Notes", value=req.reviewer_notes or "", key=f"notes_{widget}")
    req.reviewer_notes = notes if notes.strip() else None

    decision = None
    with st.container(horizontal=True):
        if st.button("Approve", icon=":material/check:", key="act_approve"):
            decision = ReviewStatus.APPROVED
        if st.button("Mark as edited", icon=":material/edit:", key="act_edit"):
            decision = ReviewStatus.EDITED
        if st.button("Reject", icon=":material/close:", key="act_reject"):
            decision = ReviewStatus.REJECTED
        if req.review_status != ReviewStatus.PENDING and st.button("Reset", type="tertiary", key="act_reset"):
            decision = ReviewStatus.PENDING
    if decision:
        update_requirement_review(req, decision)
        if decision != ReviewStatus.PENDING:
            st.session_state.selected = next_pending(doc.requirements, position) or req.requirement_id
        st.rerun()


# -----------------------------------------------------------------------------
# 6. Traceable Export
# -----------------------------------------------------------------------------
def export_view() -> None:
    header("Traceable Export", "Every file keeps source positions, model scores and your decisions.")
    doc = current_document("Run an analysis to download it as PDF, JSON, CSV or Markdown, with your decisions included.")
    if not doc:
        return
    json_output = export_to_json(doc)
    csv_df = export_to_csv(doc.requirements)
    dup_pairs_df = export_duplicate_pairs_to_csv(doc.requirements, similarity_threshold=st.session_state.similarity_threshold)
    md_summary = export_summary_markdown(doc)

    pdf_bytes = export_to_pdf(doc)

    col_d1, col_d2, col_d3, col_d4, col_d5 = st.columns(5)
    with col_d1:
        st.download_button(
            label="Download PDF",
            icon=":material/picture_as_pdf:",
            data=pdf_bytes,
            file_name=f"{doc.document_id}_classified_report.pdf",
            mime="application/pdf",
            type="primary",
            width="stretch",
        )
    with col_d2:
        st.download_button(
            label="Download JSON",
            icon=":material/data_object:",
            data=json_output,
            file_name=f"{doc.document_id}_reqmind_analysis.json",
            mime="application/json",
            type="secondary",
            width="stretch",
        )
    with col_d3:
        st.download_button(
            label="Download CSV",
            icon=":material/table:",
            data=csv_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{doc.document_id}_reqmind_audit.csv",
            mime="text/csv",
            type="secondary",
            width="stretch",
        )
    with col_d4:
        st.download_button(
            label="Duplicate Pairs",
            icon=":material/compare:",
            data=dup_pairs_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{doc.document_id}_duplicate_pairs.csv",
            mime="text/csv",
            type="secondary",
            width="stretch",
        )
    with col_d5:
        st.download_button(
            label="Summary MD",
            icon=":material/description:",
            data=md_summary.encode("utf-8"),
            file_name=f"{doc.document_id}_summary_report.md",
            mime="text/markdown",
            type="secondary",
            width="stretch",
        )

    st.markdown("### Executive Summary Preview")
    with st.container(border=True):
        st.markdown(md_summary)

    with st.expander("Preview Duplicate Pairs CSV"):
        if not dup_pairs_df.empty:
            st.dataframe(dup_pairs_df, width="stretch")
        else:
            st.info("No duplicate pairs identified above the threshold.")

    with st.expander("Preview Flattened Requirements CSV"):
        st.dataframe(csv_df, width="stretch")

    with st.expander("Preview Structured JSON Payload"):
        st.code(json_output[:2500] + "\n... (truncated for preview)", language="json")


# -----------------------------------------------------------------------------
# 7. Benchmarks & Models
# -----------------------------------------------------------------------------
def benchmarks_view() -> None:
    header("Benchmarks & Models", "Recorded results for classification, ambiguity rules and duplicate detection.")
    col_m1, col_m2 = st.columns(2)

    with col_m1:
        st.markdown("#### FR vs NFR Classification Benchmark")
        bench_data = pd.DataFrame([
            {"Model": "Majority Baseline", "Accuracy": "65.7%", "Macro-F1": "39.6%", "F1 FR": "79.3%", "F1 NFR": "0.0%"},
            {"Model": "DeBERTa-v3-small", "Accuracy": "89.2%", "Macro-F1": "88.1%", "F1 FR": "91.7%", "F1 NFR": "84.4%"},
            {"Model": "Calibrated SVM (TF-IDF)", "Accuracy": "87.5%", "Macro-F1": "85.9%", "F1 FR": "90.7%", "F1 NFR": "81.2%"},
            {"Model": "TF-IDF + LogReg", "Accuracy": "87.5%", "Macro-F1": "85.5%", "F1 FR": "91.0%", "F1 NFR": "80.0%"},
            {"Model": "MiniLM Embeddings + LogReg", "Accuracy": "85.5%", "Macro-F1": "83.3%", "F1 FR": "89.4%", "F1 NFR": "77.2%"},
        ])
        st.dataframe(bench_data, width="stretch", hide_index=True, alt="FR and NFR classification benchmark")

        st.markdown("#### Score Calibration & Model Evolution")
        st.markdown(
            "- **Contextual Transformer:** Fine-tuned `microsoft/deberta-v3-small` in FP32 with disentangled self-attention. Achieves the highest NFR recall (**85.58%**) and overall Macro-F1 (**88.05%**).\n"
            "- **Calibrated Linear SVM:** Platt scaling sigmoid calibration ensures smooth probability curves on top of TF-IDF n-grams.\n"
            "- **Uncertainty Alert:** Predictions with score < configured threshold (default `0.65`) flag borderline requirements (e.g. accessibility, subtle UX constraints) for engineer validation."
        )

    with col_m2:
        st.markdown("#### Ambiguity Detection (IEEE 830 Lexicon Rules)")
        st.markdown(
            "- **Evaluation Standard:** Evaluated against 85 rule-coverage test cases (`ambiguity_gold.json`).\n"
            "- **Rule Categories:** Vague Adverbs, Weak Modals, Usability Adjectives, Unquantified Availability, Vague Quality, Discretionary Clauses.\n"
            "- **Lexical Bounds Notice:** Rule engines provide 100% precision on targeted terms but do not generalize to out-of-lexicon domain jargon without retraining or LLM integration."
        )

        st.markdown("#### Duplicate Detection (Sentence Transformers + Guards)")
        sim_benchmark = pd.DataFrame([
            {"Method": "Raw TF-IDF Cosine", "Recall": "88.9%", "Precision": "55.2%", "F1": "68.1%"},
            {"Method": "SentenceTransformer (raw)", "Recall": "100.0%", "Precision": "50.0%", "F1": "66.7%"},
            {"Method": "SentenceTransformer + Guards", "Recall": "100.0%", "Precision": "53.1%", "F1": "69.3%"},
        ])
        st.dataframe(sim_benchmark, width="stretch", hide_index=True, alt="Duplicate detection benchmark")

    with st.expander("Confusion Matrices (Training & Validation)", icon=":material/grid_on:", expanded=False):
        col_fig1, col_fig2, col_fig3 = st.columns(3)
        with col_fig1:
            st.markdown("**Fine-Tuned DeBERTa-v3 (Val Split, N=950)**")
            fig_deb = Path("reports/figures/step3_deberta_val_confusion_matrix.png")
            if fig_deb.exists():
                st.image(str(fig_deb), caption="DeBERTa-v3-small (89.16% Acc, 88.05% F1)")
        with col_fig2:
            st.markdown("**Optimized SVM (5-Fold CV, N=4,748)**")
            fig_svm = Path("reports/figures/optimized_svm_cv_confusion_matrix.png")
            if fig_svm.exists():
                st.image(str(fig_svm), caption="Calibrated Linear SVM (87.74% Acc, 86.16% F1)")
        with col_fig3:
            st.markdown("**Baseline SVM**")
            fig_base = Path("reports/figures/phase3_confusion_tfidf_svm.png")
            if fig_base.exists():
                st.image(str(fig_base), caption="Baseline TF-IDF SVM")
