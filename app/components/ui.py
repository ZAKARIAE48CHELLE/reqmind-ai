"""HTML fragments shared by the Streamlit views. All user text is escaped here."""

import re
from difflib import SequenceMatcher
from html import escape
from itertools import groupby
from typing import Iterable, Optional

from reqmind.schemas import AmbiguitySpan, RequirementLabel, RequirementRecord, ReviewStatus

STATUS_TONES = {
    ReviewStatus.PENDING: "",
    ReviewStatus.APPROVED: "ok",
    ReviewStatus.EDITED: "fr",
    ReviewStatus.REJECTED: "bad",
}
CONFLICT_WORD = re.compile(r"not|never|no|cannot|neither|nor|\d.*", re.IGNORECASE)


def pill(text: str, tone: str = "") -> str:
    return f'<span class="rq-pill {tone}">{escape(text)}</span>'


def label_pill(label: Optional[RequirementLabel]) -> str:
    return pill(label.value, label.value.lower()) if label else pill("Unclassified")


def status_pill(status: ReviewStatus) -> str:
    return pill(status.value.capitalize(), STATUS_TONES[status])


def req_head(req: RequirementRecord) -> str:
    return (
        f'<div class="rq rq-head"><span class="rq-id">{escape(req.requirement_id)}</span>'
        f"{label_pill(req.reviewer_label or req.predicted_label)}{status_pill(req.review_status)}</div>"
    )


def confidence(score: Optional[float], uncertain: bool) -> str:
    if score is None:
        return '<span class="rq-num">-</span>'
    low = " low" if uncertain else ""
    return (
        f'<span class="rq-num"><span class="rq-bar{low}"><i style="width:{score * 100:.0f}%"></i></span>'
        f"{score:.2f}</span>"
    )


def highlight_spans(text: str, spans: Iterable[AmbiguitySpan]) -> str:
    """Mark each ambiguous phrase in the sentence; overlapping spans are merged."""
    merged: list[list[int]] = []
    for span in sorted(spans, key=lambda s: s.start):
        if merged and span.start < merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], span.end)
        else:
            merged.append([span.start, span.end])
    out, pos = "", 0
    for start, end in merged:
        out += f"{escape(text[pos:start])}<mark>{escape(text[start:end])}</mark>"
        pos = end
    return out + escape(text[pos:])


def diff_pair(text_a: str, text_b: str) -> tuple[str, str]:
    """Mark the words that differ between two requirements; negations and numbers stand out."""
    a, b = text_a.split(), text_b.split()

    def key(word: str) -> str:
        return word.lower().strip(".,;:()\"'")

    def tone(word: str) -> str:
        return "conflict" if CONFLICT_WORD.fullmatch(key(word)) else "diff"

    def render(words: list[str], same: bool) -> list[str]:
        if same:
            return [escape(" ".join(words))] if words else []
        return [f'<mark class="{t}">{escape(" ".join(run))}</mark>' for t, run in groupby(words, tone)]

    out_a, out_b = [], []
    matcher = SequenceMatcher(None, [key(w) for w in a], [key(w) for w in b], autojunk=False)
    for op, a0, a1, b0, b1 in matcher.get_opcodes():
        out_a += render(a[a0:a1], op == "equal")
        out_b += render(b[b0:b1], op == "equal")
    return " ".join(out_a), " ".join(out_b)
