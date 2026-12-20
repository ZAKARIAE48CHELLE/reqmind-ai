"""Tests for the HTML fragments used by the Streamlit views."""

from types import SimpleNamespace

from app.components.ui import diff_pair, highlight_spans, label_pill
from reqmind.schemas import RequirementLabel


def span(start, end):
    return SimpleNamespace(start=start, end=end)


def test_highlight_spans_marks_phrases_and_escapes_text():
    assert highlight_spans("Be fast <b> & easy", [span(14, 18), span(3, 7)]) == (
        "Be <mark>fast</mark> &lt;b&gt; &amp; <mark>easy</mark>"
    )


def test_highlight_spans_merges_overlaps():
    assert highlight_spans("very easy to use", [span(0, 9), span(5, 16)]) == "<mark>very easy to use</mark>"


def test_diff_pair_flags_negations_and_numbers_as_conflicts():
    a, b = diff_pair("It shall keep logs 30 days.", "It shall not keep logs 24 hours.")
    assert a == 'It shall keep logs <mark class="conflict">30</mark> <mark class="diff">days.</mark>'
    assert b == (
        'It shall <mark class="conflict">not</mark> keep logs '
        '<mark class="conflict">24</mark> <mark class="diff">hours.</mark>'
    )


def test_diff_pair_joins_neighbouring_words():
    assert diff_pair("log in", "log in by email")[1] == 'log in <mark class="diff">by email</mark>'


def test_diff_pair_escapes_text():
    assert diff_pair("<b>", "<i>") == ('<mark class="diff">&lt;b&gt;</mark>', '<mark class="diff">&lt;i&gt;</mark>')


def test_label_pill():
    assert 'rq-pill nfr">NFR' in label_pill(RequirementLabel.NFR)
    assert "Unclassified" in label_pill(None)
