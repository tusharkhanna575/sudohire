"""Streamlit rendering of the analysis result. Logic lives in presenters."""

from __future__ import annotations

from typing import Any

import streamlit as st

from sudohire_ui import presenters as p


def render_dashboard(result: dict[str, Any], provider: str) -> None:
    job_fit = result.get("job_fit") or {}

    st.header("Results")
    notes = p.not_evaluated_notes(result)

    col_score, col_summary = st.columns([1, 2])
    with col_score:
        st.metric(p.ESTIMATE_LABEL, p.format_estimate(job_fit))
        st.caption(job_fit.get("disclaimer") or p.ESTIMATE_CAVEAT)
    with col_summary:
        interpretation = result.get("interpretation") or {}
        if interpretation.get("summary"):
            st.subheader("Summary")
            st.markdown(p.md_escape(interpretation["summary"]))
        if notes:
            st.warning(
                "Some parts were not evaluated, so the estimate uses fewer signals:\n\n"
                + "\n".join(f"- {p.md_escape(n)}" for n in notes)
            )

    st.subheader("How the estimate is built")
    st.dataframe(p.component_rows(job_fit), hide_index=True, width="stretch")

    _render_skills(result)
    _render_relevance(result.get("interpretation"))
    _render_feedback(result.get("feedback"))

    metadata = result.get("metadata") or {}
    with st.expander("About this analysis"):
        st.text(
            f"Provider: {p.PROVIDER_LABELS.get(provider, provider)} · "
            f"model: {metadata.get('model', 'n/a')} · "
            f"AI calls: {metadata.get('llm_calls', 'n/a')} · "
            f"time: {float(metadata.get('elapsed_ms', 0)) / 1000:.1f} s"
        )
        st.caption(p.md_escape(result.get("privacy_notice") or ""))


def _render_skills(result: dict[str, Any]) -> None:
    st.subheader("Skills")
    categories = p.category_rows(result.get("category_scores"))
    if categories:
        st.dataframe(
            categories,
            hide_index=True,
            width="stretch",
            column_config={
                "Score": st.column_config.ProgressColumn(
                    "Share proven", min_value=0.0, max_value=1.0, format="percent"
                )
            },
        )

    groups = p.skill_groups(result.get("skills"))
    matched, missing, additional = st.tabs(
        [
            f"Matched ({len(groups.matched_required) + len(groups.matched_preferred)})",
            f"Missing ({len(groups.missing_required) + len(groups.missing_preferred)})",
            f"Additional ({len(groups.additional)})",
        ]
    )
    with matched:
        _rows_or_note("Required", groups.matched_required, "No required skills matched.")
        _rows_or_note("Preferred", groups.matched_preferred, "No preferred skills matched.")
    with missing:
        st.markdown("**Required**")
        st.text(", ".join(groups.missing_required) or "None missing.")
        st.markdown("**Preferred**")
        st.text(", ".join(groups.missing_preferred) or "None missing.")
    with additional:
        st.caption("Skills in your resume that the job description does not mention.")
        st.text(", ".join(groups.additional) or "None.")

    coverage = result.get("keyword_coverage")
    if coverage:
        st.caption(
            f"Keyword coverage: {float(coverage.get('score', 0)) * 100:.0f}% of the job "
            "description's most frequent terms appear in the resume."
        )


def _rows_or_note(title: str, rows: list[dict[str, str]], empty: str) -> None:
    st.markdown(f"**{title}**")
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
    else:
        st.write(empty)


def _render_relevance(interpretation: dict[str, Any] | None) -> None:
    if not interpretation:
        return
    st.subheader("Relevance")
    cols = st.columns(3)
    for col, key in zip(
        cols, ("experience_relevance", "project_relevance", "education_relevance"), strict=True
    ):
        item = interpretation.get(key) or {}
        with col:
            st.markdown(f"**{p.humanize(key)}:** {p.RATING_LABELS.get(item.get('rating'), '—')}")
            st.markdown(p.md_escape(item.get("rationale", "")))
            for quote in item.get("evidence") or []:
                st.caption(f"“{p.md_escape(quote)}”")
    transferable = interpretation.get("transferable_skills") or []
    if transferable:
        st.markdown("**Transferable experience for missing skills**")
        for t in transferable:
            st.markdown(
                f"- **{p.md_escape(t.get('missing_skill'))}**: {p.md_escape(t.get('explanation'))}"
            )
            st.caption(f"“{p.md_escape(t.get('related_evidence'))}”")


def _render_feedback(feedback: dict[str, Any] | None) -> None:
    if not feedback:
        return
    st.subheader("Feedback")
    strengths, weaknesses = st.columns(2)
    with strengths:
        st.markdown("**Strengths**")
        _points(feedback.get("strengths"), "None reported.")
    with weaknesses:
        st.markdown("**Weaknesses**")
        _points(feedback.get("weaknesses"), "None reported.")

    missing = feedback.get("missing_evidence") or []
    if missing:
        st.markdown("**Missing evidence**")
        for m in missing:
            st.markdown(f"- **{p.md_escape(m.get('skill'))}**: {p.md_escape(m.get('issue'))}")
            st.caption(f"Suggestion: {p.md_escape(m.get('suggestion'))}")

    suggestions = feedback.get("suggestions") or []
    if suggestions:
        st.markdown("**Suggestions**")
        st.markdown("\n".join(f"- {p.md_escape(s)}" for s in suggestions))

    rewrites = feedback.get("bullet_rewrites") or []
    if rewrites:
        st.markdown("**Rewrite suggestions**")
        st.caption(
            "Rewrites only rephrase what your resume already says. Fill any [bracketed] "
            "placeholder with a real figure, or remove it. Never add claims that are not true."
        )
        for r in rewrites:
            with st.container(border=True):
                st.markdown("Original")
                st.text(r.get("original", ""))
                st.markdown("Suggested")
                st.text(r.get("rewritten", ""))
                if r.get("rationale"):
                    st.caption(p.md_escape(r["rationale"]))
                if r.get("placeholders"):
                    st.caption("Fill in: " + p.md_escape(", ".join(r["placeholders"])))


def _points(points: list[dict[str, Any]] | None, empty: str) -> None:
    if not points:
        st.write(empty)
        return
    for point in points:
        st.markdown(f"- {p.md_escape(point.get('point'))}")
        if point.get("evidence"):
            st.caption(f"“{p.md_escape(point['evidence'])}”")
