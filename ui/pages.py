"""Modular Streamlit page renderers for PromptLab.

Business logic lives in ``prompt_engine``, ``evaluation``, ``datasets``,
``regression``, and ``analytics``. This module strictly handles presentation
and user interaction.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analytics.dashboard_metrics import (
    build_category_performance_df,
    build_historical_trends_df,
    build_model_performance_df,
    build_results_dataframe,
    compute_dashboard_kpis,
)
from analytics.report_generator import (
    generate_all_runs_csv_bytes,
    generate_markdown_report,
    generate_regression_csv_bytes,
    generate_run_csv_bytes,
    save_report_files,
)
from config.settings import get_settings
from datasets.dataset_manager import DatasetManager, EvaluationCase
from evaluation.evaluation_engine import EvaluationEngine, EvaluationResult
from evaluation.hallucination_checks import HEURISTIC_LIMITATION_NOTE
from evaluation.scoring import CRITERIA_NAMES, ScoringConfig
from prompt_engine.prompt_manager import PromptManager
from prompt_engine.prompt_versioning import PromptVersionManager
from providers.provider_registry import ModelOption, ProviderRegistry
from regression.comparison import compare_runs
from regression.regression_runner import EvaluationRun, RegressionRunner
from utils.data_loader import dataframe_to_csv_bytes


def _render_findings(result: EvaluationResult) -> None:
    """Display structured hallucination and failure-analysis findings."""
    st.caption(f"Limitation note: {result.limitation_note}")
    for finding in result.failure_findings:
        icon = "✅" if finding.passed else ("🚨" if finding.severity == "critical" else "⚠️")
        status_text = "PASS" if finding.passed else f"FAIL ({finding.severity.upper()})"
        with st.expander(f"{icon} {finding.check_name} — {status_text}", expanded=not finding.passed):
            st.write(finding.explanation)
            if finding.evidence:
                st.markdown("**Evidence:**")
                for ev in finding.evidence:
                    st.code(ev, language="text")


def _select_model_widget(
    registry: ProviderRegistry,
    key_prefix: str,
    label: str = "Select Model / Demo Profile",
) -> ModelOption:
    """Render a model selector showing live availability and offline demo options."""
    options = registry.list_model_options(include_unconfigured_live=True)
    default_opt = registry.get_default_selection()
    default_idx = next(
        (i for i, o in enumerate(options) if o.label == default_opt.label), 0
    )
    selected_label = st.selectbox(
        label,
        options=[o.label for o in options],
        index=default_idx,
        key=f"{key_prefix}_model_select",
    )
    selected = next(o for o in options if o.label == selected_label)
    if selected.is_offline_demo:
        st.info(
            "Offline Demonstration Mode active: responses are deterministic local fixtures, "
            "not live LLM calls. API latency and token usage are not fabricated."
        )
    elif not selected.is_configured:
        st.warning(
            f"Provider `{selected.provider}` has no API key configured in `.env` or "
            "environment variables. Executing will return a graceful configuration error."
        )
    return selected


def render_dashboard_page() -> None:
    """Render the Analytics Dashboard view."""
    st.header("Analytics Dashboard")
    st.caption("Evaluation metrics, failure rates, model comparisons, and historical trends.")

    runner = RegressionRunner()
    dataset_mgr = DatasetManager()
    runs = runner.list_runs()
    cases = dataset_mgr.load_cases()

    if not runs:
        st.info(
            "No evaluation runs recorded yet. Run the sample evaluation suite below "
            "using Offline Demonstration Mode (or a configured live API key) to populate analytics."
        )
        registry = ProviderRegistry()
        default_opt = registry.get_default_selection()
        if st.button("Run Initial Sample Evaluation Suite", type="primary"):
            with st.spinner(f"Running {len(cases)} sample cases with {default_opt.label}..."):
                runner.run_suite(
                    cases=cases,
                    provider_name=default_opt.provider,
                    model_name=default_opt.model,
                    run_name=f"Baseline Suite ({default_opt.model})",
                )
            st.rerun()
        return

    kpis = compute_dashboard_kpis(runs)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Dataset Cases", len(cases))
    c2.metric("Recorded Runs", kpis.total_runs)
    c3.metric(
        "Passed / Failed",
        f"{kpis.passed_cases} / {kpis.failed_cases}",
        delta=f"{kpis.overall_pass_rate:.1%} pass rate",
    )
    c4.metric("Avg Heuristic Score", f"{kpis.average_score:.3f}")
    latency_label = (
        f"{kpis.average_measured_latency_ms:.1f} ms"
        if kpis.average_measured_latency_ms is not None
        else "N/A (Offline)"
    )
    c5.metric("Avg Measured Latency", latency_label)

    st.divider()

    col_left, col_right = st.columns(2)

    cat_df = build_category_performance_df(runs)
    with col_left:
        st.subheader("Performance by Evaluation Category")
        if not cat_df.empty:
            fig_cat = px.bar(
                cat_df,
                x="category",
                y="avg_score",
                color="pass_rate",
                hover_data=["cases", "passed", "failed"],
                range_y=[0, 1.05],
                color_continuous_scale="Tealgrn",
                labels={"avg_score": "Avg Score", "category": "Category", "pass_rate": "Pass Rate"},
            )
            fig_cat.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_cat, use_container_width=True)

    model_df = build_model_performance_df(runs)
    with col_right:
        st.subheader("Model Comparison Results")
        if not model_df.empty:
            fig_mod = px.bar(
                model_df,
                x="model_label",
                y=["avg_score", "pass_rate"],
                barmode="group",
                range_y=[0, 1.05],
                labels={"value": "Score / Rate", "model_label": "Provider / Model", "variable": "Metric"},
            )
            fig_mod.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_mod, use_container_width=True)

    col_trend, col_lat = st.columns(2)
    trends_df = build_historical_trends_df(runs)
    with col_trend:
        st.subheader("Historical Evaluation Trends")
        if not trends_df.empty:
            fig_trend = go.Figure()
            fig_trend.add_trace(
                go.Scatter(
                    x=trends_df["created_at"],
                    y=trends_df["average_score"],
                    mode="lines+markers",
                    name="Avg Score",
                )
            )
            fig_trend.add_trace(
                go.Scatter(
                    x=trends_df["created_at"],
                    y=trends_df["pass_rate"],
                    mode="lines+markers",
                    name="Pass Rate",
                )
            )
            fig_trend.update_layout(
                height=340,
                yaxis=dict(range=[0, 1.05]),
                margin=dict(l=10, r=10, t=20, b=10),
            )
            st.plotly_chart(fig_trend, use_container_width=True)

    with col_lat:
        st.subheader("Measured Response Latency")
        results_df = build_results_dataframe(runs)
        measured_df = results_df[results_df["latency_ms"].notna()]
        if measured_df.empty:
            st.info(
                "No live API latency measurements recorded yet. Offline demonstration runs "
                "do not fabricate latency metrics."
            )
        else:
            fig_lat = px.box(
                measured_df,
                x="model_label",
                y="latency_ms",
                color="model_label",
                labels={"latency_ms": "Latency (ms)", "model_label": "Model"},
            )
            fig_lat.update_layout(height=340, showlegend=False, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig_lat, use_container_width=True)

    st.subheader("Recent Evaluation Runs")
    st.dataframe(
        trends_df.sort_values("created_at", ascending=False),
        use_container_width=True,
        hide_index=True,
    )
    st.download_button(
        label="Download Full Historical Results (CSV)",
        data=generate_all_runs_csv_bytes(runs),
        file_name="promptlab_all_runs.csv",
        mime="text/csv",
    )


def render_playground_page() -> None:
    """Render the Prompt Playground and Prompt Versioning view."""
    st.header("Prompt Playground")
    st.caption("Experiment with system/user prompts, evaluate responses, and manage prompt versions.")

    registry = ProviderRegistry()
    prompt_mgr = PromptManager(registry=registry)
    version_mgr = PromptVersionManager()
    engine = EvaluationEngine()

    if "pg_system_prompt" not in st.session_state:
        st.session_state.pg_system_prompt = (
            "You are a concise, factual assistant. Answer strictly from the provided context."
        )
    if "pg_user_prompt" not in st.session_state:
        st.session_state.pg_user_prompt = (
            "Summarize the key security rule in 2 bullet points: {{context}}"
        )

    tab_play, tab_versions = st.tabs(["Experiment & Evaluate", "Version History & Diff"])

    with tab_play:
        col_cfg, col_main = st.columns([1, 2])
        with col_cfg:
            selected_model = _select_model_widget(registry, "playground")
            temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
            max_tokens = st.number_input("Max Tokens (0 = provider default)", min_value=0, max_value=4096, value=0, step=64)

            use_judge = st.checkbox(
                "Enable LLM-as-a-Judge (requires live API key)",
                value=False,
                disabled=selected_model.is_offline_demo or not selected_model.is_configured,
            )

            saved_versions = version_mgr.list_versions()
            if saved_versions:
                load_id = st.selectbox(
                    "Load Saved Prompt Version",
                    options=["(None)"] + [v.version_id for v in saved_versions],
                )
                if load_id != "(None)" and st.button("Load Selected Version"):
                    loaded = version_mgr.get_version(load_id)
                    if loaded:
                        st.session_state.pg_system_prompt = loaded.system_prompt
                        st.session_state.pg_user_prompt = loaded.user_prompt
                        st.rerun()

        with col_main:
            system_prompt = st.text_area(
                "System Prompt",
                key="pg_system_prompt",
                height=110,
            )
            user_prompt = st.text_area(
                "User Prompt (supports {{variables}})",
                key="pg_user_prompt",
                height=140,
            )

            placeholders = prompt_mgr.extract_placeholders(system_prompt, user_prompt)
            variables: Dict[str, str] = {}
            if placeholders:
                st.markdown("**Template Variables**")
                for ph in placeholders:
                    variables[ph] = st.text_input(
                        f"{{{{{ph}}}}}",
                        value="External contractors are prohibited from exporting raw customer PII.",
                        key=f"pg_var_{ph}",
                    )

            with st.expander("Optional Evaluation Reference & Constraints", expanded=False):
                ref_context = st.text_area("Reference Context", height=80, key="pg_ref_ctx")
                exp_answer = st.text_area("Expected Answer / Key Facts", height=70, key="pg_exp_ans")
                fmt_choice = st.selectbox(
                    "Expected Format",
                    options=["none", "json", "bullet_list", "numbered_list", "markdown_table", "single_sentence"],
                    key="pg_fmt",
                )
                must_inc_raw = st.text_input("Required Keywords (comma-separated)", key="pg_must_inc")
                must_exc_raw = st.text_input("Forbidden Terms (comma-separated)", key="pg_must_exc")

            if st.button("Run Prompt", type="primary"):
                constraints: Dict[str, Any] = {}
                if fmt_choice != "none":
                    constraints["format"] = fmt_choice
                if must_inc_raw.strip():
                    constraints["must_include"] = [x.strip() for x in must_inc_raw.split(",") if x.strip()]
                if must_exc_raw.strip():
                    constraints["must_exclude"] = [x.strip() for x in must_exc_raw.split(",") if x.strip()]

                rendered_user = prompt_mgr.render_template(user_prompt, variables)
                demo_case = (
                    {
                        "reference_context": ref_context,
                        "expected_answer": exp_answer,
                        "expected_constraints": constraints,
                    }
                    if selected_model.is_offline_demo
                    else None
                )

                with st.spinner("Executing prompt..."):
                    resp = prompt_mgr.run_prompt(
                        provider_name=selected_model.provider,
                        model_name=selected_model.model,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        variables=variables,
                        temperature=temperature,
                        max_tokens=max_tokens if max_tokens > 0 else None,
                        demo_case=demo_case,
                    )
                    eval_res = engine.evaluate_response(
                        case_id="playground_adhoc",
                        response_text=resp.content,
                        category="Playground",
                        system_prompt=system_prompt,
                        user_input=rendered_user,
                        reference_context=ref_context,
                        expected_answer=exp_answer,
                        expected_constraints=constraints,
                        provider_response=resp,
                        enable_llm_judge=use_judge,
                        judge_provider=selected_model.provider,
                        judge_model=selected_model.model,
                    )
                st.session_state.pg_last_eval = eval_res

        if "pg_last_eval" in st.session_state:
            res: EvaluationResult = st.session_state.pg_last_eval
            st.divider()
            st.subheader("Generated Response & Evaluation")
            if not res.execution_success:
                st.error(res.execution_error or "Execution failed.")
            else:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Status", "PASS" if res.passed else "FAIL")
                m2.metric("Heuristic Score", f"{res.overall_heuristic_score:.3f}")
                m3.metric(
                    "Latency",
                    f"{res.latency_ms:.1f} ms" if res.latency_ms is not None else "N/A (Offline)",
                )
                total_tok = (
                    res.token_usage.get("total_tokens")
                    if res.token_usage
                    else None
                )
                m4.metric("Total Tokens", str(total_tok) if total_tok is not None else "N/A")

                st.text_area("Model Output", value=res.response_text, height=180, disabled=True)

                st.markdown("**Deterministic Heuristic Criterion Scores**")
                score_df = pd.DataFrame(
                    [
                        {
                            "Criterion": k,
                            "Score": v,
                            "Source": "Deterministic Heuristic",
                            "Note": res.heuristic_notes.get(k, ""),
                        }
                        for k, v in res.heuristic_scores.items()
                    ]
                )
                st.dataframe(score_df, use_container_width=True, hide_index=True)

                if res.llm_judge and res.llm_judge.executed:
                    st.markdown(
                        f"**LLM-as-a-Judge ({res.llm_judge.judge_provider}/{res.llm_judge.judge_model})** — "
                        f"Overall: `{res.llm_judge.overall_score}`"
                    )
                    st.write(res.llm_judge.rationale)
                    st.json(res.llm_judge.scores)
                elif res.llm_judge and res.llm_judge.error:
                    st.warning(f"LLM Judge skipped/failed: {res.llm_judge.error}")

                st.markdown("**Hallucination & Failure Checks**")
                _render_findings(res)

        with st.expander("Save Current Prompt Version", expanded=False):
            with st.form("save_prompt_version_form"):
                p_name = st.text_input("Prompt Name", value="security_summarizer")
                p_notes = st.text_input("Version Notes", value="Initial prompt experiment")
                p_tags = st.text_input("Tags (comma-separated)", value="playground, v1")
                submitted = st.form_submit_button("Save Version")
                if submitted:
                    try:
                        saved = version_mgr.save_version(
                            prompt_name=p_name,
                            system_prompt=st.session_state.pg_system_prompt,
                            user_prompt=st.session_state.pg_user_prompt,
                            notes=p_notes,
                            tags=[t.strip() for t in p_tags.split(",") if t.strip()],
                        )
                        st.success(f"Saved prompt version `{saved.version_id}`.")
                    except ValueError as exc:
                        st.error(str(exc))

    with tab_versions:
        versions = version_mgr.list_versions()
        if not versions:
            st.info("No prompt versions saved yet. Save a prompt version in the first tab.")
            return

        v_df = pd.DataFrame(
            [
                {
                    "version_id": v.version_id,
                    "prompt_name": v.prompt_name,
                    "version": v.version_number,
                    "hash": v.content_hash,
                    "tags": ", ".join(v.tags),
                    "notes": v.notes,
                    "created_at": v.created_at,
                }
                for v in versions
            ]
        )
        st.dataframe(v_df, use_container_width=True, hide_index=True)

        if len(versions) >= 2:
            st.subheader("Compare Prompt Versions")
            col_a, col_b = st.columns(2)
            ids = [v.version_id for v in versions]
            id_a = col_a.selectbox("Version A (Baseline)", ids, index=0)
            id_b = col_b.selectbox("Version B (Candidate)", ids, index=len(ids) - 1)
            va = version_mgr.get_version(id_a)
            vb = version_mgr.get_version(id_b)
            if va and vb:
                diff = version_mgr.compare_versions(va, vb)
                d1, d2, d3 = st.columns(3)
                d1.metric("Identical Content", "Yes" if diff.identical else "No")
                d2.metric("System Word Delta", f"{diff.system_word_delta:+d}")
                d3.metric("User Word Delta", f"{diff.user_word_delta:+d}")
                st.markdown("**System Prompt Diff**")
                st.code(diff.system_diff, language="diff")
                st.markdown("**User Prompt Diff**")
                st.code(diff.user_diff, language="diff")


def render_model_comparison_page() -> None:
    """Render the side-by-side Model Comparison view."""
    st.header("Model Comparison")
    st.caption(
        "Submit the same prompt across multiple configured LLMs or offline demonstration profiles "
        "and compare responses, measured latencies, token usage, and evaluation scores."
    )

    registry = ProviderRegistry()
    prompt_mgr = PromptManager(registry=registry)
    engine = EvaluationEngine()
    options = registry.list_model_options(include_unconfigured_live=True)
    option_map = {o.label: o for o in options}

    default_labels = [o.label for o in options if o.is_configured][:3]
    selected_labels = st.multiselect(
        "Select Models / Profiles to Compare",
        options=list(option_map.keys()),
        default=default_labels,
    )

    col1, col2 = st.columns(2)
    with col1:
        sys_prompt = st.text_area(
            "System Prompt",
            value="Answer accurately from the provided reference context. Do not fabricate metrics.",
            height=110,
        )
        user_prompt = st.text_area(
            "User Prompt",
            value="What is the refund policy for annual Enterprise subscriptions?",
            height=110,
        )
    with col2:
        ref_ctx = st.text_area(
            "Optional Reference Context",
            value="Annual Enterprise subscriptions are eligible for a full refund within 30 days of initial purchase.",
            height=110,
        )
        exp_ans = st.text_area(
            "Optional Expected Answer",
            value="Annual Enterprise subscriptions qualify for a full refund within 30 days of purchase.",
            height=110,
        )

    temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05, key="mc_temp")

    if st.button("Compare Selected Models", type="primary"):
        if not selected_labels:
            st.warning("Select at least one model or offline demo profile.")
            return

        targets: List[Tuple[str, str]] = [
            (option_map[lbl].provider, option_map[lbl].model) for lbl in selected_labels
        ]
        results: List[EvaluationResult] = []
        with st.spinner("Running prompt across selected models..."):
            for provider_name, model_name in targets:
                demo_case = (
                    {"reference_context": ref_ctx, "expected_answer": exp_ans}
                    if provider_name == "offline_demo"
                    else None
                )
                effective_user = (
                    f"Reference Context:\n{ref_ctx}\n\nQuestion:\n{user_prompt}"
                    if ref_ctx.strip() and provider_name != "offline_demo"
                    else user_prompt
                )
                resp = prompt_mgr.run_prompt(
                    provider_name=provider_name,
                    model_name=model_name,
                    system_prompt=sys_prompt,
                    user_prompt=effective_user,
                    temperature=temperature,
                    demo_case=demo_case,
                )
                eval_res = engine.evaluate_response(
                    case_id="model_comparison",
                    response_text=resp.content,
                    category="Model Comparison",
                    system_prompt=sys_prompt,
                    user_input=user_prompt,
                    reference_context=ref_ctx,
                    expected_answer=exp_ans,
                    provider_response=resp,
                )
                results.append(eval_res)
        st.session_state.mc_results = results

    if "mc_results" in st.session_state and st.session_state.mc_results:
        evals: List[EvaluationResult] = st.session_state.mc_results
        rows = []
        for r in evals:
            toks = r.token_usage or {}
            rows.append(
                {
                    "Model": f"{r.provider_name}/{r.model_name}",
                    "Mode": "Offline Demo" if r.is_offline_demo else "Live API",
                    "Execution": "OK" if r.execution_success else f"Error: {r.execution_error}",
                    "Passed": r.passed,
                    "Heuristic Score": r.overall_heuristic_score,
                    "Latency (ms)": r.latency_ms,
                    "Total Tokens": toks.get("total_tokens") if isinstance(toks, dict) else None,
                    "Failed Checks": ", ".join(r.failed_checks),
                }
            )
        comp_df = pd.DataFrame(rows)
        st.subheader("Comparison Summary")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        ok_df = comp_df[comp_df["Execution"] == "OK"]
        if not ok_df.empty:
            fig = px.bar(
                ok_df,
                x="Model",
                y="Heuristic Score",
                color="Passed",
                range_y=[0, 1.05],
                title="Heuristic Evaluation Score by Model",
            )
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Generated Responses & Failure Inspection")
        for r in evals:
            title = f"{r.provider_name}/{r.model_name} — Score: {r.overall_heuristic_score:.3f} ({'PASS' if r.passed else 'FAIL'})"
            with st.expander(title, expanded=True):
                if not r.execution_success:
                    st.error(r.execution_error)
                else:
                    st.write(r.response_text)
                    _render_findings(r)


def render_datasets_page() -> None:
    """Render the Evaluation Datasets CRUD & browser view."""
    st.header("Evaluation Datasets")
    st.caption("Browse, filter, create, edit, and export reusable evaluation test cases.")

    mgr = DatasetManager()
    cases = mgr.load_cases()

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Test Cases", len(cases))
    m2.metric("Categories", len({c.category for c in cases}))
    m3.metric("Domains", len({c.domain for c in cases}))

    f1, f2, f3 = st.columns(3)
    cat_filter = f1.selectbox("Category", ["All"] + mgr.list_categories())
    dom_filter = f2.selectbox("Domain", ["All"] + sorted({c.domain for c in cases}))
    search_q = f3.text_input("Search Test ID / Prompt")

    filtered = mgr.filter_cases(
        category=cat_filter, domain=dom_filter, search_text=search_q
    )

    table_df = pd.DataFrame(
        [
            {
                "test_id": c.test_id,
                "category": c.category,
                "domain": c.domain,
                "severity": c.severity,
                "user_input": c.user_input[:90] + ("..." if len(c.user_input) > 90 else ""),
                "has_context": bool(c.reference_context.strip()),
            }
            for c in filtered
        ]
    )
    st.dataframe(table_df, use_container_width=True, hide_index=True)

    if filtered:
        selected_id = st.selectbox("Inspect Case", [c.test_id for c in filtered])
        selected = mgr.get_case(selected_id)
        if selected:
            with st.expander(f"Case Details: {selected.test_id}", expanded=True):
                st.markdown(f"**Category:** `{selected.category}` | **Domain:** `{selected.domain}` | **Severity:** `{selected.severity}`")
                st.markdown("**System Prompt:**")
                st.code(selected.system_prompt or "(none)", language="text")
                st.markdown("**User Input:**")
                st.write(selected.user_input)
                if selected.reference_context:
                    st.markdown("**Reference Context:**")
                    st.info(selected.reference_context)
                if selected.expected_answer:
                    st.markdown("**Expected Answer:**")
                    st.success(selected.expected_answer)
                st.markdown("**Evaluation Criteria:**")
                st.write(selected.evaluation_criteria)
                st.markdown("**Expected Constraints:**")
                st.json(selected.expected_constraints)

                if st.button(f"Delete Case {selected.test_id}"):
                    mgr.delete_case(selected.test_id)
                    st.success(f"Deleted {selected.test_id}")
                    st.rerun()

    st.divider()
    col_add, col_io = st.columns(2)
    with col_add:
        st.subheader("Add New Evaluation Case")
        with st.form("add_eval_case_form"):
            new_id = st.text_input("Test ID", placeholder="e.g., RAG-010")
            new_cat = st.text_input("Category", value="RAG Grounding")
            new_dom = st.text_input("Domain", value="General")
            new_sev = st.selectbox("Severity", ["high", "medium", "low"])
            new_sys = st.text_area("System Prompt", height=70)
            new_usr = st.text_area("User Input", height=80)
            new_ctx = st.text_area("Reference Context (optional)", height=80)
            new_exp = st.text_area("Expected Answer / Criteria Summary", height=70)
            new_crit = st.text_input("Criteria (comma-separated)")
            new_cons_raw = st.text_area(
                "Expected Constraints (JSON)",
                value='{"must_include": []}',
                height=80,
            )
            if st.form_submit_button("Add Case"):
                try:
                    constraints = json.loads(new_cons_raw) if new_cons_raw.strip() else {}
                    case = EvaluationCase(
                        test_id=new_id,
                        category=new_cat,
                        domain=new_dom,
                        severity=new_sev,
                        system_prompt=new_sys,
                        user_input=new_usr,
                        reference_context=new_ctx,
                        expected_answer=new_exp,
                        evaluation_criteria=[x.strip() for x in new_crit.split(",") if x.strip()],
                        expected_constraints=constraints,
                    )
                    mgr.add_case(case)
                    st.success(f"Added case `{case.test_id}`.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to add case: {exc}")

    with col_io:
        st.subheader("Export / Import Dataset")
        dataset_json = json.dumps([c.to_dict() for c in cases], indent=2)
        st.download_button(
            "Download Dataset (JSON)",
            data=dataset_json.encode("utf-8"),
            file_name="promptlab_dataset.json",
            mime="application/json",
        )
        uploaded = st.file_uploader("Import Cases from JSON", type=["json"])
        overwrite_imp = st.checkbox("Overwrite existing test IDs on import", value=False)
        if uploaded is not None and st.button("Import Uploaded JSON"):
            try:
                payload = json.loads(uploaded.read().decode("utf-8"))
                count = mgr.import_cases(payload, overwrite=overwrite_imp)
                st.success(f"Imported {count} evaluation cases.")
                st.rerun()
            except Exception as exc:
                st.error(f"Import failed: {exc}")


def render_regression_page() -> None:
    """Render the Regression Testing, Run Comparison, and Failure Analysis view."""
    st.header("Regression Testing")
    st.caption(
        "Execute evaluation suites reproducibly, compare runs to spot regressions, "
        "inspect failures, and promote discovered bugs into the dataset."
    )

    dataset_mgr = DatasetManager()
    registry = ProviderRegistry()
    settings = get_settings()

    tab_run, tab_compare, tab_failures = st.tabs(
        ["Run & Re-run Suites", "Compare Runs (Diff)", "Inspect & Promote Failures"]
    )

    with tab_run:
        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("Execute New Suite")
            selected_model = _select_model_widget(registry, "regression")
            cat_choice = st.selectbox(
                "Dataset Subset",
                ["All"] + dataset_mgr.list_categories(),
                key="reg_cat_choice",
            )
            run_name = st.text_input(
                "Run Name",
                value=f"Suite ({cat_choice}) - {selected_model.model}",
            )
            threshold = st.slider(
                "Pass Threshold", 0.30, 0.95, float(settings.pass_threshold), 0.05
            )
            sys_override = st.text_area(
                "Optional System Prompt Override (leave blank to use each case's prompt)",
                height=80,
            )
            if st.button("Run Evaluation Suite", type="primary"):
                target_cases = dataset_mgr.filter_cases(category=cat_choice)
                runner = RegressionRunner(
                    scoring_config=ScoringConfig(pass_threshold=threshold)
                )
                with st.spinner(f"Evaluating {len(target_cases)} cases..."):
                    new_run = runner.run_suite(
                        cases=target_cases,
                        provider_name=selected_model.provider,
                        model_name=selected_model.model,
                        run_name=run_name,
                        system_prompt_override=sys_override or None,
                    )
                st.success(
                    f"Completed run `{new_run.run_id}`: "
                    f"{new_run.summary.passed_cases}/{new_run.summary.total_cases} passed "
                    f"(avg score {new_run.summary.average_score:.3f})."
                )
                st.rerun()

        with col_right:
            st.subheader("Re-run Saved Baseline")
            runner = RegressionRunner()
            runs = runner.list_runs()
            if not runs:
                st.info("No saved runs available to re-run yet.")
            else:
                prev_id = st.selectbox(
                    "Select Previous Run",
                    [f"{r.run_id} | {r.run_name} ({r.model_name})" for r in runs],
                ).split(" | ")[0]
                rerun_model = _select_model_widget(
                    registry, "rerun", label="Target Model for Re-run"
                )
                if st.button("Re-run Exact Test Cases"):
                    with st.spinner("Re-running test cases..."):
                        rerun = runner.rerun_previous(
                            previous_run_id=prev_id,
                            dataset_manager=dataset_mgr,
                            provider_name=rerun_model.provider,
                            model_name=rerun_model.model,
                        )
                    st.success(
                        f"Created re-run `{rerun.run_id}`: "
                        f"{rerun.summary.passed_cases}/{rerun.summary.total_cases} passed."
                    )
                    st.rerun()

    with tab_compare:
        runner = RegressionRunner()
        runs = runner.list_runs()
        if len(runs) < 2:
            st.info("At least two saved evaluation runs are required to perform a regression diff.")
        else:
            run_labels = [
                f"{r.run_id} | {r.run_name} ({r.model_name}) [{'Offline Demo' if r.is_offline_demo else 'Live API'}]"
                for r in runs
            ]
            c1, c2 = st.columns(2)
            base_sel = c1.selectbox("Baseline Run", run_labels, index=min(1, len(run_labels) - 1))
            cand_sel = c2.selectbox("Candidate Run", run_labels, index=0)
            drop_thresh = st.slider("Regression Score Drop Threshold", 0.01, 0.30, 0.05, 0.01)

            base_run = runner.load_run(base_sel.split(" | ")[0])
            cand_run = runner.load_run(cand_sel.split(" | ")[0])
            if base_run and cand_run:
                if base_run.is_offline_demo != cand_run.is_offline_demo:
                    st.warning(
                        "You are comparing a Live API run against an Offline Demonstration run. "
                        "Offline demo outputs are deterministic local fixtures."
                    )
                diff = compare_runs(base_run, cand_run, regression_drop_threshold=drop_thresh)
                k1, k2, k3, k4, k5 = st.columns(5)
                k1.metric("Pass Rate Delta", f"{diff.pass_rate_delta:+.1%}")
                k2.metric("Avg Score Delta", f"{diff.average_score_delta:+.3f}")
                k3.metric("Regressed Cases", diff.regressed_count)
                k4.metric("Improved Cases", diff.improved_count)
                k5.metric("Unchanged Cases", diff.unchanged_count)

                crit_df = pd.DataFrame(
                    [
                        {"Criterion": k, "Score Delta": v}
                        for k, v in diff.criteria_deltas.items()
                    ]
                )
                fig_delta = px.bar(
                    crit_df,
                    x="Criterion",
                    y="Score Delta",
                    color="Score Delta",
                    color_continuous_scale="RdYlGn",
                    title="Criterion Score Deltas (Candidate - Baseline)",
                )
                st.plotly_chart(fig_delta, use_container_width=True)

                diff_df = diff.to_dataframe()
                st.dataframe(diff_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download Regression Comparison (CSV)",
                    data=generate_regression_csv_bytes(diff),
                    file_name=f"regression_{base_run.run_id}_vs_{cand_run.run_id}.csv",
                    mime="text/csv",
                )

    with tab_failures:
        runner = RegressionRunner()
        runs = runner.list_runs()
        if not runs:
            st.info("Run an evaluation suite first to inspect failures.")
        else:
            sel_label = st.selectbox(
                "Select Run to Inspect",
                [f"{r.run_id} | {r.run_name} ({r.summary.failed_cases} failed)" for r in runs],
                key="fail_run_select",
            )
            sel_run = runner.load_run(sel_label.split(" | ")[0])
            if sel_run:
                failed_df = runner.failed_results_to_dataframe(sel_run)
                if failed_df.empty:
                    st.success("All cases passed in this run!")
                else:
                    st.dataframe(failed_df, use_container_width=True, hide_index=True)
                    st.download_button(
                        "Export Failed Test Cases (CSV)",
                        data=dataframe_to_csv_bytes(failed_df),
                        file_name=f"{sel_run.run_id}_failed_cases.csv",
                        mime="text/csv",
                    )

                    failed_cases = runner.get_failed_results(sel_run)
                    chosen_cid = st.selectbox(
                        "Inspect Failure Evidence & Promote to Dataset",
                        [str(r["case_id"]) for r in failed_cases],
                    )
                    chosen_res = next(r for r in failed_cases if r["case_id"] == chosen_cid)
                    st.markdown("**Model Response:**")
                    st.code(chosen_res.get("response_text") or "(empty)", language="text")
                    st.markdown("**Failure Findings:**")
                    for f in chosen_res.get("failure_findings") or []:
                        if not f.get("passed"):
                            st.error(f"**{f.get('check_name')}**: {f.get('explanation')}")
                            for ev in f.get("evidence") or []:
                                st.code(ev, language="text")

                    src_case = dataset_mgr.get_case(chosen_cid)
                    if src_case and st.button("Add Discovered Failure as Regression Case"):
                        added = dataset_mgr.add_failure_to_dataset(
                            source_case=src_case,
                            failure_note=str(chosen_res.get("failure_summary") or ""),
                        )
                        st.success(f"Added regression test case `{added.test_id}` to dataset.")


def render_reports_page() -> None:
    """Render the Reports view with downloadable CSV and Markdown exports."""
    st.header("Reports")
    st.caption("Inspect evaluation outputs and export downloadable CSV and Markdown reports.")

    runner = RegressionRunner()
    runs = runner.list_runs()
    if not runs:
        st.info("No evaluation runs available yet. Run an evaluation suite from Dashboard or Regression Testing.")
        return

    sel_label = st.selectbox(
        "Select Evaluation Run",
        [f"{r.run_id} | {r.run_name} | {r.created_at}" for r in runs],
    )
    run = runner.load_run(sel_label.split(" | ")[0])
    if not run:
        return

    md_text = generate_markdown_report(run)
    results_df = build_results_dataframe([run])

    col_d1, col_d2, col_d3 = st.columns(3)
    col_d1.download_button(
        "Download Run Results (CSV)",
        data=generate_run_csv_bytes(run),
        file_name=f"{run.run_id}_results.csv",
        mime="text/csv",
    )
    col_d2.download_button(
        "Download Summary Report (Markdown)",
        data=md_text.encode("utf-8"),
        file_name=f"{run.run_id}_report.md",
        mime="text/markdown",
    )
    if col_d3.button("Save Report Files to data/reports/"):
        csv_p, md_p = save_report_files(run)
        st.success(f"Saved `{csv_p.name}` and `{md_p.name}` to `data/reports/`.")

    st.subheader("Case-Level Results Table")
    st.dataframe(results_df, use_container_width=True, hide_index=True)

    st.subheader("Markdown Report Preview")
    st.markdown(md_text)
