"""Tests for PromptManager, PromptVersionManager, and ProviderRegistry."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from google.api_core import exceptions as google_exceptions

from config.settings import Settings
from prompt_engine.prompt_manager import PromptManager
from prompt_engine.prompt_versioning import PromptVersionManager
from providers.gemini_provider import GeminiProvider
from providers.openai_provider import OpenAIProvider


def test_template_extraction_and_rendering() -> None:
    mgr = PromptManager()
    placeholders = mgr.extract_placeholders(
        "Hello {{role}}", "Analyze {{topic}} using {{role}} guidelines"
    )
    assert placeholders == ["role", "topic"]

    rendered = mgr.render_template(
        "Analyze {{topic}} for {{audience}}", {"topic": "RAG", "audience": "engineers"}
    )
    assert rendered == "Analyze RAG for engineers"


def test_prompt_validation_catches_empty_and_unresolved() -> None:
    mgr = PromptManager()
    empty_res = mgr.validate_prompts("System", "   ")
    assert not empty_res.is_valid
    assert any("empty" in err.lower() for err in empty_res.errors)

    unresolved_res = mgr.validate_prompts("Sys", "Hello {{missing_var}}")
    assert unresolved_res.is_valid
    assert unresolved_res.placeholders == ["missing_var"]
    assert len(unresolved_res.warnings) >= 1


def test_offline_demo_execution_does_not_fabricate_metrics() -> None:
    mgr = PromptManager()
    resp = mgr.run_prompt(
        provider_name="offline_demo",
        model_name="demo-grounded-responder",
        system_prompt="Return JSON.",
        user_prompt="Summarize SLA",
        demo_case={
            "reference_context": "SLA is 99.9%.",
            "expected_answer": '{"sla": "99.9%"}',
            "expected_constraints": {"format": "json", "required_json_keys": ["sla"]},
        },
    )
    assert resp.success is True
    assert resp.is_offline_demo is True
    assert resp.latency_ms is None
    assert resp.token_usage is None
    assert '"sla": "99.9%"' in resp.content


def test_unconfigured_live_providers_fail_gracefully() -> None:
    openai_p = OpenAIProvider(api_key="")
    gemini_p = GeminiProvider(api_key="")

    r1 = openai_p.generate("sys", "hello")
    r2 = gemini_p.generate("sys", "hello")

    assert r1.success is False and r1.error is not None
    assert r2.success is False and r2.error is not None
    assert r1.content == "" and r2.content == ""


def test_prompt_versioning_save_list_and_compare(tmp_path: Path) -> None:
    store = tmp_path / "versions.json"
    vm = PromptVersionManager(storage_path=store)

    v1 = vm.save_version(
        prompt_name="qa_prompt",
        system_prompt="Answer concisely.",
        user_prompt="What is {{q}}?",
        notes="v1 baseline",
        tags=["baseline"],
    )
    v2 = vm.save_version(
        prompt_name="qa_prompt",
        system_prompt="Answer concisely using only the provided context.",
        user_prompt="What is {{q}}? Cite exact numbers.",
        notes="v2 stricter grounding",
        tags=["grounded"],
    )

    assert v1.version_number == 1
    assert v2.version_number == 2
    assert len(vm.list_versions("qa_prompt")) == 2

    diff = vm.compare_versions(v1, v2)
    assert diff.identical is False
    assert diff.system_word_delta > 0
    assert diff.user_word_delta > 0
    assert "+Answer concisely using only the provided context." in diff.system_diff


def test_gemini_default_timeout_is_60_seconds(monkeypatch) -> None:
    monkeypatch.delenv("PROMPTLAB_REQUEST_TIMEOUT", raising=False)
    settings = Settings()
    assert settings.request_timeout_seconds == 60
    gp = GeminiProvider(api_key="test-key")
    assert gp.timeout_seconds == 60
    assert gp.max_retries == 2


def test_gemini_retries_transient_504_then_succeeds() -> None:
    fake_response = SimpleNamespace(
        text="Recovered response",
        usage_metadata=SimpleNamespace(
            prompt_token_count=10, candidates_token_count=5, total_token_count=15
        ),
    )
    fake_model = MagicMock()
    fake_model.generate_content.side_effect = [
        google_exceptions.DeadlineExceeded("504 Deadline expired"),
        google_exceptions.ServiceUnavailable("503 Unavailable"),
        fake_response,
    ]

    with (
        patch("google.generativeai.configure"),
        patch("google.generativeai.GenerativeModel", return_value=fake_model),
        patch("providers.gemini_provider.time.sleep") as mock_sleep,
    ):
        gp = GeminiProvider(api_key="test-key", timeout_seconds=60, backoff_seconds=1.0)
        resp = gp.generate("sys", "hello")

    assert resp.success is True
    assert resp.content == "Recovered response"
    assert resp.token_usage is not None and resp.token_usage.total_tokens == 15
    assert fake_model.generate_content.call_count == 3
    assert [call.args[0] for call in mock_sleep.call_args_list] == [1.0, 2.0]
    assert fake_model.generate_content.call_args.kwargs["request_options"] == {"timeout": 60}


def test_gemini_exhausts_retries_on_persistent_timeout_without_fabricating() -> None:
    fake_model = MagicMock()
    fake_model.generate_content.side_effect = google_exceptions.DeadlineExceeded(
        "504 Deadline expired before operation could complete."
    )

    with (
        patch("google.generativeai.configure"),
        patch("google.generativeai.GenerativeModel", return_value=fake_model),
        patch("providers.gemini_provider.time.sleep") as mock_sleep,
    ):
        gp = GeminiProvider(api_key="test-key", timeout_seconds=60, backoff_seconds=0.5)
        resp = gp.generate("sys", "hello")

    assert resp.success is False
    assert resp.content == ""
    assert resp.token_usage is None
    assert resp.is_offline_demo is False
    assert resp.error is not None and "504" in resp.error
    assert fake_model.generate_content.call_count == 3
    assert [call.args[0] for call in mock_sleep.call_args_list] == [0.5, 1.0]


def test_gemini_does_not_retry_auth_or_invalid_request_errors() -> None:
    for err in (
        google_exceptions.Unauthenticated("401 Invalid API key"),
        google_exceptions.PermissionDenied("403 Permission denied"),
        google_exceptions.InvalidArgument("400 Bad request"),
        google_exceptions.NotFound("404 Model not found"),
    ):
        fake_model = MagicMock()
        fake_model.generate_content.side_effect = err

        with (
            patch("google.generativeai.configure"),
            patch("google.generativeai.GenerativeModel", return_value=fake_model),
            patch("providers.gemini_provider.time.sleep") as mock_sleep,
        ):
            gp = GeminiProvider(api_key="test-key", backoff_seconds=1.0)
            resp = gp.generate("sys", "hello")

        assert resp.success is False
        assert resp.content == ""
        assert fake_model.generate_content.call_count == 1
        mock_sleep.assert_not_called()
