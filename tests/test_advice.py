"""CI-safe tests for Step B (advice note). Synthetic fixture, stubbed LLM, no network."""

import json
from datetime import date
from pathlib import Path

import pytest

import transcribe
from transcribe import (
    ADVICE_HEADINGS,
    AdviceError,
    InterviewMeta,
    LlmResult,
    advice_model,
    advice_path,
    advice_thinking,
    make_advice,
    output_path,
    parse_advise_args,
    parse_qa_note,
    safe_name,
    unverified_quotes,
    write_advice,
)

FIXTURES = Path(__file__).parent / "fixtures"
QA = (FIXTURES / "acme_backend_qa.md").read_text(encoding="utf-8")
JD = (FIXTURES / "acme_backend_jd.txt").read_text(encoding="utf-8")
GOOD_BODY = "\n\n".join(f"## {h}\n\n內容 「就是我們之前有把服務搬到 EKS」" for h in ADVICE_HEADINGS)


@pytest.fixture
def stub(monkeypatch):
    state = {"calls": [], "text": GOOD_BODY, "truncated": False, "raises": None}

    def fake_call(system, user, thinking_level, schema=None, model=None):
        state["calls"].append({"system": system, "user": user, "thinking": thinking_level, "model": model})
        if state["raises"]:
            raise state["raises"]
        return LlmResult(text=state["text"], truncated=state["truncated"])

    monkeypatch.setattr(transcribe, "call_llm", fake_call)
    monkeypatch.setattr(transcribe, "count_llm_tokens", lambda text, model=None: 100)
    monkeypatch.delenv("GEMINI_ADVICE_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_ADVICE_THINKING", raising=False)
    return state


def frontmatter_of(text):
    fm, _ = parse_qa_note(text)
    return fm


# --- naming ---------------------------------------------------------------------


def test_safe_name_shared_and_step_a_names_unchanged():
    meta = InterviewMeta("A/B Co: Ltd", "後端 工程師.", "一面", date(2026, 1, 2), "")
    assert safe_name("A/B Co: Ltd") == "A-B-Co-Ltd"
    assert safe_name("///") == "unknown"
    assert output_path(meta, Path("x")) == Path("x/2026-01-02-A-B-Co-Ltd-後端-工程師.md")
    assert advice_path(meta, Path("x")) == Path("x/2026-01-02-A-B-Co-Ltd-後端-工程師-advice.md")


def test_advice_path_next_to_qa(stub, tmp_path):
    qa = tmp_path / "2026-01-02-Acme-Backend-Engineer.md"
    qa.write_text(QA, encoding="utf-8")
    out = write_advice(QA, JD, "file", qa, qa.parent)
    assert out == tmp_path / "2026-01-02-Acme-Backend-Engineer-advice.md"


def test_out_overrides_dir(stub, tmp_path):
    qa = tmp_path / "q.md"
    out = write_advice(QA, JD, "file", qa, tmp_path / "vault")
    assert out.parent == tmp_path / "vault" and out.exists()


def test_existing_advice_not_overwritten(stub, tmp_path):
    qa = tmp_path / "q.md"
    target = write_advice(QA, JD, "file", qa, tmp_path)
    target.write_text("keep", encoding="utf-8")
    with pytest.raises(SystemExit):
        write_advice(QA, JD, "file", qa, tmp_path)
    assert target.read_text(encoding="utf-8") == "keep"


# --- frontmatter / wikilink -----------------------------------------------------


def test_frontmatter_and_wikilink(stub):
    text = make_advice(QA, JD, "pasted", "2026-01-02-Acme-Backend-Engineer")
    fm = frontmatter_of(text)
    assert fm["date"] == "2026-01-02"
    assert fm["company"] == "Acme" and fm["role"] == "Backend Engineer" and fm["round"] == "一面"
    assert fm["type"] == "interview-advice"
    assert fm["transcript"] == "[[2026-01-02-Acme-Backend-Engineer]]"
    assert fm["model"] == transcribe.DEFAULT_ADVICE_MODEL
    assert fm["jd_source"] == "pasted"
    assert fm["source_audio"] == "synthetic-acme"
    assert "[[2026-01-02-Acme-Backend-Engineer]]" in text.split("---", 2)[2]
    assert "Kubernetes, Terraform" not in text and JD.strip() not in text  # JD not embedded


def test_wikilink_uses_actual_qa_filename(stub, tmp_path):
    qa = tmp_path / "renamed-note.md"
    out = write_advice(QA, JD, "file", qa, tmp_path)
    assert frontmatter_of(out.read_text(encoding="utf-8"))["transcript"] == "[[renamed-note]]"


# --- prompt / model -------------------------------------------------------------


def test_prompt_contains_note_and_jd(stub):
    make_advice(QA, JD, "file", "q")
    call = stub["calls"][0]
    assert QA.strip() in call["user"] and "Terraform / IaC" in call["user"]
    assert call["thinking"] == "high"


def test_model_env_and_default(stub, monkeypatch):
    assert advice_model() == transcribe.DEFAULT_ADVICE_MODEL != transcribe.DEFAULT_GEMINI_MODEL
    monkeypatch.setenv("GEMINI_ADVICE_MODEL", "my-model")
    monkeypatch.setenv("GEMINI_ADVICE_THINKING", "medium")
    assert advice_model() == "my-model" and advice_thinking() == "medium"
    make_advice(QA, JD, "file", "q")
    assert stub["calls"][0]["model"] == "my-model" and stub["calls"][0]["thinking"] == "medium"


def test_rejected_model_names_env_var(stub):
    class Rejected(Exception):
        code = 404

    stub["raises"] = Rejected("model not found")
    with pytest.raises(AdviceError, match="GEMINI_ADVICE_MODEL"):
        make_advice(QA, JD, "file", "q")


def test_prompt_file_lists_every_heading():
    prompt = (transcribe.PROMPTS_DIR / "advice.md").read_text(encoding="utf-8")
    for h in ADVICE_HEADINGS:
        assert f"\n## {h}\n" in prompt, h


# --- failures write nothing -----------------------------------------------------


def test_missing_heading_fails_and_writes_nothing(stub, tmp_path):
    stub["text"] = GOOD_BODY.replace("## 後續準備清單", "## 其他")
    with pytest.raises(AdviceError, match="後續準備清單"):
        write_advice(QA, JD, "file", tmp_path / "q.md", tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_truncated_fails(stub):
    stub["truncated"] = True
    with pytest.raises(AdviceError, match="截斷"):
        make_advice(QA, JD, "file", "q")


def test_over_token_limit(stub, monkeypatch):
    monkeypatch.setattr(transcribe, "count_llm_tokens", lambda text, model=None: 999_999_999)
    with pytest.raises(AdviceError, match="太長"):
        make_advice(QA, JD, "file", "q")
    assert stub["calls"] == []


def test_empty_jd(stub):
    with pytest.raises(AdviceError, match="JD"):
        make_advice(QA, "  ", "file", "q")


# --- frontmatter parser ---------------------------------------------------------


def test_parse_qa_note_fields_and_body():
    fm, body = parse_qa_note(QA)
    assert fm["duration"] == "12:30" and fm["company"] == "Acme"
    assert body.startswith("### 開場")


@pytest.mark.parametrize(
    "text, msg",
    [
        ("### 開場\n\n**我**：hi", "沒有 frontmatter"),
        ("---\ndate: 2026-01-02\n", "沒有結尾"),
        ('---\ndate: 2026-01-02\ncompany: "A"\n---\n\nx', "role"),
        ('---\ncompany: "A"\nrole: "B"\n---\n\nx', "date"),
    ],
)
def test_parse_qa_note_errors(text, msg):
    with pytest.raises(AdviceError, match=msg):
        parse_qa_note(text)


def test_bad_date_is_clear(stub):
    bad = QA.replace("date: 2026-01-02", "date: yesterday")
    with pytest.raises(AdviceError, match="date"):
        make_advice(bad, JD, "file", "q")


# --- quote post-check -----------------------------------------------------------


def test_unverified_quotes_whitespace_insensitive():
    _, body = parse_qa_note(QA)
    advice = "「就是我們之前 有把服務搬到\nEKS」 與 「我從來沒用過 Docker」"
    assert unverified_quotes(advice, body) == ["我從來沒用過 Docker"]


def test_unverified_quotes_appended_not_dropped(stub):
    stub["text"] = GOOD_BODY + "\n\n另外「這句話是模型編的」"
    text = make_advice(QA, JD, "file", "q")
    assert text.count("## 未驗證引文") == 1
    tail = text.split("## 未驗證引文")[1]
    assert "「這句話是模型編的」" in tail and "就是我們之前" not in tail
    assert "另外「這句話是模型編的」" in text  # original kept


def test_all_quotes_verified_adds_no_section(stub):
    assert "未驗證引文" not in make_advice(QA, JD, "file", "q")


# --- CLI ------------------------------------------------------------------------


def test_advise_help_works(capsys):
    with pytest.raises(SystemExit) as e:
        parse_advise_args(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    assert "--jd" in out and "--out" in out and "GEMINI_ADVICE_MODEL" in out


def test_advise_missing_file():
    with pytest.raises(SystemExit):
        parse_advise_args(["nope.md"])


def test_advise_main_with_jd_file(stub, tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)
    qa = tmp_path / "n.md"
    qa.write_text(QA, encoding="utf-8")
    transcribe.advise_main([str(qa), "--jd", str(FIXTURES / "acme_backend_jd.txt")])
    out = tmp_path / "2026-01-02-Acme-Backend-Engineer-advice.md"
    assert frontmatter_of(out.read_text(encoding="utf-8"))["jd_source"] == "file"


def test_advise_main_editor_prefilled_from_frontmatter(stub, tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)
    seen = {}

    def fake_prompt(default_date, company="", role="", round_="一面"):
        seen.update(date=default_date, company=company, role=role, round=round_)
        return InterviewMeta(company, role, round_, default_date, "pasted JD text")

    monkeypatch.setattr(transcribe, "prompt_meta", fake_prompt)
    qa = tmp_path / "n.md"
    qa.write_text(QA, encoding="utf-8")
    transcribe.advise_main([str(qa)])
    assert seen == {"date": date(2026, 1, 2), "company": "Acme", "role": "Backend Engineer", "round": "一面"}
    assert "pasted JD text" in stub["calls"][0]["user"]


def test_advise_flag_rejects_no_llm():
    with pytest.raises(SystemExit):
        transcribe.parse_args(["--from-raw", __file__, "--advise", "--no-llm"])


def test_prompt_meta_prefills_form(monkeypatch, tmp_path):
    captured = {}

    def fake_run(cmd):
        captured["form"] = Path(cmd[-1]).read_text(encoding="utf-8")
        Path(cmd[-1]).write_text(captured["form"] + "the jd", encoding="utf-8")

        class R:
            returncode = 0

        return R()

    monkeypatch.setenv("EDITOR", "true")
    monkeypatch.setattr("builtins.input", lambda *_: "")
    monkeypatch.setattr(transcribe.subprocess, "run", fake_run)
    meta = transcribe.prompt_meta(date(2026, 1, 2), "Acme", "Backend Engineer", "二面")
    assert "公司：Acme" in captured["form"] and "輪次：二面" in captured["form"]
    assert meta.jd == "the jd" and meta.round == "二面"
