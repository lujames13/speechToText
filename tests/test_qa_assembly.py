"""CI-safe tests for label-only Q&A assembly. Synthetic segments, stubbed LLM, no network."""

import json
from datetime import date

import pytest

import transcribe
from transcribe import (
    InterviewMeta,
    InvariantError,
    LabelError,
    LlmResult,
    Section,
    Segment,
    apply_asr_fixes,
    assemble_markdown,
    check_invariant,
    make_note,
    output_path,
    parse_args,
    parse_labels,
    resolve_roles,
    _parse_meta_file,
)

META = InterviewMeta("Acme", "後端工程師", "一面", date(2026, 1, 2), "JD: Kubernetes, Terraform")

TEXTS = [
    "你好，歡迎來面試。",   # 0 A
    "謝謝，我是小明。",     # 1 B
    "請介紹一下經驗。",     # 2 A
    "呃就是我做過 EKS。",   # 3 B
    "然後去監控。",         # 4 B
    "有什麼想問的嗎？",     # 5 A
    "沒有了，謝謝。",       # 6 B
]
SPK = ["SPEAKER_00", "SPEAKER_01", "SPEAKER_00", "SPEAKER_01", "SPEAKER_01", "SPEAKER_00", "SPEAKER_01"]


def segs(speakers=SPK) -> list[Segment]:
    return [Segment(i, i * 10.0, i * 10.0 + 9, spk, t) for i, (spk, t) in enumerate(zip(speakers, TEXTS))]


def good_labels(**over) -> dict:
    d = {
        "speaker_roles": [
            {"speaker": "SPEAKER_00", "role": "interviewer"},
            {"speaker": "SPEAKER_01", "role": "candidate"},
        ],
        "sections": [
            {"kind": "opening", "title": "", "first_seg": 0, "last_seg": 1},
            {"kind": "question", "title": "經驗介紹", "first_seg": 2, "last_seg": 4},
            {"kind": "closing", "title": "", "first_seg": 5, "last_seg": 6},
        ],
    }
    d.update(over)
    return d


def sections_of(d):
    return [Section(s["kind"], s["title"], s["first_seg"], s["last_seg"]) for s in d["sections"]]


@pytest.fixture
def stub_llm(monkeypatch):
    """Queue of canned responses; records prompts."""
    state = {"queue": [], "calls": []}

    def fake_call(system, user, thinking_level, schema=None):
        state["calls"].append((system, user, schema))
        return LlmResult(text=json.dumps(state["queue"].pop(0)), truncated=False)

    monkeypatch.setattr(transcribe, "call_llm", fake_call)
    monkeypatch.setattr(transcribe, "count_llm_tokens", lambda text: 100)
    return state


# --- assembly -----------------------------------------------------------------


def test_assembly_headings_turns_and_merge():
    labels = parse_labels(json.dumps(good_labels()), segs())
    body = assemble_markdown(segs(), resolve_roles(segs(), labels), labels.sections)
    lines = [l for l in body.split("\n") if l]
    assert lines[0] == "### 開場"
    assert "### Q1 經驗介紹 `t=00:20`" in lines
    assert "### 結尾" in lines
    # segments 3+4 are consecutive candidate turns -> one merged turn
    assert "**我**：呃就是我做過 EKS。然後去監控。" in lines
    assert "**面試官**：請介紹一下經驗。" in lines


def test_question_numbering_skips_opening_and_closing():
    d = good_labels(sections=[
        {"kind": "opening", "title": "", "first_seg": 0, "last_seg": 1},
        {"kind": "question", "title": "A", "first_seg": 2, "last_seg": 3},
        {"kind": "question", "title": "B", "first_seg": 4, "last_seg": 5},
        {"kind": "closing", "title": "", "first_seg": 6, "last_seg": 6},
    ])
    labels = parse_labels(json.dumps(d), segs())
    body = assemble_markdown(segs(), resolve_roles(segs(), labels), labels.sections)
    assert "### Q1 A " in body and "### Q2 B " in body


def test_second_interviewer_label():
    d = good_labels(speaker_roles=[
        {"speaker": "SPEAKER_00", "role": "interviewer"},
        {"speaker": "SPEAKER_01", "role": "candidate"},
    ])
    ss = segs(["SPEAKER_00", "SPEAKER_01", "SPEAKER_02", "SPEAKER_01", "SPEAKER_01", "SPEAKER_00", "SPEAKER_01"])
    d["speaker_roles"].append({"speaker": "SPEAKER_02", "role": "interviewer_B"})
    labels = parse_labels(json.dumps(d), ss)
    body = assemble_markdown(ss, resolve_roles(ss, labels), labels.sections)
    assert "**面試官B**：請介紹一下經驗。" in body


# --- verbatim invariant ---------------------------------------------------------


def _assembled():
    labels = parse_labels(json.dumps(good_labels()), segs())
    roles = resolve_roles(segs(), labels)
    return roles, labels, assemble_markdown(segs(), roles, labels.sections)


def test_invariant_passes_ignoring_whitespace():
    roles, _, body = _assembled()
    check_invariant(segs(), roles, body.replace("，", "， "))


def test_invariant_detects_altered_text():
    roles, _, body = _assembled()
    with pytest.raises(InvariantError):
        check_invariant(segs(), roles, body.replace("EKS", "AKS"))


def test_invariant_detects_dropped_and_duplicated_turn():
    roles, _, body = _assembled()
    with pytest.raises(InvariantError):
        check_invariant(segs(), roles, body.replace("**面試官**：請介紹一下經驗。", ""))
    with pytest.raises(InvariantError):
        check_invariant(segs(), roles, body + "\n\n**我**：沒有了，謝謝。")


def test_invariant_detects_mislabelled_turn():
    roles, _, body = _assembled()
    bad = body.replace("**我**：沒有了，謝謝。", "**面試官**：沒有了，謝謝。")
    with pytest.raises(InvariantError, match="角色"):
        check_invariant(segs(), roles, bad)


def test_invariant_rejects_unparseable_line():
    roles, _, body = _assembled()
    with pytest.raises(InvariantError):
        check_invariant(segs(), roles, body + "\n\n多出來的一行")


def test_renderer_dropping_a_turn_is_caught(monkeypatch):
    labels = parse_labels(json.dumps(good_labels()), segs())
    roles = resolve_roles(segs(), labels)
    real = transcribe.render_body

    def dropping(rendered):
        rendered[1].turns.pop()
        return real(rendered)

    monkeypatch.setattr(transcribe, "render_body", dropping)
    with pytest.raises(InvariantError):
        assemble_markdown(segs(), roles, labels.sections)


def test_multiline_segment_text_stays_one_line():
    ss = segs()
    ss[3] = Segment(3, 30.0, 39.0, "SPEAKER_01", "呃就是\n我做過 EKS。")
    labels = parse_labels(json.dumps(good_labels()), ss)
    assemble_markdown(ss, resolve_roles(ss, labels), labels.sections)


# --- coverage / label validation ---------------------------------------------------


def _bad(**over):
    with pytest.raises(LabelError) as e:
        parse_labels(json.dumps(good_labels(**over)), segs())
    return str(e.value)


def test_coverage_gap_overlap_order_range():
    sec = lambda *rs: [{"kind": "question", "title": "t", "first_seg": a, "last_seg": b} for a, b in rs]  # noqa: E731
    assert "缺漏" in _bad(sections=sec((0, 2), (4, 6)))
    assert "重疊" in _bad(sections=sec((0, 3), (3, 6)))
    assert "缺漏" in _bad(sections=sec((2, 6)))  # does not start at first id
    assert "沒有涵蓋" in _bad(sections=sec((0, 4)))
    assert "顛倒" in _bad(sections=sec((0, 3), (6, 4)))
    assert "不存在" in _bad(sections=sec((0, 3), (4, 99)))
    assert "缺漏" in _bad(sections=sec((4, 6), (0, 3)))  # out of order
    assert "空" in _bad(sections=[])


def test_missing_speaker_mapping_and_unknown_role():
    assert "沒有指定角色" in _bad(speaker_roles=[{"speaker": "SPEAKER_00", "role": "interviewer"}])
    assert "不合法" in _bad(speaker_roles=[
        {"speaker": "SPEAKER_00", "role": "boss"}, {"speaker": "SPEAKER_01", "role": "candidate"}])
    assert "不合法" in _bad(sections=[{"kind": "weird", "title": "", "first_seg": 0, "last_seg": 6}])


def test_no_candidate_rejected():
    assert "candidate" in _bad(speaker_roles=[
        {"speaker": "SPEAKER_00", "role": "interviewer"}, {"speaker": "SPEAKER_01", "role": "interviewer_B"}])


def test_bad_json():
    with pytest.raises(LabelError):
        parse_labels("not json", segs())


def test_override_changes_one_segment():
    d = good_labels(segment_overrides=[{"id": 4, "role": "interviewer"}])
    labels = parse_labels(json.dumps(d), segs())
    assert resolve_roles(segs(), labels)[4] == "interviewer"


def test_override_unknown_id_rejected():
    assert "不存在" in _bad(segment_overrides=[{"id": 99, "role": "candidate"}])


def test_too_many_overrides_rejected_with_diarization():
    ov = [{"id": i, "role": "interviewer"} for i in range(3)]  # 3/7 > 20%
    assert "20%" in _bad(segment_overrides=ov)


def test_speaker_none_requires_overrides_and_is_exempt_from_ratio():
    ss = segs([None] * 7)
    d = good_labels(speaker_roles=[])
    with pytest.raises(LabelError, match="segment_overrides"):
        parse_labels(json.dumps(d), ss)
    d["segment_overrides"] = [
        {"id": i, "role": "interviewer" if i in (0, 2, 5) else "candidate"} for i in range(7)
    ]
    labels = parse_labels(json.dumps(d), ss)  # 100% overrides, still fine
    assemble_markdown(ss, resolve_roles(ss, labels), labels.sections)


# --- LLM step: retry, limits, overrides printed ----------------------------------------


def test_retry_succeeds_on_second_call(stub_llm):
    stub_llm["queue"] = [good_labels(sections=[]), good_labels()]
    labels = transcribe.label_segments(segs(), META)
    assert len(labels.sections) == 3
    assert len(stub_llm["calls"]) == 2
    assert "sections 是空的" in stub_llm["calls"][1][1]
    assert stub_llm["calls"][0][2] is transcribe.LABEL_SCHEMA


def test_two_failures_abort(stub_llm):
    stub_llm["queue"] = [good_labels(sections=[]), good_labels(sections=[])]
    with pytest.raises(SystemExit, match="未寫入"):
        transcribe.label_segments(segs(), META)


def test_prompt_contains_numbered_segments_and_meta(stub_llm):
    stub_llm["queue"] = [good_labels()]
    transcribe.label_segments(segs(), META)
    user = stub_llm["calls"][0][1]
    assert "3 | 00:30 | SPEAKER_01 | 呃就是我做過 EKS。" in user
    assert "Acme" in user and "後端工程師" in user and "Terraform" in user


def test_over_token_limit_aborts_with_count(stub_llm, monkeypatch):
    monkeypatch.setattr(transcribe, "count_llm_tokens", lambda t: 999_999)
    with pytest.raises(SystemExit, match="999999"):
        transcribe.label_segments(segs(), META)
    assert stub_llm["calls"] == []


def test_overrides_printed(stub_llm, capsys):
    stub_llm["queue"] = [good_labels(segment_overrides=[{"id": 4, "role": "interviewer"}])]
    transcribe.label_segments(segs(), META)
    assert "segment_overrides: 1" in capsys.readouterr().out


def test_chunking_removed():
    for name in ("chunk_segments", "_build_qa_chunked", "PREV_TAIL_CHARS", "CHUNK_SEGMENTS", "CHUNK_OVERLAP"):
        assert not hasattr(transcribe, name)


# --- --swap ---------------------------------------------------------------------------------


def test_swap_flips_roles_text_unchanged():
    labels = parse_labels(json.dumps(good_labels()), segs())
    normal = resolve_roles(segs(), labels)
    swapped = resolve_roles(segs(), labels, swap=True)
    assert swapped == ["candidate" if r == "interviewer" else "interviewer" for r in normal]
    body = assemble_markdown(segs(), swapped, labels.sections)
    assert "**我**：請介紹一下經驗。" in body
    check_invariant(segs(), swapped, body)


def test_swap_only_touches_primary_interviewer():
    ss = segs(["SPEAKER_00", "SPEAKER_01", "SPEAKER_02", "SPEAKER_01", "SPEAKER_01", "SPEAKER_00", "SPEAKER_01"])
    d = good_labels()
    d["speaker_roles"].append({"speaker": "SPEAKER_02", "role": "interviewer_B"})
    labels = parse_labels(json.dumps(d), ss)
    assert resolve_roles(ss, labels, swap=True)[2] == "interviewer_B"


def test_swap_without_interviewer_errors():
    d = good_labels(speaker_roles=[
        {"speaker": "SPEAKER_00", "role": "candidate"}, {"speaker": "SPEAKER_01", "role": "candidate"}])
    labels = parse_labels(json.dumps(d), segs())
    with pytest.raises(LabelError):
        resolve_roles(segs(), labels, swap=True)


# --- --fix-asr ----------------------------------------------------------------------------------


def test_asr_fix_whole_word_ascii_and_limits(capsys):
    ss = [Segment(0, 0, 1, "A", "我用 EKS 和 EKSX，還有 圖拉風"),
          Segment(1, 1, 2, "A", "eks 小寫")]
    reps = [
        {"find": "EKS", "replace": "EKS2"},      # whole word only: EKSX untouched
        {"find": "圖拉風", "replace": "Terraform"},
        {"find": "E", "replace": "X"},            # too short
        {"find": "eks", "replace": "eks"},        # same
        {"find": "沒出現", "replace": "有"},       # not found
        {"find": "EKSX", "replace": ""},          # empty replace
    ]
    fixed, applied = apply_asr_fixes(ss, reps)
    assert fixed[0].text == "我用 EKS2 和 EKSX，還有 Terraform"
    assert fixed[1].text == "eks 小寫"            # case-sensitive
    assert [a[:2] for a in applied] == [("EKS", "EKS2"), ("圖拉風", "Terraform")]
    out = capsys.readouterr().out
    assert out.count("捨棄") == 4 and "少於 2" in out and "找不到" in out
    assert ss[0].text.startswith("我用 EKS 和")   # input untouched


def test_asr_fix_caps_count():
    ss = [Segment(0, 0, 1, "A", " ".join(f"w{i:03d}" for i in range(60)))]
    reps = [{"find": f"w{i:03d}", "replace": f"x{i:03d}"} for i in range(60)]
    _, applied = apply_asr_fixes(ss, reps)
    assert len(applied) == transcribe.ASR_MAX_REPLACEMENTS


def test_make_note_with_fix_asr_records_count_and_keeps_invariant(stub_llm):
    stub_llm["queue"] = [good_labels(), {"replacements": [{"find": "EKS", "replace": "AWS EKS"}]}]
    note = make_note(segs(), META, "talk.mp3", fix_asr=True)
    assert "asr_fixes: 1" in note
    assert "AWS EKS" in note


# --- frontmatter / output ------------------------------------------------------------------------


def test_make_note_frontmatter_and_body(stub_llm):
    stub_llm["queue"] = [good_labels()]
    note = make_note(segs(), META, "talk.mp3")
    head, body = note.split("\n---\n\n", 1)
    assert head.splitlines() == [
        "---",
        "date: 2026-01-02",
        'company: "Acme"',
        'role: "後端工程師"',
        'round: "一面"',
        'duration: "01:09"',
        'source_audio: "talk.mp3"',
    ]
    assert "asr_fixes" not in note
    assert body.startswith("### 開場")


def test_duration_over_an_hour():
    assert transcribe._fmt_duration(4983) == "1:23:03"


def test_output_path_sanitised(tmp_path):
    meta = InterviewMeta("A/B Corp: X", "SRE | 後端", "一面", date(2026, 1, 2), "jd")
    assert output_path(meta, tmp_path).name == "2026-01-02-A-B-Corp-X-SRE-後端.md"


def test_refuse_overwrite(tmp_path):
    f = tmp_path / "x.md"
    f.write_text("old", encoding="utf-8")
    with pytest.raises(SystemExit, match="不會覆寫"):
        transcribe.check_not_exists(f)
    assert f.read_text(encoding="utf-8") == "old"


# --- args / meta form ---------------------------------------------------------------------------------


def test_parse_args_new_flags(tmp_path):
    raw = tmp_path / "a.segments.json"
    raw.write_text("[]", encoding="utf-8")
    a = parse_args(["--from-raw", str(raw), "--out", str(tmp_path), "--swap", "--fix-asr"])
    assert a.out == tmp_path and a.swap and a.fix_asr
    b = parse_args(["--from-raw", str(raw)])
    assert b.out is None and not b.swap and not b.fix_asr


def test_llm_flags_rejected_with_no_llm(tmp_path, capsys):
    audio = tmp_path / "a.mp3"
    audio.write_bytes(b"")
    for flag in (["--swap"], ["--fix-asr"], ["--out", str(tmp_path)]):
        with pytest.raises(SystemExit):
            parse_args([str(audio), "--no-llm", *flag])


def test_meta_form_requires_role():
    form = "公司：Acme\n職稱：SRE\n輪次：二面\n日期：2026-03-04\n----- 以下貼上 JD -----\nsome jd\n"
    m = _parse_meta_file(form, date(2026, 1, 1))
    assert (m.company, m.role, m.round, m.date) == ("Acme", "SRE", "二面", date(2026, 3, 4))
    with pytest.raises(SystemExit, match="職稱"):
        _parse_meta_file(form.replace("職稱：SRE\n", "職稱：\n"), date(2026, 1, 1))
