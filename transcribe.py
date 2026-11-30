"""Transcribe an interview recording and turn it into a speaker-labelled Q&A script.

Pipeline: WhisperX (GPU: transcribe -> align -> pyannote diarization)
-> output/raw/<stem>.segments.json (+ .txt view) -> Gemini labels -> Q&A .md (code-assembled).

    uv run transcribe.py records/foo.mp3                    # STT + Q&A (asks for JD)
    uv run transcribe.py records/foo.mp3 --no-llm --speakers 2   # STT only
    uv run transcribe.py --from-raw output/raw/foo.segments.json # LLM step only

Forces GPU execution on the RTX 4070 (device="cuda", compute_type="float16",
model="large-v3").
"""

import argparse
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime
from pathlib import Path

OUTPUT_DIR = Path("output")
RAW_DIR = OUTPUT_DIR / "raw"
CLEANED_DIR = OUTPUT_DIR / "cleaned"
PROMPTS_DIR = Path(__file__).parent / "prompts"
SEGMENTS_SUFFIX = ".segments.json"
MODEL_SIZE = "large-v3"
LANGUAGE = "zh"
INITIAL_PROMPT = "以下是繁體中文的對話逐字稿，包含常見的標點符號。"
# 16 peaked at ~11.8 of 12 GB on the 4070 with an 83 min recording; 8 leaves
# headroom. Override via env (lower on OOM, higher if VRAM is free).
BATCH_SIZE = int(os.environ.get("WHISPERX_BATCH_SIZE", 8))
# Speaker runs shorter than this, sandwiched by the same other speaker, are
# treated as alignment jitter and merged back (see split_by_speaker).
MIN_TURN_SECONDS = 0.5
# whisperx 3.8.6's DiarizationPipeline default; passed explicitly so the
# preflight access check and the actual load use the same repo.
DEFAULT_DIARIZE_MODEL = "pyannote/speaker-diarization-community-1"
# Gated sub-models a pipeline loads, so the preflight catches them too.
# pyannote-audio 4's SpeakerDiarization defaults its PLDA to community-1 and
# the 3.1 config doesn't override it, so community-1 is needed in every case.
DIARIZE_EXTRA_REPOS = {"pyannote/speaker-diarization-3.1": ("pyannote/segmentation-3.0",)}

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
# Step B (advice) uses a stronger model. Unverified from CI: override with
# GEMINI_ADVICE_MODEL if the API rejects this ID.
DEFAULT_ADVICE_MODEL = "gemini-3.8-pro"
DEFAULT_ADVICE_THINKING = "high"
# Step A is label-only (small JSON out), so only the *input* size matters. There
# is no chunking: over this limit we abort with the token count.
MAX_SINGLE_PASS_TOKENS = int(os.environ.get("MAX_SINGLE_PASS_TOKENS", 200_000))

JD_MARKER = "----- 以下貼上 JD -----"

# Legacy raw line: '[00007.00 --> 00009.00] text'.
SEGMENT_RE = re.compile(r"^\[(\d+(?:\.\d+)?) --> (\d+(?:\.\d+)?)\] (.*)$")
# Human-readable view line with a speaker: '[00007.00 --> 00009.00] SPEAKER_00: text'.
VIEW_SPEAKER_RE = re.compile(r"^\[\d+(?:\.\d+)? --> \d+(?:\.\d+)?\] SPEAKER_\w+: ")


@dataclass
class InterviewMeta:
    company: str
    role: str
    round: str
    date: date
    jd: str


@dataclass
class Segment:
    id: int
    start: float
    end: float
    speaker: str | None
    text: str


def _positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("必須是 >= 1 的整數")
    return n


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("audio", nargs="?", type=Path, help="錄音檔路徑")
    parser.add_argument("--no-llm", action="store_true", help="只做 STT，不呼叫 LLM、不問任何輸入")
    parser.add_argument(
        "--from-raw", type=Path, metavar="PATH",
        help=f"跳過 STT，直接用既有逐字稿（{SEGMENTS_SUFFIX}，或舊版 [start --> end] .txt）",
    )
    parser.add_argument(
        "--out", type=Path, metavar="DIR",
        help=f"問答稿輸出資料夾（預設 {CLEANED_DIR}；可指到 Obsidian vault 的 Interviews/）",
    )
    parser.add_argument(
        "--swap", action="store_true",
        help="LLM 判斷完角色後，把 candidate 與 interviewer 對調（只換這兩個角色）",
    )
    parser.add_argument(
        "--fix-asr", action="store_true",
        help="額外呼叫一次 LLM 建議術語修正（find/replace 清單，由程式套用）",
    )
    parser.add_argument("--date", type=date.fromisoformat, metavar="YYYY-MM-DD", help="面試日期")
    parser.add_argument(
        "--advise", action="store_true",
        help="問答稿寫完後接著跑 Step B，產生面試建議筆記（用同一份 JD；失敗時問答稿仍保留）",
    )
    parser.add_argument(
        "--speakers", type=_positive_int, metavar="N",
        help="說話者人數（預設由 pyannote 自行判斷）",
    )
    parser.add_argument("--no-diarize", action="store_true", help="不做說話者分離（不需要 HF_TOKEN）")
    parser.add_argument(
        "--diarize-model", metavar="HF_REPO",
        help="pyannote 模型（預設用 whisperx 的預設值；例：pyannote/speaker-diarization-3.1）",
    )
    args = parser.parse_args(argv)

    if args.no_llm and (args.out or args.swap or args.fix_asr):
        parser.error("--out / --swap / --fix-asr 屬於 LLM 步驟，不能搭配 --no-llm")
    if args.advise and args.no_llm:
        parser.error("--advise 屬於 LLM 步驟，不能搭配 --no-llm")
    if args.from_raw and args.no_llm:
        parser.error("--no-llm 與 --from-raw 不能同時使用（兩者都沒有事可做）")
    if args.from_raw and args.audio:
        parser.error("--from-raw 不需要 audio 參數")
    if args.from_raw and (args.speakers or args.no_diarize or args.diarize_model):
        parser.error("--from-raw 會跳過 STT，不能搭配 --speakers / --no-diarize / --diarize-model")
    if args.no_diarize and (args.speakers or args.diarize_model):
        parser.error("--no-diarize 不能搭配 --speakers / --diarize-model")
    if not args.from_raw and not args.audio:
        parser.error("請提供錄音檔路徑，或用 --from-raw 指定既有逐字稿")
    if args.audio and not args.audio.is_file():
        parser.error(f"找不到錄音檔: {args.audio}")
    if args.from_raw and not args.from_raw.is_file():
        parser.error(f"找不到逐字稿: {args.from_raw}")
    return args


# --- GPU / CUDA -------------------------------------------------------------


def _nvidia_lib_dir(package: str) -> str | None:
    spec = importlib.util.find_spec(f"{package}.lib")
    if spec is None or not spec.submodule_search_locations:
        return None
    return list(spec.submodule_search_locations)[0]


def configure_cuda_library_path() -> None:
    """Point the dynamic loader at the pip-installed cuBLAS/cuDNN .so files.

    No system CUDA toolkit is installed in this WSL2 environment, so
    ctranslate2 (faster-whisper's backend, used by WhisperX) must load the
    CUDA runtime libraries shipped inside the nvidia-cublas-cu12 /
    nvidia-cudnn-cu12 wheels instead. Those wheels are now pulled in by torch
    (exact pins), so torch and ctranslate2 share one copy. glibc's dynamic
    loader only reads LD_LIBRARY_PATH when
    a process starts, so setting os.environ from inside the already-running
    interpreter has no effect on later dlopen() calls. We re-exec this same
    script once with the corrected environment to work around that.
    """
    if os.environ.get("_CUDA_LIBS_CONFIGURED") == "1":
        return
    lib_dirs = [
        d
        for d in (_nvidia_lib_dir("nvidia.cublas"), _nvidia_lib_dir("nvidia.cudnn"))
        if d
    ]
    if not lib_dirs:
        return
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    os.environ["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([existing] if existing else []))
    os.environ["_CUDA_LIBS_CONFIGURED"] = "1"
    os.execv(sys.executable, [sys.executable] + sys.argv)


def check_gpu_environment() -> None:
    print("=== GPU / CUDA 環境檢查 ===")

    nvidia_smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    if nvidia_smi.returncode != 0:
        sys.exit(
            "找不到可用的 GPU（nvidia-smi 執行失敗）。\n"
            "請確認：\n"
            "  1. Windows 端已安裝支援 WSL2 的 NVIDIA 顯示卡驅動程式\n"
            "  2. 這是 WSL2（非 WSL1），執行 `wsl.exe -l -v` 確認版本\n"
            "之後重新開啟 WSL2 再試一次。"
        )
    print(f"GPU: {nvidia_smi.stdout.strip()}")

    missing = [
        pkg for pkg in ("nvidia.cublas.lib", "nvidia.cudnn.lib")
        if importlib.util.find_spec(pkg) is None
    ]
    if missing:
        sys.exit(
            "缺少 CUDA 執行所需的函式庫: "
            + ", ".join(missing)
            + "\n這些由 torch 帶入，請執行: uv sync"
        )
    print("cuBLAS / cuDNN (pip 套件) 可用。")
    print()


# --- STT --------------------------------------------------------------------


def check_diarize_access(model_name: str, token: str) -> None:
    """Fail fast on gated-model 401/403 before spending an hour on STT.

    Network errors only warn: the models may already be in the local cache.
    """
    from huggingface_hub import auth_check
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

    repos = dict.fromkeys(
        (model_name, *DIARIZE_EXTRA_REPOS.get(model_name, ()), DEFAULT_DIARIZE_MODEL)
    )
    for repo in repos:
        try:
            auth_check(repo, token=token)
        except GatedRepoError:
            sys.exit(
                f"HF_TOKEN 沒有 {repo} 的存取權（gated model）。\n"
                f"請登入 Hugging Face 後到 https://huggingface.co/{repo} 同意使用條款，再重跑。"
            )
        except RepositoryNotFoundError:
            sys.exit(f"找不到 {repo}，或 HF_TOKEN 無效。請檢查 --diarize-model 與 HF_TOKEN。")
        except (HfHubHTTPError, OSError) as e:
            print(f"警告：無法確認 {repo} 的存取權（{type(e).__name__}），若模型已快取則可繼續。")


@contextmanager
def stage(name: str):
    """Print wall time for one pipeline stage."""
    print(f"[{name}] 開始...")
    t0 = time.perf_counter()
    yield
    print(f"[{name}] 完成，耗時 {time.perf_counter() - t0:.1f} 秒")


def _free_gpu() -> None:
    """Call after `del`-ing the last reference to a model, before the next stage."""
    import gc

    import torch

    gc.collect()
    torch.cuda.empty_cache()


def _speaker_kwargs(speakers: int | None) -> dict[str, int]:
    if speakers is None:
        return {}
    return {"min_speakers": speakers, "max_speakers": speakers}


def run_whisperx(
    audio_path: Path,
    speakers: int | None = None,
    diarize: bool = True,
    diarize_model: str | None = None,
) -> list[Segment]:
    """Transcribe, align and (optionally) diarize one file on the GPU."""
    import whisperx
    from faster_whisper.audio import decode_audio
    from opencc import OpenCC

    device = "cuda"

    with stage("load"):
        # whisperx.load_audio shells out to the ffmpeg CLI; PyAV (bundled
        # ffmpeg, via faster-whisper) gives the same 16 kHz float32 mono array
        # without a system package.
        audio = decode_audio(str(audio_path), sampling_rate=16000)
        print(f"音訊長度 {len(audio) / 16000 / 60:.1f} 分鐘")
        print(f"載入模型 {MODEL_SIZE}（device={device}, compute_type=float16, batch_size={BATCH_SIZE}）")
        model = whisperx.load_model(
            MODEL_SIZE,
            device,
            compute_type="float16",
            language=LANGUAGE,
            asr_options={"initial_prompt": INITIAL_PROMPT},
        )

    with stage("transcribe"):
        result = model.transcribe(audio, batch_size=BATCH_SIZE, language=LANGUAGE)
        del model
        _free_gpu()

    with stage("align"):
        align_model, align_meta = whisperx.load_align_model(language_code=LANGUAGE, device=device)
        result = whisperx.align(
            result["segments"], align_model, align_meta, audio, device,
            return_char_alignments=False,
        )
        del align_model
        _free_gpu()

    if diarize:
        from whisperx.diarize import DiarizationPipeline

        with stage("diarize"):
            pipeline = DiarizationPipeline(
                model_name=diarize_model or DEFAULT_DIARIZE_MODEL,
                token=os.environ["HF_TOKEN"],
                device=device,
            )
            diarize_df = pipeline(audio, **_speaker_kwargs(speakers))
            result = whisperx.assign_word_speakers(diarize_df, result, fill_nearest=True)
            del pipeline
            _free_gpu()

    raw_segments = split_by_speaker(result["segments"]) if diarize else result["segments"]
    if diarize:
        print(f"依說話者切分：{len(result['segments'])} 段 → {len(raw_segments)} 段")
    return build_segments(raw_segments, OpenCC("s2twp"))


def _join_chars(chars: list[str]) -> str:
    """Join zh 'words' (single characters), keeping a space between Latin words."""
    out = ""
    for c in chars:
        if out and out[-1].isascii() and out[-1].isalnum() and c[:1].isascii() and c[:1].isalnum():
            out += " "
        out += c
    return out


def _run_duration(words: list[dict]) -> float:
    starts = [w["start"] for w in words if w.get("start") is not None]
    ends = [w["end"] for w in words if w.get("end") is not None]
    return max(ends) - min(starts) if starts and ends else 0.0


def split_by_speaker(raw_segments: list[dict], min_turn: float = MIN_TURN_SECONDS) -> list[dict]:
    """Split aligned WhisperX segments wherever the word-level speaker changes.

    assign_word_speakers labels a whole segment by majority overlap, so a
    ~20 s segment spanning a question and the start of the answer gets one
    label. Every word (a single character for zh) carries its own speaker, so
    we cut on those instead. Words without a speaker (unalignable characters)
    inherit the current run's speaker. A run shorter than `min_turn` seconds
    sandwiched between two runs of the same other speaker is alignment jitter
    and is merged back (A-B-A -> A).
    """
    out: list[dict] = []
    for seg in raw_segments:
        words = [w for w in seg.get("words") or [] if (w.get("word") or "").strip()]
        if not words:
            out.append({k: seg.get(k) for k in ("start", "end", "text", "speaker")})
            continue

        fallback = next((w["speaker"] for w in words if w.get("speaker")), seg.get("speaker"))
        runs: list[tuple[str | None, list[dict]]] = []
        current = fallback
        for w in words:
            current = w.get("speaker") or current
            if runs and runs[-1][0] == current:
                runs[-1][1].append(w)
            else:
                runs.append((current, [w]))

        i = 1
        while i < len(runs) - 1:
            prev, mid, nxt = runs[i - 1], runs[i], runs[i + 1]
            if prev[0] == nxt[0] != mid[0] and _run_duration(mid[1]) < min_turn:
                runs[i - 1 : i + 2] = [(prev[0], prev[1] + mid[1] + nxt[1])]
                i = max(i - 1, 1)
            else:
                i += 1

        for speaker, run in runs:
            starts = [w["start"] for w in run if w.get("start") is not None]
            ends = [w["end"] for w in run if w.get("end") is not None]
            out.append(
                {
                    "start": min(starts) if starts else None,
                    "end": max(ends) if ends else None,
                    "text": _join_chars([w["word"].strip() for w in run]),
                    "speaker": speaker,
                }
            )
    return out


def build_segments(raw_segments: list[dict], converter) -> list[Segment]:
    """WhisperX segment dicts -> numbered Segments in Traditional Chinese.

    Empty text is dropped. A missing start falls back to the previous end
    (0.0 at the beginning); a missing end falls back to start. No text is
    ever dropped for lack of a timestamp.
    """
    segments: list[Segment] = []
    prev_end = 0.0
    for raw in raw_segments:
        text = converter.convert((raw.get("text") or "").strip())
        if not text:
            continue
        start = raw.get("start")
        start = prev_end if start is None else float(start)
        end = raw.get("end")
        end = start if end is None else float(end)
        segments.append(
            Segment(
                id=len(segments),
                start=round(start, 2),
                end=round(end, 2),
                speaker=raw.get("speaker"),
                text=text,
            )
        )
        prev_end = end
    return segments


def _raw_stem(path: Path) -> str:
    """'foo.segments.json' -> 'foo'; anything else -> path.stem."""
    if path.name.endswith(SEGMENTS_SUFFIX):
        return path.name[: -len(SEGMENTS_SUFFIX)]
    return path.stem


def _atomic_write(path: Path, content: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def segments_view(segments: list[Segment]) -> str:
    """Human-readable view. Never parsed back; the JSON is canonical."""
    lines = []
    for s in segments:
        who = f"{s.speaker}: " if s.speaker else ""
        lines.append(f"[{s.start:08.2f} --> {s.end:08.2f}] {who}{s.text}")
    return "\n".join(lines) + ("\n" if lines else "")


def write_segments(segments: list[Segment], stem: str) -> tuple[Path, Path]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RAW_DIR / f"{stem}{SEGMENTS_SUFFIX}"
    txt_path = RAW_DIR / f"{stem}.txt"
    payload = json.dumps([asdict(s) for s in segments], ensure_ascii=False, indent=2)
    _atomic_write(json_path, payload + "\n")
    _atomic_write(txt_path, segments_view(segments))
    return json_path, txt_path


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _load_segments_json(path: Path) -> list[Segment]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        sys.exit(f"{path} 不是合法的 JSON: {e}")
    if not isinstance(data, list):
        sys.exit(f"{path} 格式錯誤：最外層必須是 list。")

    segments = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            sys.exit(f"{path} 第 {i} 筆格式錯誤：必須是 object。")
        missing = [k for k in ("id", "start", "end", "speaker", "text") if k not in item]
        if missing:
            sys.exit(f"{path} 第 {i} 筆缺少欄位: {', '.join(missing)}")
        if not (
            isinstance(item["id"], int) and not isinstance(item["id"], bool)
            and _is_number(item["start"])
            and _is_number(item["end"])
            and (item["speaker"] is None or isinstance(item["speaker"], str))
            and isinstance(item["text"], str)
        ):
            sys.exit(f"{path} 第 {i} 筆欄位型別錯誤（id:int, start/end:number, speaker:str|null, text:str）")
        segments.append(
            Segment(item["id"], float(item["start"]), float(item["end"]), item["speaker"], item["text"])
        )
    return segments


def _load_segments_legacy_txt(path: Path) -> list[Segment]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if any(VIEW_SPEAKER_RE.match(line) for line in lines):
        json_path = path.with_name(f"{path.stem}{SEGMENTS_SUFFIX}")
        sys.exit(
            f"{path} 是帶說話者的檢視用 .txt，不能當輸入。請改用 --from-raw {json_path}"
        )
    segments = []
    for line in lines:
        m = SEGMENT_RE.match(line)
        if m:
            segments.append(
                Segment(len(segments), float(m.group(1)), float(m.group(2)), None, m.group(3))
            )
    return segments


def load_segments(path: Path) -> list[Segment]:
    if path.name.endswith(".json"):
        return _load_segments_json(path)
    if path.suffix == ".txt":
        return _load_segments_legacy_txt(path)
    sys.exit(f"不支援的逐字稿格式: {path}（需為 {SEGMENTS_SUFFIX} 或舊版 .txt）")


# --- Interactive input ------------------------------------------------------


def prompt_meta(
    default_date: date, company: str = "", role: str = "", round_: str = "一面"
) -> InterviewMeta:
    """Press Enter, then fill company/round/date and paste the JD in $EDITOR.

    company/role/round_ prefill the form (Step B pre-fills them from the Q&A note).
    """
    editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or next(
        (e for e in ("nano", "vim", "vi") if shutil.which(e)), None
    )
    if editor is None:
        sys.exit("找不到文字編輯器，請設定 EDITOR 環境變數（例如 export EDITOR=nano）。")

    with tempfile.NamedTemporaryFile(
        "w", suffix=".md", prefix="jd_", delete=False, encoding="utf-8"
    ) as f:
        f.write(
            "# 填寫公司、職稱、輪次、日期，並把 JD 貼在分隔線之後；存檔並關閉編輯器即可繼續。\n"
            f"公司：{company}\n"
            f"職稱：{role}\n"
            f"輪次：{round_}\n"
            f"日期：{default_date.isoformat()}\n"
            f"{JD_MARKER}\n"
        )
        tmp_path = Path(f.name)
    try:
        input(f"按 Enter 以 {editor} 開啟編輯畫面（填公司、職稱、輪次、日期並貼上 JD）...")
        result = subprocess.run([*shlex.split(editor), str(tmp_path)])
        if result.returncode != 0:
            sys.exit(f"編輯器異常結束（exit {result.returncode}），已中止。")
        content = tmp_path.read_text(encoding="utf-8")
    finally:
        tmp_path.unlink(missing_ok=True)

    return _parse_meta_file(content, default_date)


def _parse_meta_file(content: str, default_date: date) -> InterviewMeta:
    head, _, jd = content.partition(JD_MARKER)
    fields = {}
    for line in head.splitlines():
        key, sep, value = line.replace("：", ":", 1).partition(":")
        if sep and not line.lstrip().startswith("#"):
            fields[key.strip()] = value.strip()

    company = fields.get("公司", "")
    if not company:
        sys.exit("公司不能為空，已中止。")
    try:
        interview_date = date.fromisoformat(fields["日期"]) if fields.get("日期") else default_date
    except ValueError:
        sys.exit(f"日期格式需為 YYYY-MM-DD: {fields['日期']}")
    role = fields.get("職稱", "")
    if not role:
        sys.exit("職稱不能為空，已中止。")
    jd = jd.strip()
    if not jd:
        sys.exit("JD 是空的，已中止。")

    print(f"已收到：{company} {role} {fields.get('輪次') or '一面'} {interview_date}；"
          f"JD {len(jd.splitlines())} 行，最後一行：{jd.splitlines()[-1][:40]}")
    return InterviewMeta(company, role, fields.get("輪次") or "一面", interview_date, jd)


# --- LLM --------------------------------------------------------------------


@dataclass
class LlmResult:
    text: str
    truncated: bool


_client = None
_models_reported: set[str] = set()


def _gemini_model() -> str:
    return os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)


def _get_client():
    global _client
    if _client is None:
        from google import genai

        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return _client


def call_llm(
    system: str, user: str, thinking_level: str, schema=None, model: str | None = None
) -> LlmResult:
    """The only place that touches the Gemini SDK. model=None means Step A's model."""
    from google.genai import types

    # No temperature/top_p/top_k/candidate_count: gemini-3.8-flash rejects them.
    config = types.GenerateContentConfig(
        system_instruction=system,
        thinking_config=types.ThinkingConfig(thinking_level=thinking_level.upper()),
    )
    if schema is not None:
        config.response_mime_type = "application/json"
        config.response_schema = schema

    response = _get_client().models.generate_content(
        model=model or _gemini_model(), contents=user, config=config
    )
    reported = response.model_version or model or _gemini_model()
    if reported not in _models_reported:
        print(f"實際回應模型: {reported}")
        _models_reported.add(reported)

    candidate = response.candidates[0] if response.candidates else None
    truncated = candidate is not None and candidate.finish_reason == types.FinishReason.MAX_TOKENS
    return LlmResult(text=response.text or "", truncated=truncated)


def count_llm_tokens(text: str, model: str | None = None) -> int:
    return (
        _get_client().models.count_tokens(model=model or _gemini_model(), contents=text).total_tokens
    )


# --- Step A: label-only Q&A assembly ------------------------------------------
# Gemini only labels (speaker roles + section ranges as JSON). The markdown is
# assembled here from the original Segment.text, so the candidate's words are
# verbatim by construction; check_invariant() verifies it on the rendered body.

CANDIDATE = "candidate"
PRIMARY_INTERVIEWER = "interviewer"
SECTION_KINDS = ("opening", "question", "closing")
ROLE_RE = re.compile(r"^(candidate|interviewer(_[A-Z])?)$")
TURN_RE = re.compile(r"^\*\*(.+?)\*\*：(.*)$")
# Above this share of overridden segments (with diarization present) the
# speaker mapping is wrong and the model is patching around it.
OVERRIDE_MAX_RATIO = 0.2
ASR_MAX_REPLACEMENTS = 50
ASR_MAX_LEN = 40
UNSAFE_FILENAME_RE = re.compile(r'[\\/:*?"<>|\s]+')


class LabelError(ValueError):
    """The LLM's labels are unusable (bad JSON, gaps in coverage, ...)."""


class InvariantError(RuntimeError):
    """The rendered note does not contain exactly the input text."""


@dataclass
class Section:
    kind: str
    title: str
    first_seg: int
    last_seg: int


@dataclass
class Labels:
    speaker_roles: dict[str, str]
    overrides: dict[int, str]
    sections: list[Section]


@dataclass
class RenderedSection:
    section: Section
    start: float
    turns: list[tuple[str, str]]  # (role, text)


def _obj_array(**props: dict) -> dict:
    return {
        "type": "ARRAY",
        "items": {"type": "OBJECT", "properties": props, "required": list(props)},
    }


_STR = {"type": "STRING"}
_INT = {"type": "INTEGER"}
LABEL_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "speaker_roles": _obj_array(speaker=_STR, role=_STR),
        "segment_overrides": _obj_array(id=_INT, role=_STR),
        "sections": _obj_array(
            kind={"type": "STRING", "enum": list(SECTION_KINDS)},
            title=_STR, first_seg=_INT, last_seg=_INT,
        ),
    },
    "required": ["speaker_roles", "sections"],
}
ASR_SCHEMA = {
    "type": "OBJECT",
    "properties": {"replacements": _obj_array(find=_STR, replace=_STR)},
    "required": ["replacements"],
}


def _fmt_ts(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def _fmt_duration(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _one_line(text: str) -> str:
    return re.sub(r"\s*[\r\n]+\s*", " ", text).strip()


def segments_to_lines(segments: list[Segment]) -> list[str]:
    """Segments -> 'id | mm:ss | SPEAKER_00 | text' lines for the labelling call."""
    return [
        f"{s.id} | {_fmt_ts(s.start)} | {s.speaker or '(無)'} | {_one_line(s.text)}"
        for s in segments
    ]


def _user_prompt(meta: InterviewMeta, segments: list[Segment]) -> str:
    has_speakers = any(s.speaker for s in segments)
    note = (
        "" if has_speakers
        else "\n注意：這份逐字稿沒有說話者標註（speaker 為 (無)），請用 segment_overrides 逐段指定角色。"
    )
    return (
        f"公司：{meta.company}\n職稱：{meta.role}\n輪次：{meta.round}\n\n"
        f"<jd>\n{meta.jd}\n</jd>\n\n"
        f"逐字稿格式：id | 時間 | 說話者 | 文字{note}\n"
        "<segments>\n" + "\n".join(segments_to_lines(segments)) + "\n</segments>"
    )


def _items(data: dict, key: str, required: bool) -> list[dict]:
    value = data.get(key)
    if value is None and not required:
        return []
    if not isinstance(value, list) or not all(isinstance(i, dict) for i in value):
        raise LabelError(f"{key} 必須是 object 的 list")
    return value


def _valid_role(role) -> bool:
    return isinstance(role, str) and ROLE_RE.match(role) is not None


def parse_labels(text: str, segments: list[Segment]) -> Labels:
    """Parse and validate the LLM's JSON. Raises LabelError on any problem."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise LabelError(f"回應不是合法 JSON: {e}") from e
    if not isinstance(data, dict):
        raise LabelError("回應最外層必須是 object")

    index = {s.id: i for i, s in enumerate(segments)}
    speakers = {s.speaker for s in segments if s.speaker}

    roles: dict[str, str] = {}
    for item in _items(data, "speaker_roles", required=False):
        if not isinstance(item.get("speaker"), str) or not _valid_role(item.get("role")):
            raise LabelError(f"speaker_roles 項目不合法: {item}")
        roles[item["speaker"]] = item["role"]
    unmapped = sorted(speakers - roles.keys())
    if unmapped:
        raise LabelError(f"這些說話者沒有指定角色: {', '.join(unmapped)}")

    overrides: dict[int, str] = {}
    for item in _items(data, "segment_overrides", required=False):
        sid = item.get("id")
        if not isinstance(sid, int) or isinstance(sid, bool) or sid not in index:
            raise LabelError(f"segment_overrides 的 id 不存在: {sid}")
        if not _valid_role(item.get("role")):
            raise LabelError(f"segment_overrides 的角色不合法: {item}")
        overrides[sid] = item["role"]
    missing = [s.id for s in segments if s.speaker is None and s.id not in overrides]
    if missing:
        raise LabelError(f"沒有說話者的段落必須用 segment_overrides 指定角色，缺: {missing[:10]}")
    if speakers and len(overrides) > OVERRIDE_MAX_RATIO * len(segments):
        raise LabelError(
            f"segment_overrides 佔 {len(overrides)}/{len(segments)} 段，超過 "
            f"{OVERRIDE_MAX_RATIO:.0%}；說話者對應很可能是錯的，請重新判斷 speaker_roles"
        )

    sections: list[Section] = []
    for item in _items(data, "sections", required=True):
        ok = (
            item.get("kind") in SECTION_KINDS
            and isinstance(item.get("title"), str)
            and all(
                isinstance(item.get(k), int) and not isinstance(item.get(k), bool)
                for k in ("first_seg", "last_seg")
            )
        )
        if not ok:
            raise LabelError(f"sections 項目不合法: {item}")
        sections.append(Section(item["kind"], item["title"], item["first_seg"], item["last_seg"]))
    _validate_coverage(sections, segments, index)

    if CANDIDATE not in {overrides.get(s.id) or roles.get(s.speaker) for s in segments}:
        raise LabelError("沒有任何段落被判定為 candidate")
    return Labels(roles, overrides, sections)


def _validate_coverage(sections: list[Section], segments: list[Segment], index: dict[int, int]) -> None:
    """Sections must tile the segments: in order, no gaps, no overlaps."""
    if not sections:
        raise LabelError("sections 是空的")
    expected = 0
    for sec in sections:
        for sid in (sec.first_seg, sec.last_seg):
            if sid not in index:
                raise LabelError(f"section 的段落 id 不存在: {sid}")
        a, b = index[sec.first_seg], index[sec.last_seg]
        if b < a:
            raise LabelError(f"section {sec.first_seg}–{sec.last_seg} 範圍顛倒")
        if a != expected:
            kind = "重疊" if a < expected else "缺漏"
            raise LabelError(
                f"section 範圍{kind}：預期從 id {segments[expected].id if expected < len(segments) else '（結尾）'} 開始，"
                f"實際從 {sec.first_seg} 開始"
            )
        expected = b + 1
    if expected != len(segments):
        raise LabelError(f"sections 沒有涵蓋到最後一段（最後涵蓋到 id {segments[expected - 1].id}）")


def label_segments(segments: list[Segment], meta: InterviewMeta) -> Labels:
    """One label-only LLM call (plus one retry that shows the validation error)."""
    if not segments:
        sys.exit("逐字稿中沒有可用的段落。")
    system = (PROMPTS_DIR / "qa_transcript.md").read_text(encoding="utf-8")
    user = _user_prompt(meta, segments)
    tokens = count_llm_tokens(system + user)
    print(f"Step A 輸入約 {tokens} tokens（上限 {MAX_SINGLE_PASS_TOKENS}）")
    if tokens > MAX_SINGLE_PASS_TOKENS:
        sys.exit(
            f"逐字稿太長：約 {tokens} tokens，超過單次上限 {MAX_SINGLE_PASS_TOKENS}。"
            "已中止（不分批）；若確定模型吃得下，可調高環境變數 MAX_SINGLE_PASS_TOKENS。"
        )

    error = None
    for attempt in (1, 2):
        prompt = user if error is None else (
            f"{user}\n\n你上一次的輸出無法使用：{error}\n請修正後重新輸出完整的 JSON。"
        )
        result = call_llm(system, prompt, thinking_level="medium", schema=LABEL_SCHEMA)
        if result.truncated:
            sys.exit("LLM 輸出被截斷，已中止。")
        try:
            labels = parse_labels(result.text, segments)
            break
        except LabelError as e:
            error = str(e)
            print(f"標註驗證失敗（第 {attempt} 次）: {error}")
    else:
        sys.exit(f"標註兩次都驗證失敗，已中止且未寫入任何檔案。最後的錯誤: {error}")

    if labels.overrides:
        print(f"segment_overrides: {len(labels.overrides)} 段（id: {sorted(labels.overrides)}）")
    return labels


def resolve_roles(segments: list[Segment], labels: Labels, swap: bool = False) -> list[str]:
    """Effective role per segment. --swap flips candidate <-> primary interviewer only."""
    roles = [
        labels.overrides.get(s.id) or labels.speaker_roles[s.speaker]
        for s in segments
    ]
    if swap:
        flip = {CANDIDATE: PRIMARY_INTERVIEWER, PRIMARY_INTERVIEWER: CANDIDATE}
        roles = [flip.get(r, r) for r in roles]
        if CANDIDATE not in roles:
            raise LabelError("--swap 之後沒有任何 candidate 段落（沒有 interviewer 可交換）")
    return roles


def role_label(role: str) -> str:
    if role == CANDIDATE:
        return "我"
    return "面試官" + (role[-1] if "_" in role else "")


def _join_texts(parts: list[str]) -> str:
    out = ""
    for p in parts:
        p = _one_line(p)
        if out and p and out[-1].isascii() and out[-1].isalnum() and p[0].isascii() and p[0].isalnum():
            out += " "
        out += p
    return out


def assemble_sections(
    segments: list[Segment], roles: list[str], sections: list[Section]
) -> list[RenderedSection]:
    index = {s.id: i for i, s in enumerate(segments)}
    rendered = []
    for sec in sections:
        a, b = index[sec.first_seg], index[sec.last_seg]
        groups: list[tuple[str, list[str]]] = []
        for i in range(a, b + 1):
            if groups and groups[-1][0] == roles[i]:
                groups[-1][1].append(segments[i].text)
            else:
                groups.append((roles[i], [segments[i].text]))
        rendered.append(
            RenderedSection(sec, segments[a].start, [(r, _join_texts(t)) for r, t in groups])
        )
    return rendered


def _clean_title(title: str) -> str:
    return re.sub(r"\s+", " ", title.replace("`", "'")).strip() or "（未命名）"


def render_body(rendered: list[RenderedSection]) -> str:
    blocks = []
    q = 0
    for rs in rendered:
        kind = rs.section.kind
        if kind == "opening":
            heading = "### 開場"
        elif kind == "closing":
            heading = "### 結尾"
        else:
            q += 1
            heading = f"### Q{q} {_clean_title(rs.section.title)} `t={_fmt_ts(rs.start)}`"
        lines = [heading] + [f"**{role_label(r)}**：{t}" for r, t in rs.turns]
        blocks.append("\n\n".join(lines))
    return "\n\n".join(blocks)


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


def check_invariant(segments: list[Segment], roles: list[str], body: str) -> None:
    """Parse the rendered markdown back and require it to equal the input text.

    Drops '### ' headings, strips each '**label**：' prefix, ignores whitespace.
    Compared both as one stream (order) and per role (a mislabelled turn can't hide).
    """
    parsed: list[tuple[str, str]] = []
    for line in body.splitlines():
        if not line.strip() or line.startswith("### "):
            continue
        m = TURN_RE.match(line)
        if not m:
            raise InvariantError(f"無法解析的輸出行: {line[:40]!r}")
        parsed.append((m.group(1), m.group(2)))

    want = _squash("".join(s.text for s in segments))
    got = _squash("".join(t for _, t in parsed))
    if want != got:
        raise InvariantError(f"輸出文字與輸入不一致（輸入 {len(want)} 字、輸出 {len(got)} 字）")

    want_by: dict[str, str] = {}
    for s, r in zip(segments, roles):
        want_by[role_label(r)] = want_by.get(role_label(r), "") + _squash(s.text)
    got_by: dict[str, str] = {}
    for label, t in parsed:
        got_by[label] = got_by.get(label, "") + _squash(t)
    if want_by != got_by:
        bad = sorted(k for k in want_by.keys() | got_by.keys() if want_by.get(k) != got_by.get(k))
        raise InvariantError(f"各角色的文字與輸入不一致: {', '.join(bad)}")


def assemble_markdown(segments: list[Segment], roles: list[str], sections: list[Section]) -> str:
    body = render_body(assemble_sections(segments, roles, sections))
    check_invariant(segments, roles, body)
    return body


# --- optional: --fix-asr --------------------------------------------------------


def suggest_asr_fixes(segments: list[Segment], meta: InterviewMeta) -> list[dict]:
    system = (PROMPTS_DIR / "asr_fix.md").read_text(encoding="utf-8")
    user = (
        f"<jd>\n{meta.jd}\n</jd>\n\n<transcript>\n"
        + "\n".join(_one_line(s.text) for s in segments)
        + "\n</transcript>"
    )
    result = call_llm(system, user, thinking_level="medium", schema=ASR_SCHEMA)
    if result.truncated:
        sys.exit("--fix-asr 的 LLM 輸出被截斷，已中止。")
    try:
        data = json.loads(result.text)
        items = data["replacements"]
        if not isinstance(items, list):
            raise TypeError
    except (json.JSONDecodeError, KeyError, TypeError):
        sys.exit("--fix-asr 的回應格式錯誤，已中止。")
    return [i for i in items if isinstance(i, dict)]


def _find_pattern(find: str) -> re.Pattern:
    if find.isascii():  # whole word only, case-sensitive: 'EKS' must not hit 'EKSX'
        return re.compile(r"(?<!\w)" + re.escape(find) + r"(?!\w)", re.ASCII)
    return re.compile(re.escape(find))


def apply_asr_fixes(
    segments: list[Segment], replacements: list[dict]
) -> tuple[list[Segment], list[tuple[str, str, int]]]:
    """Apply vetted find/replace pairs to segment text. Returns (segments, applied)."""
    applied: list[tuple[str, str, int]] = []
    texts = [s.text for s in segments]
    seen: set[str] = set()
    for item in replacements:
        find, repl = item.get("find"), item.get("replace")
        reason = None
        if not isinstance(find, str) or not isinstance(repl, str):
            reason = "格式錯誤"
        elif len(applied) >= ASR_MAX_REPLACEMENTS:
            reason = f"超過上限 {ASR_MAX_REPLACEMENTS} 筆"
        elif len(find) < 2:
            reason = "find 少於 2 個字元"
        elif not repl.strip():
            reason = "replace 是空的"
        elif find == repl:
            reason = "find 與 replace 相同"
        elif len(find) > ASR_MAX_LEN or len(repl) > ASR_MAX_LEN:
            reason = f"長度超過 {ASR_MAX_LEN}"
        elif find in seen:
            reason = "重複的 find"
        else:
            pat = _find_pattern(find)
            count = 0
            new_texts = []
            for t in texts:
                new, n = pat.subn(lambda _m: repl, t)
                count += n
                new_texts.append(new)
            if count == 0:
                reason = "逐字稿中找不到"
            else:
                texts = new_texts
                seen.add(find)
                applied.append((find, repl, count))
        if reason:
            print(f"--fix-asr 捨棄 {item!r}：{reason}")
    fixed = [replace(s, text=t) for s, t in zip(segments, texts)]
    return fixed, applied


# --- output ---------------------------------------------------------------------


def build_frontmatter(
    meta: InterviewMeta, segments: list[Segment], source_audio: str, asr_fixes: int | None
) -> str:
    q = lambda v: json.dumps(v, ensure_ascii=False)  # noqa: E731 (valid YAML string)
    lines = [
        "---",
        f"date: {meta.date.isoformat()}",
        f"company: {q(meta.company)}",
        f"role: {q(meta.role)}",
        f"round: {q(meta.round)}",
        f"duration: {q(_fmt_duration(max((s.end for s in segments), default=0.0)))}",
        f"source_audio: {q(source_audio)}",
    ]
    if asr_fixes is not None:
        lines.append(f"asr_fixes: {asr_fixes}")
    return "\n".join(lines + ["---"])


def safe_name(s: str) -> str:
    """Filename-safe component (shared by the Q&A and advice note names)."""
    return UNSAFE_FILENAME_RE.sub("-", s).strip("-.") or "unknown"


def _note_stem(meta: InterviewMeta) -> str:
    return f"{meta.date.isoformat()}-{safe_name(meta.company)}-{safe_name(meta.role)}"


def output_path(meta: InterviewMeta, out_dir: Path) -> Path:
    return out_dir / f"{_note_stem(meta)}.md"


def advice_path(meta: InterviewMeta, out_dir: Path) -> Path:
    return out_dir / f"{_note_stem(meta)}-advice.md"


def check_not_exists(path: Path) -> None:
    if path.exists():
        sys.exit(
            f"{path} 已存在，不會覆寫。請先改名或移走舊檔，或用 --out 指定其他資料夾。"
        )


def make_note(
    segments: list[Segment],
    meta: InterviewMeta,
    source_audio: str,
    swap: bool = False,
    fix_asr: bool = False,
) -> str:
    """Full note text (frontmatter + body). Raises LabelError / InvariantError."""
    labels = label_segments(segments, meta)
    roles = resolve_roles(segments, labels, swap)
    asr_count = None
    if fix_asr:
        segments, applied = apply_asr_fixes(segments, suggest_asr_fixes(segments, meta))
        asr_count = len(applied)
        print(f"--fix-asr 已套用 {asr_count} 筆：")
        for find, repl, n in applied:
            print(f"  {find} → {repl}（{n} 處）")
    body = assemble_markdown(segments, roles, labels.sections)
    return build_frontmatter(meta, segments, source_audio, asr_count) + "\n\n" + body + "\n"


# --- Step B: interview advice note --------------------------------------------
# One free-form Gemini call over the Q&A note + JD. Code owns the frontmatter and
# the wikilink; the model only writes the body, which must contain ADVICE_HEADINGS.

ADVICE_HEADINGS = ("總評", "逐題評估", "說話習慣觀察", "對照 JD 的缺口", "後續準備清單")
UNVERIFIED_HEADING = "未驗證引文"
QUOTE_RE = re.compile(r"「([^」\n]+)」")
FRONTMATTER_LINE_RE = re.compile(r"^([A-Za-z_][\w-]*):\s*(.*)$")


class AdviceError(RuntimeError):
    pass


def advice_model() -> str:
    return os.environ.get("GEMINI_ADVICE_MODEL") or DEFAULT_ADVICE_MODEL


def advice_thinking() -> str:
    return os.environ.get("GEMINI_ADVICE_THINKING") or DEFAULT_ADVICE_THINKING


def parse_qa_note(text: str) -> tuple[dict[str, str], str]:
    """Split a Step A note into (flat frontmatter dict, body). Only `key: value` lines."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise AdviceError("問答稿沒有 frontmatter（開頭需為 ---）。這是 Step A 產生的檔案嗎？")
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration:
        raise AdviceError("問答稿的 frontmatter 沒有結尾的 ---。") from None
    fm: dict[str, str] = {}
    for line in lines[1:end]:
        m = FRONTMATTER_LINE_RE.match(line)
        if not m:
            continue
        value = m.group(2).strip()
        if value.startswith('"'):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                pass
        fm[m.group(1)] = value
    missing = [k for k in ("date", "company", "role") if not fm.get(k)]
    if missing:
        raise AdviceError(f"問答稿 frontmatter 缺少欄位: {', '.join(missing)}")
    return fm, "\n".join(lines[end + 1:]).strip()


def meta_from_frontmatter(fm: dict[str, str], jd: str = "") -> InterviewMeta:
    try:
        d = date.fromisoformat(fm["date"])
    except ValueError:
        raise AdviceError(f"問答稿 frontmatter 的 date 格式需為 YYYY-MM-DD: {fm['date']}") from None
    return InterviewMeta(fm["company"], fm["role"], fm.get("round") or "一面", d, jd)


def _no_ws(text: str) -> str:
    return re.sub(r"\s+", "", text)


def unverified_quotes(advice: str, transcript_body: str) -> list[str]:
    """「…」 quotes in the advice that don't appear in the transcript (whitespace-insensitive)."""
    haystack = _no_ws(transcript_body)
    seen: list[str] = []
    for q in QUOTE_RE.findall(advice):
        if _no_ws(q) not in haystack and q not in seen:
            seen.append(q)
    return seen


def validate_advice(text: str) -> None:
    present = {m.group(1).strip() for m in re.finditer(r"^##\s+(.+?)\s*$", text, re.M)}
    missing = [h for h in ADVICE_HEADINGS if h not in present]
    if missing:
        raise AdviceError(f"LLM 輸出缺少必要章節: {'、'.join(missing)}")


def build_advice_frontmatter(
    meta: InterviewMeta, qa_stem: str, model: str, jd_source: str, source_audio: str | None
) -> str:
    q = lambda v: json.dumps(v, ensure_ascii=False)  # noqa: E731
    lines = [
        "---",
        f"date: {meta.date.isoformat()}",
        f"company: {q(meta.company)}",
        f"role: {q(meta.role)}",
        f"round: {q(meta.round)}",
        "type: interview-advice",
        f"transcript: {q(f'[[{qa_stem}]]')}",
        f"model: {q(model)}",
        f"jd_source: {q(jd_source)}",
    ]
    if source_audio:
        lines.append(f"source_audio: {q(source_audio)}")
    return "\n".join(lines + ["---"])


def make_advice(note_text: str, jd: str, jd_source: str, qa_stem: str) -> str:
    """Full advice note text. Raises AdviceError; writes nothing."""
    fm, body = parse_qa_note(note_text)
    meta = meta_from_frontmatter(fm, jd)
    if not jd.strip():
        raise AdviceError("JD 是空的。")
    model = advice_model()
    system = (PROMPTS_DIR / "advice.md").read_text(encoding="utf-8")
    user = f"# 問答稿\n\n{note_text.strip()}\n\n# JD\n\n{jd.strip()}\n"
    tokens = count_llm_tokens(system + user, model=model)
    print(f"Step B 輸入約 {tokens} tokens（上限 {MAX_SINGLE_PASS_TOKENS}），模型 {model}")
    if tokens > MAX_SINGLE_PASS_TOKENS:
        raise AdviceError(
            f"問答稿太長：約 {tokens} tokens，超過單次上限 {MAX_SINGLE_PASS_TOKENS}"
            "（不分批；可調高 MAX_SINGLE_PASS_TOKENS）。"
        )
    try:
        result = call_llm(system, user, thinking_level=advice_thinking(), model=model)
    except Exception as e:  # SDK errors; only model-rejection gets a tailored hint
        if getattr(e, "code", None) in (400, 404):
            raise AdviceError(
                f"Gemini API 拒絕模型 {model!r}（{e}）。請設定環境變數 GEMINI_ADVICE_MODEL 為可用的模型 ID。"
            ) from e
        raise
    if result.truncated:
        raise AdviceError("LLM 輸出被截斷，已中止。")
    advice = result.text.strip()
    validate_advice(advice)

    unverified = unverified_quotes(advice, body)
    if unverified:
        print(f"注意：{len(unverified)} 句引文在逐字稿中找不到，已附在「{UNVERIFIED_HEADING}」。")
        advice += f"\n\n## {UNVERIFIED_HEADING}\n\n以下引文在問答稿中找不到對應原文，請自行核對：\n\n"
        advice += "\n".join(f"- 「{q}」" for q in unverified)
    head = build_advice_frontmatter(meta, qa_stem, model, jd_source, fm.get("source_audio"))
    return f"{head}\n\n原始問答稿：[[{qa_stem}]]\n\n{advice}\n"


def write_advice(note_text: str, jd: str, jd_source: str, qa_path: Path, out_dir: Path) -> Path:
    """make_advice + atomic write next to the Q&A note (or in out_dir)."""
    fm, _ = parse_qa_note(note_text)
    out_path = advice_path(meta_from_frontmatter(fm), out_dir)
    check_not_exists(out_path)
    text = make_advice(note_text, jd, jd_source, qa_path.stem)
    check_not_exists(out_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write(out_path, text)
    return out_path


def parse_advise_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="transcribe.py advise",
        description="Step B：讀 Step A 的問答稿 + JD，用較強的 Gemini 模型產生面試建議筆記。",
        epilog=f"模型由 GEMINI_ADVICE_MODEL 設定（預設 {DEFAULT_ADVICE_MODEL}），"
        f"thinking 由 GEMINI_ADVICE_THINKING 設定（預設 {DEFAULT_ADVICE_THINKING}）。",
    )
    parser.add_argument("qa", type=Path, metavar="QA_MD", help="Step A 產生的問答稿 .md")
    parser.add_argument("--jd", type=Path, metavar="FILE", help="JD 純文字檔（不給就開編輯器貼上）")
    parser.add_argument(
        "--out", type=Path, metavar="DIR", help="輸出資料夾（預設與問答稿同一個資料夾）"
    )
    args = parser.parse_args(argv)
    if not args.qa.is_file():
        parser.error(f"找不到問答稿: {args.qa}")
    if args.jd and not args.jd.is_file():
        parser.error(f"找不到 JD 檔: {args.jd}")
    return args


def advise_main(argv: list[str] | None = None) -> None:
    from dotenv import load_dotenv

    load_dotenv()
    args = parse_advise_args(argv)
    if not os.environ.get("GEMINI_API_KEY"):
        sys.exit("缺少 GEMINI_API_KEY（可寫在 .env，範例見 env.example）。")
    note_text = args.qa.read_text(encoding="utf-8")
    try:
        fm, _ = parse_qa_note(note_text)
        meta = meta_from_frontmatter(fm)
        out_dir = args.out or args.qa.parent
        check_not_exists(advice_path(meta, out_dir))  # fail before asking for the JD
        if args.jd:
            jd, jd_source = args.jd.read_text(encoding="utf-8").strip(), "file"
        else:
            jd = prompt_meta(meta.date, meta.company, meta.role, meta.round).jd
            jd_source = "pasted"
        print("注意：問答稿與 JD 將送至 Google Gemini API。")
        out_path = write_advice(note_text, jd, jd_source, args.qa, out_dir)
    except AdviceError as e:
        sys.exit(f"已中止，未寫入任何檔案: {e}")
    print(f"已輸出: {out_path}")


# --- main -------------------------------------------------------------------


def main() -> None:
    if sys.argv[1:2] == ["advise"]:
        return advise_main(sys.argv[2:])
    from dotenv import load_dotenv

    load_dotenv()
    args = parse_args()
    use_llm = not args.no_llm

    if use_llm and not os.environ.get("GEMINI_API_KEY"):
        sys.exit("缺少 GEMINI_API_KEY（可寫在 .env，範例見 env.example）。")
    if args.audio and not args.no_diarize and not os.environ.get("HF_TOKEN"):
        sys.exit(
            "缺少 HF_TOKEN（說話者分離需要；可寫在 .env，範例見 env.example，"
            "申請方式見 README）。或加 --no-diarize 略過說話者分離。"
        )
    if args.audio and not args.no_diarize:
        check_diarize_access(args.diarize_model or DEFAULT_DIARIZE_MODEL, os.environ["HF_TOKEN"])

    if args.audio:
        check_gpu_environment()
        configure_cuda_library_path()

    if use_llm:
        print("注意：逐字稿與 JD 將送至 Google Gemini API。")
        out_dir = args.out or CLEANED_DIR
        default_date = (
            datetime.fromtimestamp(args.audio.stat().st_mtime).date() if args.audio else date.today()
        )
        meta = prompt_meta(args.date or default_date)
        out_path = output_path(meta, out_dir)
        check_not_exists(out_path)  # fail before STT / LLM spend
        if args.advise:
            check_not_exists(advice_path(meta, out_dir))

    if args.from_raw:
        raw_path = args.from_raw
        segments = load_segments(raw_path)
    else:
        total_t0 = time.perf_counter()
        segments = run_whisperx(
            args.audio,
            speakers=args.speakers,
            diarize=not args.no_diarize,
            diarize_model=args.diarize_model,
        )
        with stage("write"):
            raw_path, view_path = write_segments(segments, args.audio.stem)
        speakers = sorted({s.speaker or "（無）" for s in segments})
        print(f"已輸出: {raw_path}（{len(segments)} 段；說話者: {', '.join(speakers)}）")
        print(f"檢視用: {view_path}")
        print(f"STT 總耗時 {time.perf_counter() - total_t0:.1f} 秒")
    if not use_llm:
        return

    source_audio = args.audio.name if args.audio else _raw_stem(raw_path)
    try:
        note = make_note(segments, meta, source_audio, swap=args.swap, fix_asr=args.fix_asr)
    except (LabelError, InvariantError) as e:
        sys.exit(f"已中止，未寫入任何檔案: {e}")
    check_not_exists(out_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write(out_path, note)
    print(f"已輸出: {out_path}")

    if args.advise:
        rerun = f"uv run transcribe.py advise {shlex.quote(str(out_path))}"
        if args.out:
            rerun += f" --out {shlex.quote(str(args.out))}"
        try:
            advice_out = write_advice(note, meta.jd, "step-a", out_path, out_dir)
        except (Exception, SystemExit) as e:
            reason = e.code if isinstance(e, SystemExit) else e
            sys.exit(f"問答稿已寫入，但 Step B 失敗: {reason}\n可稍後重跑（會再詢問 JD，或加 --jd FILE）:\n  {rerun}")
        print(f"已輸出: {advice_out}")


if __name__ == "__main__":
    main()
