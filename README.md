# speechToText

把面試錄音轉成繁體中文逐字稿，並用聲紋分離標出說話者。

流程：WhisperX（`large-v3` 轉錄 → wav2vec2 字級對齊 → pyannote 說話者分離，全部在本機 GPU 上跑）
→ `output/raw/<檔名>.segments.json`。之後可選擇把逐字稿送到 Gemini 整理成問答稿（`YYYY-MM-DD-<公司>-<職稱>.md`，預設在 `output/cleaned/`）。

> 錄音（`records/`）與逐字稿（`output/`）是私人面試資料，已被 `.gitignore` 排除，請不要上傳或貼到 issue。

## 需求

- Linux 或 WSL2，NVIDIA GPU（在 RTX 4070 12 GB 上開發）
- [uv](https://docs.astral.sh/uv/)（Python 3.12 由 uv 自動處理）
- 不需要安裝系統 CUDA toolkit，也不需要系統 `ffmpeg`：
  - CUDA 執行函式庫（cuBLAS、cuDNN）來自 pip 的 `nvidia-*-cu12` 套件，由 `torch` 帶入
  - 音訊解碼用 PyAV（內含 ffmpeg）
- WSL2：GPU 驅動裝在 **Windows** 端（支援 WSL 的 NVIDIA 驅動），WSL 內不要另裝驅動。用 `nvidia-smi` 確認看得到顯示卡。

## 安裝

```bash
git clone https://github.com/lujames13/speechToText.git
cd speechToText
uv sync
```

第一次 `uv sync` 會下載 torch 等套件（數 GB）。檢查 GPU 是否可用：

```bash
uv run python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

應印出 `True 12.8`。

## Hugging Face token（說話者分離需要）

pyannote 的說話者分離模型是 gated model，要先同意使用條款並建立 token。

1. 註冊／登入 [Hugging Face](https://huggingface.co/)。
2. 打開下列頁面，各自按下同意（填表後立即生效）：
   - [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1)（**必要**：預設模型。pyannote-audio 4 不論用哪個模型都會讀取它的 PLDA 檔案）
   - 只有在使用 `--diarize-model pyannote/speaker-diarization-3.1` 時，才另外需要 [`pyannote/speaker-diarization-3.1`](https://huggingface.co/pyannote/speaker-diarization-3.1) 與 [`pyannote/segmentation-3.0`](https://huggingface.co/pyannote/segmentation-3.0)
3. 到 [Settings → Access Tokens](https://huggingface.co/settings/tokens) 建立一個 **Read** 權限的 token。
4. 複製範例檔並填入 token：

   ```bash
   cp env.example .env
   ```

   編輯 `.env`，填入 `HF_TOKEN=hf_...`（要用 Gemini 整理問答時，也填 `GEMINI_API_KEY`）。`.env` 已被 git 忽略。

程式在開始轉錄**之前**會先檢查 token 對模型的存取權。沒同意條款時會立刻停下，並顯示要去哪個頁面同意。

## 使用

```bash
# 只做 STT + 說話者分離，已知有 2 人
uv run transcribe.py records/interview.mp3 --no-llm --speakers 2

# 讓 pyannote 自行判斷人數
uv run transcribe.py records/interview.mp3 --no-llm

# 不做說話者分離（不需要 HF_TOKEN）
uv run transcribe.py records/interview.mp3 --no-llm --no-diarize

# STT 後接 Gemini 問答整理（會開編輯器讓你填公司、職稱、輪次、日期、JD）
uv run transcribe.py records/interview.mp3 --speakers 2

# 跳過 STT，用既有逐字稿做 Gemini 問答整理
uv run transcribe.py --from-raw output/raw/interview.segments.json

# 輸出到 Obsidian vault；角色判反時加 --swap；順便修術語誤聽加 --fix-asr
uv run transcribe.py --from-raw output/raw/interview.segments.json --out ~/vault/Interviews --swap --fix-asr
```

Gemini 只負責**標註**（每個說話者的角色、每題的段落範圍，輸出為 JSON）；問答稿由程式用原始逐字稿的文字組裝，所以求職者的話逐字保留。組裝後程式會把輸出的 markdown 解析回來，與輸入文字比對（忽略空白），不一致就中止、不寫檔。標註不合法（段落有缺漏或重疊、說話者沒對應等）會帶著錯誤重試一次，仍失敗就中止。

| 參數 | 說明 |
| --- | --- |
| `--speakers N` | 指定說話者人數（傳給 pyannote 的 `min_speakers = max_speakers = N`）。不給則自動判斷 |
| `--no-diarize` | 跳過說話者分離，`speaker` 全為 `null` |
| `--diarize-model REPO` | 改用其他 pyannote 模型，例如 `pyannote/speaker-diarization-3.1` |
| `--no-llm` | 只做 STT，不呼叫 Gemini |
| `--from-raw PATH` | 跳過 STT。接受 `.segments.json`，也接受舊版 `[start --> end] text` 格式的 `.txt`（說話者為空） |
| `--out DIR` | 問答稿輸出資料夾（預設 `output/cleaned/`；可指到 vault 的 `Interviews/`）。同名檔案已存在時**不會覆寫**，直接中止 |
| `--swap` | 角色判反時用：只把 `candidate` 與主要 `interviewer` 對調（有第二位面試官 `interviewer_B` 時，B 不動） |
| `--fix-asr` | 預設關閉。多呼叫一次 LLM 取得術語修正清單（如 Kubernetes、Terraform），由程式套用：`find` 至少 2 字元、不等於 `replace`；英文 `find` 只比對整個單字（區分大小寫）。套用清單會印出，筆數記在 frontmatter 的 `asr_fixes` |
| `--date YYYY-MM-DD` | 面試日期（Gemini 表單的預設值） |

環境變數：

| 變數 | 預設 | 說明 |
| --- | --- | --- |
| `HF_TOKEN` | — | 說話者分離必要 |
| `WHISPERX_BATCH_SIZE` | `8` | 轉錄批次大小。記憶體不足（CUDA OOM）時改成 `4`；顯示卡空閒時可改成 `16`，轉錄會比較快 |
| `GEMINI_API_KEY` | — | 只有 Gemini 步驟需要 |
| `MAX_SINGLE_PASS_TOKENS` | `200000` | 標註輸入的 token 上限。超過就中止並顯示 token 數（不分批） |

第一次執行會從 Hugging Face 下載模型並快取在 `~/.cache/huggingface`：`large-v3`（約 3 GB）、中文對齊模型 `jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn`（約 1.2 GB）、pyannote 分離模型。下載的只有模型，音訊不會上傳；之後的執行可以離線。

## Step B：面試建議筆記

讀 Step A 的問答稿 + JD，用較強的 Gemini 模型產生建議筆記（逐題評估、說話習慣、對照 JD 的缺口、後續準備清單）。

```bash
# 單獨執行：JD 來自檔案
uv run transcribe.py advise ~/vault/Interviews/2026-01-02-Acme-Backend-Engineer.md --jd jd.txt

# 不給 --jd：開編輯器（公司、職稱、輪次、日期已從問答稿帶入），只要貼上 JD
uv run transcribe.py advise ~/vault/Interviews/2026-01-02-Acme-Backend-Engineer.md

# 接在 Step A 後面（沿用剛填的 JD，不再詢問）
uv run transcribe.py --from-raw output/raw/interview.segments.json --out ~/vault/Interviews --advise
```

- 輸出 `YYYY-MM-DD-<公司>-<職稱>-advice.md`，預設與問答稿同資料夾（`--out` 可改）；同名檔案不會覆寫。檔名規則與問答稿相同。
- Step A 不會把 JD 存進問答稿，Step B 也**不會**在磁碟上另存 JD。
- frontmatter：`date`、`company`、`role`、`round`、`type: interview-advice`、`transcript`（`"[[問答稿檔名]]"` wikilink）、`model`、`jd_source`（`file` / `pasted` / `step-a`）、`source_audio`。
- 內文必須含 `總評`、`逐題評估`、`說話習慣觀察`、`對照 JD 的缺口`、`後續準備清單` 五個 `##` 章節，缺任何一個就中止、不寫檔。章節清單在 `transcribe.py` 的 `ADVICE_HEADINGS`，`prompts/advice.md` 與測試都會對照它。
- 引文檢查：建議中以「」引用的句子會與問答稿比對（忽略空白）；找不到的會附在最後的 `## 未驗證引文`，不會被刪除。
- `--advise` 時若 Step B 失敗，問答稿仍保留，程式以非 0 結束並印出可直接重跑的 `advise` 指令。
- 逐字稿與 JD 會送至 Google Gemini API。

| 環境變數 | 預設 | 說明 |
| --- | --- | --- |
| `GEMINI_ADVICE_MODEL` | `gemini-3.8-pro` | Step B 模型。若 API 拒絕這個 ID，錯誤訊息會指向這個變數 |
| `GEMINI_ADVICE_THINKING` | `high` | Step B 的 thinking level |

手動試跑可用虛構的範例：`tests/fixtures/acme_backend_qa.md` + `tests/fixtures/acme_backend_jd.txt`。

## 輸出

```
output/raw/<檔名>.segments.json   # 正式輸出，供後續步驟使用
output/raw/<檔名>.txt             # 方便閱讀的檢視版，不會被讀回
<--out>/YYYY-MM-DD-<公司>-<職稱>.md   # 問答稿（沒加 --no-llm 時；預設 output/cleaned/）
```

`segments.json` 與檢視版 `.txt` 重跑同一個錄音會覆寫；問答稿不會（見 `--out`）。

問答稿的 frontmatter：`date`、`company`、`role`、`round`、`duration`、`source_audio`（只有檔名；用 `--from-raw` 時為逐字稿檔名去掉 `.segments.json`，不含副檔名）、`asr_fixes`（只有 `--fix-asr` 時）。內文為 `### Q3 題目摘要 ` + `` `t=MM:SS` ``，之後是 `**面試官**：…` / `**我**：…`。

`segments.json` 是一個 list，每段：

```json
{"id": 0, "start": 12.34, "end": 18.9, "speaker": "SPEAKER_00", "text": "繁體中文…"}
```

- `start` 與 `end` 以秒為單位，取到小數 2 位
- `text` 經 OpenCC `s2twp` 轉成台灣繁體
- `speaker` 是 pyannote 的標籤（`SPEAKER_00`、`SPEAKER_01`…）；用 `--no-diarize` 時為 `null`。標籤不代表誰是面試官，角色對應不在這一步處理。
- 有做說話者分離時，每一段都只有一位說話者：Whisper 的段落會在逐字的說話者改變處切開。短於 0.5 秒、夾在同一位說話者中間的片段，視為對齊誤差，併回前後段。

執行時會印出各階段（load、transcribe、align、diarize、write）的耗時。

## 疑難排解

- **`HF_TOKEN 沒有 ... 的存取權`**：到訊息中的網址同意使用條款，再重跑。
- **CUDA out of memory**：`WHISPERX_BATCH_SIZE=4 uv run transcribe.py ...`
- **啟動時出現 `torchcodec is not installed correctly` 警告**：這是因為系統沒有裝 ffmpeg 函式庫，可以忽略；本程式自行解碼音訊，不經過 torchcodec。
- **`libcudnn` / `libcublas` 找不到**：執行 `uv sync`。程式啟動時會把 pip 套件內的 CUDA 函式庫加到 `LD_LIBRARY_PATH` 並自動重新啟動一次。

## 測試

```bash
uv run pytest
```

測試只用假資料，不需要 GPU、音訊或網路。
