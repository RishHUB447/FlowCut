# FlowCut

Long video in, YouTube Short out.

Point it at a podcast, stream or vlog; it watches the audio, the faces and the words at the
same time, then has an LLM act as a short-form editor: it picks self-contained moments,
orders them into a hook → build → payoff arc, and ffmpeg renders the cut with music and
burned-in captions.

## How it works

```
video ─► 16 kHz audio ─► whisper (word timestamps) ─► sentences
                │
                ├─► AST audio events (laughter, gasp, scream, cheer, speech, music)
                ├─► speech emotion (happy / angry / sad / neutral)
                └─► YuNet + HSEmotion faces (surprise, fear, happiness …)

per-second signals ─► fusion (weighted curve + candidate windows)
                   ─► LLM director (picks SENTENCE IDS, never timestamps)
                   ─► timeline (exact sentence spans, overlap + duration budget)
                   ─► render (cuts, music bed per mood, ASS captions, loudnorm)
```

| Stage | Module | Model / tool |
|---|---|---|
| transcript | `transcribe.py` | faster-whisper `distil-large-v3`, word-level |
| audio events | `audio.py` | AST `MIT/ast-finetuned-audioset-10-10-0.4593` |
| speech emotion | `audio.py` | `superb/wav2vec2-base-superb-er` |
| faces | `faces.py` | YuNet detector + HSEmotion EfficientNet-B0 (ONNX) |
| fusion | `fuse.py` | per-second normalised curve, peaks → candidate windows |
| director | `director.py` | Gemini / Groq / any OpenAI-compatible / keyless fallback / heuristic |
| snapping | `timeline.py` | sentence-exact boundaries, budget, hook-first ordering |
| render | `render.py` | ffmpeg, pysubs2, sidechain music ducking |

Every stage caches to `work/<video>/` and is keyed by the settings that produced it
(model, analysis window, fps…), so re-running only redoes what actually changed.

## Project layout

```
src/flowcut/            pipeline package
  api/                  FastAPI app + single-worker job queue
  web/                  demo UI (vanilla HTML/CSS/JS, no build step)
  audio.py              audio events + speech emotion
  faces.py              face detection + expression
  transcribe.py         whisper transcript → sentences
  fuse.py               signals → excitement curve → candidate windows
  director.py           LLM prompt, providers, JSON validation
  timeline.py           sentence snapping, budget, ordering
  render.py             cuts, captions, music, loudness
  evaluate.py           per-model evaluation report
  pipeline.py           stage orchestration
  cli.py                run / eval / cuts / serve
assets/music/           royalty-free beds in mood folders
samples/                demo footage
tests/                  unit + API tests
data/                   uploads, rendered outputs, job index (gitignored)
work/                   per-video analysis caches (gitignored)
models/                 downloaded ONNX weights (gitignored)
tools/ffmpeg/           local ffmpeg build (gitignored)
legacy/                 the original standalone modules, kept for reference
```

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -e ".[api,dev]"
copy .env.example .env            # optional: add GEMINI_API_KEY / GROQ_API_KEY
```

ffmpeg is picked up from `tools/ffmpeg/bin`, then `PATH`, then `FFMPEG_BIN`.
Models download themselves on first run (whisper ≈ 1.5 GB, AST + emotion ≈ 700 MB,
face nets ≈ 20 MB).

## Demo UI

```bash
flowcut serve                     # http://127.0.0.1:8000
```

Drop a video or paste an absolute path, choose length, frame and director, then watch the
pipeline run live: stage timeline, progress, logs, and when it finishes the rendered Short,
a download button and the cut list with the director's reason for every clip.

![FlowCut composer](docs/ui-home.png)

![Rendered Short and cut list](docs/ui-result.png)

Swagger UI lives at `/docs`; the raw spec at `/openapi.json`.

## CLI

```bash
flowcut run "C:\Videos\podcast.mp4"                 # 45 s short, horizontal
flowcut run video.mp4 --vertical --target 60        # 1080x1920 blurred fill
flowcut run video.mp4 --vertical-crop               # 9:16 crop to fill
flowcut run video.mp4 --force-stage director        # new cut list, reuse analysis
flowcut run video.mp4 --provider offline            # no network at all
flowcut eval video.mp4 --minutes 3                  # per-model report
flowcut cuts video.mp4                              # last cut list + reasons
```

`python -m flowcut …` works identically after install.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | version, director, device, music count |
| GET | `/api/options` | providers, formats, moods, whisper models |
| POST | `/api/jobs` | create a job (multipart: `file` **or** `source` path) |
| GET | `/api/jobs` | list jobs, newest first |
| GET | `/api/jobs/{id}?logs=true` | status, stage, percent, cuts, log tail |
| GET | `/api/jobs/{id}/video` | rendered mp4 |
| GET | `/api/jobs/{id}/thumb` | thumbnail |
| DELETE | `/api/jobs/{id}` | delete a finished job and its files |

```bash
curl -X POST http://127.0.0.1:8000/api/jobs ^
  -F "source=C:\Videos\podcast.mp4" -F "target=45" -F "format=vertical"
curl http://127.0.0.1:8000/api/jobs/<id>?logs=true
```

Jobs run one at a time on a single worker thread (the pipeline is CPU-bound). Progress,
stage names and log lines are streamed into the job record, which is what the UI polls.

## Configuration

| Env var | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` / `GROQ_API_KEY` | – | real LLM director (auto-detected) |
| `LLM_PROVIDER` | `auto` | `gemini`, `groq`, `openai`, `pollinations`, `offline` |
| `LLM_MODEL` | provider default | override the model id |
| `OPENAI_BASE_URL` | – | any OpenAI-compatible endpoint (Ollama, OpenRouter) |
| `WHISPER_MODEL` | `distil-large-v3` | `large-v3` is more accurate, ~3x slower on CPU |
| `TORCH_DEVICE` | `auto` | `cuda` when a CUDA torch build is installed |
| `FFMPEG_BIN` / `FFPROBE_BIN` | bundled | override ffmpeg |
| `FLOWCUT_WORK` / `FLOWCUT_DATA` / `FLOWCUT_MUSIC` | repo dirs | relocate caches, outputs, music |

Without any key the director uses a keyless public endpoint (1 request / 45 s / IP, one
request per video) and finally a deterministic heuristic — the pipeline always works.

## Tests

```bash
pytest                       # ~1 s, no models needed
pytest -q tests/test_api.py  # API contract only
```

## Known limits

- Face signal is the weakest input; it is weighted low and can be disabled (`--no-faces`).
- Transcript quality caps clip quality. `--whisper-model large-v3` helps on accented
  speech at roughly 3x the CPU time.
- Cuts are snapped to whole sentences, so a single long sentence can exceed the 12 s
  target — deliberate: never cut a thought in half.
- The server has no authentication and is meant for `127.0.0.1` demos only.
