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
samples/                your footage (gitignored; the demo talk lives here locally)
tests/                  unit + API tests
data/                   uploads, rendered outputs, job index (gitignored)
work/                   per-video analysis caches (gitignored)
models/                 downloaded ONNX weights (gitignored)
tools/ffmpeg/           local ffmpeg build (gitignored)
legacy/                 the original standalone modules, kept for reference
```

## Quickstart

### Windows: double-click `run.bat`

`run.bat` in the project folder activates the venv, starts the server and opens
http://127.0.0.1:8000 in your browser. Leave the window open; **Ctrl+C** stops the app.
If it is already running it just opens the page. If the venv or the package is missing it
says exactly what to install and waits, instead of flashing an error and closing.

Then drop a video on the page (or paste an absolute path), pick `9:16 blurred fill`, and
hit **Cut the short**.

### From a terminal

```bat
.venv\Scripts\activate
flowcut serve                     # http://127.0.0.1:8000
```

### Without the browser

```bat
flowcut run "C:\Videos\podcast.mp4" --vertical --target 45
flowcut verify "C:\Videos\podcast.mp4"     # audit the cuts it made
```

### First time only (fresh clone)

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
pipeline run live: stage timeline, live per-stage progress, logs, and a Cancel button that
stops an hour-long podcast at its next progress tick. When it finishes you get the rendered
Short, Download / Same settings / Delete, and the cut list with the director's reason for
every clip.

![FlowCut composer](docs/ui-home.png)

![Rendered Short](docs/ui-result.png)

![Cut list with the director's reason for every clip](docs/ui-cuts.png)

### What a real run looks like

Input: a 10.9-minute TED talk (1920x1080, 29.94 fps, live audience), CPU only, 45 s
vertical short.

| stage | measured |
|---|---|
| transcript | 1,781 words → 135 sentences, 217 s |
| audio events + speech emotion | 352 s (327 AST windows of 3 s) |
| faces | 42 s, a face in 99.5 % of sampled frames, peak surprise 0.78 |
| director | 17 s, `pollinations:openai-fast` (no key) |
| render | 17 s → 1080x1920, music bed, burned-in captions |
| total | 646 s wall, about one minute per minute of footage |
| output | 4 cuts, 36.97 s, A/V drift 0.015 s, 0 cuts overlapping on the source |

What the director picked, in its own words:

| # | source | role | why |
|---|---|---|---|
| 1 | 0:23–0:34 | hook | “laugh, face shock, high excitement – grabs attention instantly” |
| 2 | 2:47–2:51 | build | “claims control is key, high energy payoff” |
| 3 | 4:17–4:29 | build | “five-word advice, punchy, keeps momentum” |
| 4 | 10:28–10:36 | payoff | “final call to action, emotional closure” |

`flowcut verify` on that render: **0** cuts starting or ending inside a spoken word, **0**
starting or ending mid-sentence, **0** overlaps, 1080x1920 at 0.015 s drift, total inside
the 45 s budget. It also reports the hook's rank: this one is cut #1 chronologically but
3rd by raw excitement, because the director chose the speaker's spoken hook line (“the
next 600 seconds…”) over the highest-excitement window — a defensible editor's call, and
exactly the trade-off the audit exists to show you.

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
flowcut verify video.mp4                            # audit cuts vs transcript timings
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
| POST | `/api/jobs/{id}/cancel` | stop a queued/running job at its next progress tick |
| POST | `/api/jobs/{id}/repeat` | run it again with the same source and options (cache reused) |
| DELETE | `/api/jobs/{id}` | delete a finished, failed or cancelled job and its files |

```bash
curl -X POST http://127.0.0.1:8000/api/jobs ^
  -F "source=C:\Videos\podcast.mp4" -F "target=45" -F "format=vertical"
curl http://127.0.0.1:8000/api/jobs/<id>?logs=true
```

Jobs run one at a time on a single worker thread (the pipeline is CPU-bound). Progress,
stage names and log lines are streamed into the job record, which is what the UI polls.
`run_report.json` in the work dir records per-stage seconds and whether each stage came
from cache, so a re-run's cache reuse is measured rather than assumed.

`flowcut verify <video>` is the acceptance check: for every cut it confirms the start and
end land on sentence boundaries and never inside a spoken word, that cuts do not overlap
on the source timeline, that the total matches the requested budget, that the render came
out in the requested frame with < 0.15 s A/V drift, and that the hook is the strongest
flagged moment. It exits non-zero on any violation, so it can gate a pipeline.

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
pytest                       # ~3 s, no models needed
pytest -q tests/test_api.py  # API contract only
```

## Known limits

- **Runtime is about the length of the video on CPU.** The AST pass is roughly 60 % of the
  analysis (~1 s per 3 s window). A 10-minute talk takes ~11 minutes; an hour-long podcast
  takes about an hour. `ast_hop` (default 2.0 s) trades resolution for speed.
- **AudioSet's laughter class is weak on far-field audience audio.** On the TED talk real
  audience laughter peaked at 0.18 — under the 0.2 “confident” bar — while close-mic
  laughter scores 0.22. Loud reactions are therefore carried by the fused excitement
  curve (loud + fast + faced), not by the laugh class alone.
- Face signal is the weakest input; it is weighted low and can be disabled (`--no-faces`).
- Transcript quality caps clip quality. `--whisper-model large-v3` helps on accented
  speech at roughly 3x the CPU time.
- Cuts are snapped to whole sentences, so a single long sentence can exceed the 12 s
  target — deliberate: never cut a thought in half.
- If the director returns fewer beats than the request needs, the timeline tops up with
  whole unused sentences next to the chosen story (each labelled *extra beat*), so a 45 s
  request does not come back as a 30 s short. If the footage has nothing left, it stays
  short rather than repeating itself.
- A cut may not *open* mid-thought: if the chosen sentence starts on a conjunction or a
  bare pronoun, or only exists because the speaker paused (`soft_start`), the start walks
  back up to three sentences to the setup. That can make a cut longer than the beat the
  director picked — the alternative is a clip that starts mid-sentence.
- Cancel is cooperative: it lands inside whisper, the audio model or the face sampler, but
  a render already in ffmpeg is allowed to finish (it is a few seconds).
- The server has no authentication and is meant for `127.0.0.1` demos only.
