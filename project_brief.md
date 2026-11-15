# Auto Highlight Cutter: Project Brief

Paste this whole file into a Claude chat as context, then ask your questions. It covers the goal, constraints, pipeline, models, task split, code, and gotchas decided so far.

## 1. Goal

Input: a long-form video (podcast, vlog, reaction, lecture, gameplay).
Output: a short, engaging video made from the best moments, with background music matched to the mood of each part and burned-in captions.

Approach: multimodal scoring. Detect excitement in audio, shock on faces, and use an LLM on the transcript to decide which intervals to keep and in what order. Then edit with ffmpeg.

## 2. Constraints

- 1 week total, team of 4.
- College presentation, not a startup. Must work and demo well.
- Budget: $0. Everything must be free and open.
- Hardware: RTX 5060 with 8GB VRAM. Do not flood the GPU.
- Decision: run everything sequentially, one stage after another. No parallelism, no Celery/Airflow/Kafka. Parallel only buys speed and costs VRAM fights and debugging pain.
- No model training. Every model below is pretrained.

## 3. Pipeline (sequential)

```
video -> ffmpeg audio extract -> Whisper transcript -> audio excitement scores
      -> face scores -> fusion (weighted sum, peaks) -> LLM picks segments + mood
      -> snap cuts to sentence boundaries -> ffmpeg render (cuts, music, captions)
```

Each stage saves its output to a file and skips itself if that file already exists. Reason: when tuning the LLM prompt you rerun only the LLM and render stages instead of redoing Whisper. (Folder naming is up to you, keep it simple.)

## 4. Models and tools (all free)

| Step | Tool | Notes |
|---|---|---|
| Transcript + word timestamps | faster-whisper (github.com/SYSTRAN/faster-whisper), model `distil-large-v3` or `large-v3` | OpenAI Whisper reimplementation, MIT licensed, weights auto-download from HuggingFace. Trained on 680k hrs web audio. |
| Laughter, screams, applause, gasps | PANNs CNN14 (github.com/qiuqiangkong/audioset_tagging_cyber) or AST (`MIT/ast-finetuned-audioset-10-10-0.4593` on HuggingFace) | Trained on AudioSet. |
| Excited / tense speech | emotion2vec (github.com/ddlBoJack/emotion2vec) | Speech emotion. |
| Loudness / pitch spikes | librosa | No model. RMS energy, F0 variance, speech rate. |
| Face detection | MediaPipe or YuNet | |
| Face emotion (surprise/fear) | HSEmotion (github.com/av-savchenkov/face-emotion-recognition) | Trained on AffectNet etc. Noisiest signal, weight it low, keep it optional. Fails on gameplay and screen recordings. |
| Segment selection + mood labels | Local LLM via Ollama (Qwen2.5 7B or Llama 3.1 8B, 4-bit) | Fits in 8GB since it runs after other stages. Force JSON output. Free-tier Gemini/Groq APIs are an option for the final demo, check current rate limits first. |
| Edit | ffmpeg, pysubs2 (for .ass captions) | |
| Music | YouTube Audio Library, Pixabay Music, Free Music Archive | Check license per track. Some CC-BY need credit. |

Datasets worth knowing: AudioSet (audio events), IEMOCAP / MELD / RAVDESS (emotional speech), AffectNet / FER2013 (face emotion, weak on real video), QVHighlights (Moment-DETR, github.com/jayleicn/moment_detr) and TVSum / SumMe (highlight detection benchmarks, use as reference only, not for training in a week).

## 5. GPU notes (RTX 5060, 8GB)

- Never hold two models at once. After each stage: `del model` then `torch.cuda.empty_cache()`, or run each stage as its own subprocess (`python stage_x.py video.mp4`), which guarantees VRAM release. Subprocess is dumber and more reliable.
- faster-whisper large-v3 fp16 uses roughly 4-5GB. distil-large-v3 or int8 uses less. PANNs, emotion2vec, HSEmotion are each well under 2GB.
- The 5060 is a Blackwell card. Needs PyTorch built for CUDA 12.8+ (cu128 wheels). faster-whisper uses CTranslate2, which also needs a build supporting the GPU. Test on a 30 second clip first.
- Fallbacks: openai-whisper or HuggingFace transformers Whisper through PyTorch. Or `device="cpu", compute_type="int8"` with the `small` model. Or run heavy stages on free Kaggle/Colab GPUs and download the output files.

Whisper usage:

```python
from faster_whisper import WhisperModel
model = WhisperModel("distil-large-v3", device="cuda", compute_type="float16")
segments, info = model.transcribe("audio.wav", word_timestamps=True)
for seg in segments:
    for w in seg.words:
        print(w.start, w.end, w.word)
```

## 6. Scoring and selection logic

1. Each second of the video gets scores: audio event probability, speech emotion probability, loudness spike, face surprise probability.
2. Normalize each signal, take a weighted sum, smooth, find peaks.
3. Each peak becomes a candidate window `{start, end, score}`.
4. Send the LLM the transcript for those windows plus their scores. Ask for JSON: `[{start, end, mood, why}]`. Moods: tense, hype, funny, chill.
5. Snap start/end to the nearest sentence boundary using Whisper word timestamps, add about 0.3s padding. Never trust the LLM's raw timestamps. Cuts that start or end mid-sentence look awful, this step matters more than any model choice.
6. Ordering: linear (original order) first. Ranked-by-score is just a sort flag on the list, add later. Ranked montages often feel incoherent without a hook-first reorder, so stretch goal.
7. Long videos: do not send a 2 hour transcript to the LLM. Pre-filter to top candidate windows plus some surrounding context. For the demo, use 10-20 minute test videos.
8. Sample faces at 1-2 fps, not every frame.

## 7. Data passed between people

Only three things:

1. Transcript: list of words with start and end times, plus sentence segments.
2. Moments: list of `{start, end, score}`.
3. Final cuts: list of `{start, end, mood}`.

Any change to these formats gets announced to everyone the same day.

## 8. Task split

**Person 1 (project lead): transcript + LLM**
- Install faster-whisper, check CUDA on the 5060 with a 30s clip first. Install Ollama with Qwen2.5 7B or Llama 3.1 8B.
- `transcribe(video_path) -> list of {word, start, end}`
- `pick_segments(transcript, moments) -> list of {start, end, mood}`
- Also: ffmpeg audio extraction, the main script that runs all stages in order, sentence snapping.
- Done when: transcribe works on a 10 min video and the LLM returns valid JSON for a sample transcript.

**Person 2: audio models**
- Get PANNs (or AST), emotion2vec, librosa running.
- `audio_scores(video_path) -> list of floats, one per second` (0 to 1, higher = more excitement)
- Also the code that combines signals and picks top N peaks as `{start, end, score}`.
- Done when: on a video with a known funny or loud moment, the score visibly spikes there.

**Person 3: face model + test set**
- Get MediaPipe or YuNet plus HSEmotion running.
- `face_scores(video_path) -> list of floats, one per second` (surprise/fear probability, 0 if no face)
- Done when: works on a reaction video and returns clean 0s on a video with no faces.
- Then: pick 5 test videos of different types (podcast, vlog, reaction, lecture, gameplay) and note by hand the timestamps a human would clip, to compare output against. If faces go badly, do the test set first, it matters more for the grade.

**Person 4: editing**
- ffmpeg doing: cut segments, join, mix in music by mood, burn captions.
- `render(video_path, segments, transcript, music_folder, out_path)`
- Also collect free music into `music/hype/`, `music/tense/`, `music/funny/`, `music/chill/`.
- Test with a hand-written segment list, no LLM needed. Done when a 4 segment list on a 10 min video gives one mp4 with synced captions, music that drops under speech, and no cuts mid-word.

**Assembly (everyone)**
1. `transcribe` gives words.
2. `audio_scores` and `face_scores` combine into moments (weighted sum, peaks).
3. `pick_segments` chooses and labels them.
4. `render` produces the final video.

## 9. How Person 4 builds the editor

Step 1: cut and join. Re-encode on cut, because stream copy snaps to keyframes and gives wrong cuts.

```python
import subprocess
def run(cmd): subprocess.run(cmd, check=True)

def cut(video, s, e, out):
    run(["ffmpeg","-y","-ss",str(s),"-t",str(e-s),"-i",video,
         "-c:v","libx264","-preset","veryfast","-crf","20","-c:a","aac",out])

def join(clips, out):
    with open("list.txt","w") as f:
        for c in clips: f.write(f"file '{c}'\n")
    run(["ffmpeg","-y","-f","concat","-safe","0","-i","list.txt","-c","copy",out])
```

Concat with `-c copy` works because all clips share the same encode settings.

Step 2: music per segment. Pick a random track from `music/<mood>/`, loop to clip length, duck under speech with `sidechaincompress`.

```python
def cut_with_music(video, s, e, track, out):
    d = e - s
    fc = ("[1:a]volume=0.4[m];"
          "[0:a]asplit=2[sp1][sp2];"
          "[m][sp1]sidechaincompress=threshold=0.03:ratio=10:attack=20:release=300[duck];"
          "[sp2][duck]amix=inputs=2:duration=first:normalize=0[a]")
    run(["ffmpeg","-y","-ss",str(s),"-t",str(d),"-i",video,
         "-stream_loop","-1","-i",track,
         "-filter_complex",fc,"-map","0:v","-map","[a]","-t",str(d),
         "-c:v","libx264","-preset","veryfast","-crf","20","-c:a","aac",out])
```

Tweak `volume` and `threshold` if it sounds wrong.

Step 3: captions. Whisper word times are in the original timeline, shift them into the new one:

```
new_time = word.start - segment.start + (total length of all previous segments)
```

Group words into lines of about 4, write an `.ass` file with `pysubs2` (`pip install pysubs2`), burn in and loudness-normalize in one pass:

```python
run(["ffmpeg","-y","-i","joined.mp4","-vf","ass=subs.ass",
     "-af","loudnorm","-c:v","libx264","-crf","20","-c:a","aac","final.mp4"])
```

On Windows the `ass=` filter chokes on `C:\...` paths. Keep `subs.ass` in the working directory and pass only the filename.

Step 4 (optional): transitions with `xfade` (video) and `acrossfade` (audio). Offset math: each offset = sum of previous durations minus fade time. Gets messy past 5-6 clips. Hard cuts plus captions plus music already look fine for a demo.

Final function:

```python
def render(video, segments, transcript, out):
    clips = []
    for i, seg in enumerate(segments):
        track = pick_track(seg["mood"])   # random file from music/<mood>/
        c = f"clip{i}.mp4"
        cut_with_music(video, seg["start"], seg["end"], track, c)
        clips.append(c)
    join(clips, "joined.mp4")
    make_ass(segments, transcript, "subs.ass")
    # final burn + loudnorm command from step 3
```

Skip 9:16 face-tracked reframing unless everything else is done. It is a rabbit hole.

## 10. Timeline (week ends Sunday)

- Tue: environments working on a 30s clip, formats agreed.
- Wed: each module works alone.
- Thu: first end-to-end run, even if ugly. Safe demo = transcript + loudness only + LLM + cuts.
- Fri: add remaining signals, music, captions.
- Sat (today): tune weights and prompts on the 5 test videos, compare picks to Person 3's hand-labeled moments.
- Sun: freeze code, record demo video, README, slides. No new features.

## 11. Known risks

- Face signal is the weakest part. Make it optional and low weight.
- Blackwell GPU build issues (PyTorch cu128, CTranslate2). Have the CPU/Kaggle fallback ready.
- LLM timestamps are unreliable. Always snap to Whisper word boundaries.
- Tuning blind. Even a crude check (do picked clips match what a human would pick on 5 videos) beats nothing.
- Music licenses: some free tracks require credit in the demo.
