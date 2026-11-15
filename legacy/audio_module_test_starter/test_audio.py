from pathlib import Path
from audio_module import extract_audio, run_audio_stage, save_score_plot

ROOT = Path(__file__).resolve().parent
VIDEO = ROOT / "data" / "videos" / "test1.mp4"
OUT = ROOT / "outputs"
WAV = OUT / "audio.wav"
JSON = OUT / "moments.json"
PLOT = OUT / "scores.png"

def main():
    if not VIDEO.exists():
        raise FileNotFoundError(f"Put your test video here: {VIDEO}")
    OUT.mkdir(parents=True, exist_ok=True)
    print("Extracting first 2 minutes...")
    extract_audio(VIDEO, WAV, duration=120)
    print("Running audio analysis (first run may download the AST model)...")
    result = run_audio_stage(WAV, JSON, force=True)
    print(f"Scored {len(result['scores'])} seconds.")
    for m in result["moments"]:
        a, b = m["start"], m["end"]
        print(f"{a//60:02d}:{a%60:02d} to {b//60:02d}:{b%60:02d} score={m['score']:.2f}")
    save_score_plot(result["scores"], result["moments"], PLOT)
    print(f"Finished. See the outputs folder: {OUT}")

if __name__ == "__main__":
    main()
