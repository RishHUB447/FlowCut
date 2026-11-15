import ffmpeg
import glob
import os
import random

# --- 1. Setup mock data for testing ---
# point TEST_VIDEO at your own clip (any mp4 in samples/ also works)
test_video = os.environ.get("TEST_VIDEO") or next(iter(sorted(glob.glob("samples/*.mp4"))), "")
if not test_video:
    raise SystemExit("set TEST_VIDEO to a video file")
music_dir = "music_folder"
output_file = "final_highlight.mp4"

mock_segments = [
    {"start": 5.0, "end": 10.0, "mood": "funny"},
    {"start": 20.0, "end": 25.0, "mood": "hype"}
]

mock_transcript = [
    {"word": "Whoa!", "start": 6.0, "end": 7.5},
    {"word": "Let's", "start": 21.0, "end": 21.5},
    {"word": "go!", "start": 21.5, "end": 22.0}
]

def create_srt_file(transcript, srt_filename="captions.srt"):
    with open(srt_filename, "w", encoding="utf-8") as f:
        for i, entry in enumerate(transcript):
            start_ms = int(entry['start'] * 1000)
            end_ms = int(entry['end'] * 1000)
            
            def format_time(ms):
                seconds, milliseconds = divmod(ms, 1000)
                minutes, seconds = divmod(seconds, 60)
                hours, minutes = divmod(minutes, 60)
                return f"{hours:02}:{minutes:02}:{seconds:02},{milliseconds:03}"
            
            f.write(f"{i+1}\n")
            f.write(f"{format_time(start_ms)} --> {format_time(end_ms)}\n")
            f.write(f"{entry['word']}\n\n")
    return srt_filename
def render(video_path, segments, transcript, music_folder, out_path):
    print("Starting render process...")
    
    video_clips = []
    audio_clips = []
    srt_files_to_delete = []
    
    # --- 2. Process each segment ---
    for i, seg in enumerate(segments):
        print(f"Cutting clip from {seg['start']}s to {seg['end']}s with mood: {seg['mood']}")
        
        clip_transcript = []
        for word in transcript:
            if word['start'] >= seg['start'] and word['end'] <= seg['end']:
                clip_transcript.append({
                    "word": word['word'],
                    "start": word['start'] - seg['start'],
                    "end": word['end'] - seg['start']
                })
        
        # We just use the simple filename instead of the full D:/ folder path
        srt_name = f"captions_clip_{i}.srt"
        create_srt_file(clip_transcript, srt_name)
        srt_files_to_delete.append(srt_name)
        
        clip_vid = (
            ffmpeg.input(video_path, ss=seg['start'], to=seg['end'])
            .video
            .filter('subtitles', srt_name) # FIX: Just using the simple filename!
        )
        clip_aud = ffmpeg.input(video_path, ss=seg['start'], to=seg['end']).audio
        
        mood_path = os.path.join(music_folder, seg['mood'])
        if os.path.exists(mood_path) and os.listdir(mood_path):
            song_file = random.choice(os.listdir(mood_path))
            music = ffmpeg.input(os.path.join(mood_path, song_file)).audio
            music = music.filter('volume', 0.2)
            merged_audio = ffmpeg.filter([clip_aud, music], 'amix', duration='shortest')
        else:
            merged_audio = clip_aud
            
        video_clips.append(clip_vid)
        audio_clips.append(merged_audio)

    # --- 3. Stitch all the clips together ---
    print("Joining clips together...")
    joined_video = ffmpeg.concat(*video_clips, v=1, a=0)
    joined_audio = ffmpeg.concat(*audio_clips, v=0, a=1)
    
    # --- 4. Render the final file ---
    print("Rendering final video. This may take a moment...")
    output = ffmpeg.output(joined_video, joined_audio, out_path, vcodec='libx264', acodec='aac', strict='experimental')
    
    ffmpeg.run(output, overwrite_output=True, quiet=False) 
    print(f"Success! Saved to {out_path}")
    
    # Clean up all the temporary mini-subtitle files
    for srt_file in srt_files_to_delete:
        if os.path.exists(srt_file):
            os.remove(srt_file)

if __name__ == "__main__":
    if not os.path.exists(test_video):
        print(f"Error: Please place a video named '{test_video}' in this folder.")
    else:
        render(test_video, mock_segments, mock_transcript, music_dir, output_file)