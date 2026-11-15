1. Put a short MP4 at data/videos/test1.mp4.
2. Windows terminal:
   python -m venv .venv
   .venv\\Scripts\\activate
3. Install FFmpeg separately and verify: ffmpeg -version
4. Install packages: python -m pip install -r requirements.txt
5. Run: python test_audio.py

The test script processes the first 2 minutes. The first run downloads the AST model.
