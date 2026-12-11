# Între Showuri Archive

Find a joke, story, or discussion across Romanian-language podcast episodes. Search by keyword or meaning, read transcripts and summaries, and jump straight to the matching moment on YouTube. [Open the archive](https://mihaipuica1.github.io/podcast-transcription/)

## How it works

- **Audio download.** `yt-dlp`, run via `uvx` with Node.js as its JavaScript runtime, downloads audio from the YouTube videos listed in `episodes.json`. FFmpeg extracts MP3 audio and converts it to 16 kHz mono for transcription.
- **Transcription.** Whisper Large V3 Turbo transcribes Romanian audio with word-level timestamps. The default backend is MLX Whisper on Apple Silicon. Faster-whisper provides an INT8 CPU option.
- **Speaker labels and summaries.** Optional speaker diarization uses sherpa-onnx with pyannote segmentation. Qwen3 4B Instruct generates summaries locally via MLX-LM.
- **Search.** Keyword search runs in the browser. Optional semantic search uses multilingual E5 embeddings, with episode indexes precomputed locally and queries embedded in the browser using Transformers.js.

## Process and publish

On Apple Silicon with Python 3.12, uv, Node.js, and FFmpeg installed:

```sh
uv venv --python 3.12
uv pip install -r requirements-local.txt
bash setup-models.sh
.venv/bin/python pipeline.py 50
uv run --isolated --python 3.12 --with mlx-lm==0.32.2 python summarize.py
.venv/bin/python publish_pages.py
```

Commit and push the updated `docs/archive/` folder to `main`. GitHub Pages serves `/docs`, including the published transcripts and search indexes. Audio and intermediate files stay in the local `data/` directory.
