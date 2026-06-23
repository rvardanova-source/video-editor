# video-editor — Shorts & Reels Clip Extractor

Automatically finds and exports the most engaging moments from a long video,
ready for YouTube Shorts and Instagram Reels.

## How it works

1. **Audio extraction** — strips audio from your video with FFmpeg
2. **Transcription** — runs OpenAI Whisper to get word-level timestamps
3. **Scoring** — slides a window over the transcript and scores each span by:
   - Speech pace (words/second sweet spot ~2.5)
   - Engagement keyword density (surprise, key facts, questions, etc.)
   - Sentence completeness
   - Low filler-word penalty
4. **Export** — cuts the top N non-overlapping clips and crops to vertical 9:16

## Requirements

- Python 3.10+
- FFmpeg installed and on `$PATH`

```bash
pip install -r requirements.txt
```

## Usage

```bash
python clip_extractor.py <video_path> [options]
```

### Examples

```bash
# Extract 5 clips of ~45s each (default)
python clip_extractor.py my_talk.mp4

# Extract 8 clips of ~30s using the more accurate 'small' Whisper model
python clip_extractor.py my_talk.mp4 --clips 8 --duration 30 --model small

# Save to a custom folder, keep original aspect ratio, save the transcript
python clip_extractor.py podcast.mp4 --output-dir podcast_clips --no-vertical --save-transcript

# Only export Instagram Reels format (up to 90s clips)
python clip_extractor.py webinar.mp4 --format reels --duration 90 --clips 3
```

### All options

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `base` | Whisper model: `tiny` `base` `small` `medium` `large` |
| `--clips` | `5` | Number of clips to extract |
| `--duration` | `45` | Target clip length in seconds (15–90) |
| `--format` | `both` | `shorts` / `reels` / `both` |
| `--output-dir` | `clips/` | Folder for output files |
| `--no-vertical` | off | Keep original aspect ratio (skip 9:16 crop) |
| `--save-transcript` | off | Save Whisper transcript JSON to output folder |

## Output

Clips are named `<source>_clip01_shorts.mp4`, `<source>_clip01_reels.mp4`, etc.

Both Shorts and Reels output are identical 9:16 1080×1920 H.264/AAC files —
the naming just reminds you which platform each file is for.

## Whisper model guide

| Model | Speed | Accuracy | VRAM |
|-------|-------|----------|------|
| `tiny` | fastest | lowest | ~1 GB |
| `base` | fast | good | ~1 GB |
| `small` | moderate | better | ~2 GB |
| `medium` | slow | great | ~5 GB |
| `large` | slowest | best | ~10 GB |

For most content `base` or `small` is the right trade-off.
