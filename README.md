# video-editor — Shorts & Reels Clip Extractor

Two scripts that work together to find the best moments in a long video and
export them as vertical 9:16 clips ready for YouTube Shorts, Instagram Reels,
and TikTok.

## Requirements

- Python 3.10+
- FFmpeg installed and on `$PATH`

```bash
pip install -r requirements.txt
```

---

## Script 1 — `analyze_video.py`

Finds the most dynamic, energetic, and interesting scenes using three signals:

| Signal | Weight | How |
|--------|--------|-----|
| Audio energy | 40 % | ffmpeg `astats` — loudness peaks (applause, emphasis, laughter) |
| Scene change frequency | 25 % | ffmpeg `select=scene` — rapid cuts = high action |
| Speech content | 35 % | Whisper word-level timestamps — engagement keywords, pace, low filler |

Outputs a JSON file with start/end timestamps and scores for each clip.

### Usage

```bash
python analyze_video.py <video> [options]
```

```bash
# Defaults: 5 clips × 45 s, Whisper 'base' model
python analyze_video.py podcast.mp4

# 8 clips of ~30 s, more accurate Whisper model
python analyze_video.py talk.mp4 --clips 8 --duration 30 --model small

# Skip speech analysis (fast, audio+scene only)
python analyze_video.py game.mp4 --no-whisper --clips 10 --duration 20
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--clips` | 5 | Number of clips to find |
| `--duration` | 45 | Target clip length in seconds |
| `--step` | 5 | Sliding window step in seconds |
| `--model` | base | Whisper model: tiny / base / small / medium / large |
| `--no-whisper` | off | Use audio + scene signals only |
| `--output` | auto | Custom JSON output path |

**Output:** `<video_stem>_clips.json`

---

## Script 2 — `create_shorts.py`

Takes a video and clip timestamps (from JSON, manual input, or auto-analysis)
and exports vertical 9:16 clips with:

- **9:16 centre crop** — 1080 × 1920 px, subject stays centred
- **Fade in / fade out** — 0.4 s smooth transitions
- **Burned-in subtitles** — Whisper-generated, styled for mobile (large, bold, lower-third)
- **Loudness normalisation** — EBU R128, consistent audio across all clips
- **Web-optimised MP4** — `faststart` flag for instant streaming

### Usage

```bash
python create_shorts.py <video> [--clips-json | --segments | --auto] [options]
```

```bash
# Use JSON from analyze_video.py (recommended two-step workflow)
python analyze_video.py talk.mp4
python create_shorts.py talk.mp4 --clips-json talk_clips.json

# Provide timestamps manually
python create_shorts.py video.mp4 --segments "1:05-2:00,5:30-6:15,10:00-10:50"

# Fully automatic in one command (analyze + export)
python create_shorts.py video.mp4 --auto --clips 5 --duration 45

# No subtitles, keep original aspect ratio
python create_shorts.py video.mp4 --clips-json clips.json --no-subtitles --no-crop
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--clips-json` | — | JSON from `analyze_video.py` |
| `--segments` | — | Manual ranges: `"0:30-1:15,3:00-3:45"` |
| `--auto` | — | Auto-analyze + export in one step |
| `--clips` | 5 | Clips to find when using `--auto` |
| `--duration` | 45 | Target duration when using `--auto` |
| `--model` | base | Whisper model for subtitles |
| `--no-subtitles` | off | Skip subtitle generation |
| `--no-whisper` | off | Disable Whisper entirely |
| `--no-crop` | off | Keep original aspect ratio |
| `--output-dir` | shorts/ | Output folder |
| `--padding` | 0.3 | Extra seconds before/after each clip |

**Output files:** `<stem>_short01.mp4`, `<stem>_short02.mp4`, …

Platform compatibility: YouTube Shorts (≤60 s), Instagram Reels (≤90 s), TikTok (≤3 min) — all accept 9:16 1080×1920 MP4.

---

## Recommended workflow

```bash
# Step 1 — find the best moments (produces talk_clips.json)
python analyze_video.py my_talk.mp4 --clips 6 --duration 50 --model small

# Step 2 — review the JSON, optionally tweak timestamps, then export
python create_shorts.py my_talk.mp4 --clips-json my_talk_clips.json

# Or do it all in one command
python create_shorts.py my_talk.mp4 --auto --clips 6 --duration 50 --model small
```

---

## Whisper model guide

| Model | Speed | Accuracy | VRAM |
|-------|-------|----------|------|
| `tiny` | fastest | lowest | ~1 GB |
| `base` | fast | good | ~1 GB |
| `small` | moderate | better | ~2 GB |
| `medium` | slow | great | ~5 GB |
| `large` | slowest | best | ~10 GB |
