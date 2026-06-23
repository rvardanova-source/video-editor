#!/usr/bin/env python3
"""
Video clip extractor for YouTube Shorts and Instagram Reels.

Analyzes a long video using Whisper speech transcription, scores segments
by engagement signals (keyword density, speech pace, sentiment words),
then exports the top clips in vertical 9:16 format.

Usage:
    python clip_extractor.py <video_path_or_url> [options]
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

YOUTUBE_URL_RE = re.compile(r"(https?://)?(www\.)?(youtube\.com|youtu\.be)/")


def download_youtube(url: str, output_dir: str) -> str:
    """Download a YouTube video with yt-dlp, return the local file path."""
    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        sys.exit("yt-dlp not installed. Run: pip install yt-dlp")

    out_template = os.path.join(output_dir, "%(title)s.%(ext)s")
    cmd = [
        "yt-dlp",
        "--format", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "--merge-output-format", "mp4",
        "--output", out_template,
        "--print", "after_move:filepath",
        "--no-playlist",
        url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"yt-dlp download failed:\n{result.stderr}")
    filepath = result.stdout.strip().splitlines()[-1]
    return filepath


# Words that signal high-engagement moments
ENGAGEMENT_KEYWORDS = {
    # Excitement / reaction
    "amazing", "incredible", "unbelievable", "wow", "insane", "crazy",
    "shocking", "mind-blowing", "never", "ever", "always", "secret",
    "revealed", "truth", "actually", "real", "fake", "lie", "wrong",
    "mistake", "surprised", "surprised", "unexpected",
    # Story beats
    "suddenly", "then", "but", "however", "wait", "listen", "important",
    "crucial", "key", "biggest", "best", "worst", "most", "least",
    # Direct address
    "you", "your", "we", "our", "everybody", "nobody", "anyone",
    # Numbers / stats
    "percent", "%", "million", "billion", "thousand", "number",
    # Questions
    "why", "how", "what", "when", "who", "did you",
}

# Filler / low-value words to deprioritize
FILLER_WORDS = {"um", "uh", "like", "you know", "basically", "literally", "sort of", "kind of"}

SHORTS_DURATION_MAX = 60   # seconds
REELS_DURATION_MAX = 90    # seconds


@dataclass
class Segment:
    start: float
    end: float
    text: str
    score: float = 0.0

    @property
    def duration(self) -> float:
        return self.end - self.start


def extract_audio(video_path: str, output_path: str) -> None:
    """Extract mono 16kHz audio from video for Whisper."""
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-ac", "1", "-ar", "16000", "-vn",
        output_path, "-loglevel", "error"
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg audio extraction failed:\n{result.stderr}")


def transcribe(audio_path: str, model_name: str = "base") -> list[dict]:
    """Run Whisper transcription and return word-level segments."""
    import whisper
    print(f"[1/4] Loading Whisper model '{model_name}'...")
    model = whisper.load_model(model_name)
    print("[2/4] Transcribing audio (this may take a while)...")
    result = model.transcribe(audio_path, word_timestamps=True, verbose=False)
    return result.get("segments", [])


def score_segment(words: list[str], duration: float) -> float:
    """
    Score a group of transcript words.
    Higher = more engaging for Shorts/Reels.
    """
    if duration <= 0 or not words:
        return 0.0

    text_lower = " ".join(words).lower()
    word_list = re.findall(r"\b\w+\b", text_lower)

    if not word_list:
        return 0.0

    # Words per second — too slow or too fast is bad
    wps = len(word_list) / duration
    pace_score = 1.0 - abs(wps - 2.5) / 2.5  # sweet spot ~2.5 w/s
    pace_score = max(0.0, pace_score)

    # Engagement keyword density
    keyword_hits = sum(1 for w in word_list if w in ENGAGEMENT_KEYWORDS)
    keyword_score = min(keyword_hits / max(len(word_list), 1) * 10, 1.0)

    # Sentence completeness — prefer segments ending with . ? !
    ends_cleanly = 1.0 if text_lower.rstrip().endswith((".", "?", "!", "...")) else 0.5

    # Penalize filler-heavy segments
    filler_hits = sum(1 for w in word_list if w in FILLER_WORDS)
    filler_penalty = max(0.0, 1.0 - filler_hits / max(len(word_list), 1) * 5)

    return (pace_score * 0.3 + keyword_score * 0.5 + ends_cleanly * 0.1 + filler_penalty * 0.1)


def build_clips(
    whisper_segments: list[dict],
    target_duration: float,
    top_n: int,
) -> list[Segment]:
    """
    Slide a window over transcript segments to find the highest-scoring
    contiguous spans of approximately `target_duration` seconds.
    """
    # Flatten to (start, end, words) per whisper segment
    flat: list[tuple[float, float, list[str]]] = []
    for seg in whisper_segments:
        words = [w["word"].strip() for w in seg.get("words", []) if w.get("word")]
        if not words:
            words = re.findall(r"\b\w+\b", seg.get("text", ""))
        flat.append((seg["start"], seg["end"], words))

    if not flat:
        return []

    # Sliding window: grow right until duration >= target, then score and slide left
    candidates: list[Segment] = []
    n = len(flat)
    left = 0
    while left < n:
        right = left
        span_words: list[str] = []
        while right < n and (flat[right][1] - flat[left][0]) < target_duration:
            span_words.extend(flat[right][2])
            right += 1

        if right == left:
            left += 1
            continue

        start = flat[left][0]
        end = flat[right - 1][1]
        duration = end - start
        if duration < target_duration * 0.4:
            left += 1
            continue

        score = score_segment(span_words, duration)
        candidates.append(Segment(start=start, end=end, text=" ".join(span_words), score=score))
        left += 1

    if not candidates:
        return []

    # Sort by score, then greedily pick non-overlapping clips
    candidates.sort(key=lambda s: s.score, reverse=True)
    selected: list[Segment] = []
    for cand in candidates:
        # Check overlap with already-selected clips
        overlap = any(
            not (cand.end <= sel.start or cand.start >= sel.end)
            for sel in selected
        )
        if not overlap:
            selected.append(cand)
        if len(selected) >= top_n:
            break

    # Sort chronologically for output
    selected.sort(key=lambda s: s.start)
    return selected


def export_clip(
    video_path: str,
    clip: Segment,
    output_path: str,
    vertical: bool,
    padding: float = 0.5,
) -> None:
    """Export a single clip from the source video using ffmpeg."""
    start = max(0.0, clip.start - padding)
    duration = clip.duration + padding * 2

    vf_filters = []
    if vertical:
        # Centre-crop to 9:16 from the source (assumes 16:9 input)
        vf_filters.append(
            "crop=ih*9/16:ih:(iw-ih*9/16)/2:0,"
            "scale=1080:1920:force_original_aspect_ratio=decrease,"
            "pad=1080:1920:(ow-iw)/2:(oh-ih)/2"
        )

    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start),
        "-i", video_path,
        "-t", str(duration),
    ]
    if vf_filters:
        cmd += ["-vf", ",".join(vf_filters)]
    cmd += [
        "-c:v", "libx264", "-crf", "18", "-preset", "fast",
        "-c:a", "aac", "-b:a", "192k",
        output_path, "-loglevel", "error"
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg clip export failed for {output_path}:\n{result.stderr}")


def format_timestamp(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract the best moments from a long video for Shorts/Reels."
    )
    parser.add_argument("video", help="Path to the input video file")
    parser.add_argument(
        "--model", default="base",
        choices=["tiny", "base", "small", "medium", "large"],
        help="Whisper model size (larger = more accurate, slower). Default: base",
    )
    parser.add_argument(
        "--clips", type=int, default=5,
        help="Number of clips to extract. Default: 5",
    )
    parser.add_argument(
        "--duration", type=float, default=45.0,
        help="Target clip duration in seconds (15–90). Default: 45",
    )
    parser.add_argument(
        "--format", choices=["shorts", "reels", "both"], default="both",
        help="Output format. 'shorts' and 'reels' both produce vertical 9:16 video. Default: both",
    )
    parser.add_argument(
        "--output-dir", default="clips",
        help="Directory to save extracted clips. Default: ./clips",
    )
    parser.add_argument(
        "--no-vertical", action="store_true",
        help="Keep original aspect ratio instead of cropping to 9:16",
    )
    parser.add_argument(
        "--save-transcript", action="store_true",
        help="Save the full Whisper transcript as JSON alongside the clips",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if YOUTUBE_URL_RE.match(args.video):
        print(f"[0/4] Downloading YouTube video...")
        video_file = download_youtube(args.video, str(output_dir))
        video_path = Path(video_file).resolve()
        print(f"      Downloaded: {video_path.name}")
    else:
        video_path = Path(args.video).resolve()
        if not video_path.exists():
            sys.exit(f"Error: video file not found: {video_path}")

    max_duration = REELS_DURATION_MAX if args.format == "reels" else SHORTS_DURATION_MAX
    target_duration = min(args.duration, max_duration)

    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = os.path.join(tmpdir, "audio.wav")

        print(f"[1/4] Extracting audio from: {video_path.name}")
        extract_audio(str(video_path), audio_path)

        whisper_segments = transcribe(audio_path, args.model)

        if args.save_transcript:
            transcript_path = output_dir / f"{video_path.stem}_transcript.json"
            transcript_path.write_text(json.dumps(whisper_segments, indent=2))
            print(f"      Transcript saved: {transcript_path}")

        print(f"[3/4] Scoring segments (target clip length: {target_duration}s)...")
        clips = build_clips(whisper_segments, target_duration, args.clips)

        if not clips:
            sys.exit("No suitable clips found. Try a smaller --duration or different model.")

        print(f"      Found {len(clips)} clip(s):\n")
        for i, clip in enumerate(clips, 1):
            print(
                f"  Clip {i:02d} | {format_timestamp(clip.start)} → {format_timestamp(clip.end)} "
                f"({clip.duration:.1f}s) | score={clip.score:.3f}"
            )
            preview = clip.text[:120].replace("\n", " ")
            print(f"           \"{preview}{'...' if len(clip.text) > 120 else ''}\"")
            print()

        print("[4/4] Exporting clips...")
        formats = (["shorts", "reels"] if args.format == "both" else [args.format])
        vertical = not args.no_vertical

        for i, clip in enumerate(clips, 1):
            for fmt in formats:
                filename = f"{video_path.stem}_clip{i:02d}_{fmt}.mp4"
                out_path = str(output_dir / filename)
                export_clip(str(video_path), clip, out_path, vertical=vertical)
                size_mb = os.path.getsize(out_path) / 1024 / 1024
                print(f"  Saved: {filename} ({size_mb:.1f} MB)")

    print(f"\nDone! {len(clips) * len(formats)} clip(s) saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
