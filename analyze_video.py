#!/usr/bin/env python3
"""
Script 1 — Video analysis and best-moment detection.

Identifies the most dynamic, energetic, and interesting scenes in a long
video using three complementary signals:

  1. Scene change frequency  — clusters of rapid cuts = high action
  2. Audio energy / loudness — peaks signal applause, laughter, emphasis
  3. Speech content          — Whisper transcription finds engaging phrases

Outputs a JSON file listing the top clip windows with start/end timestamps,
scores, and transcript previews. That JSON is consumed by create_shorts.py.

Usage:
    python analyze_video.py <video_path> [options]
    python analyze_video.py lecture.mp4 --clips 8 --duration 50
    python analyze_video.py podcast.mp4 --duration 30 --no-whisper
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Engagement signal weights (must sum to 1.0)
# ---------------------------------------------------------------------------
W_AUDIO   = 0.40   # loudness peaks are usually the strongest signal
W_SCENE   = 0.25   # cut density signals action
W_SPEECH  = 0.35   # transcript keywords (skipped when --no-whisper)

ENGAGEMENT_KEYWORDS = {
    "amazing", "incredible", "unbelievable", "wow", "insane", "crazy",
    "shocking", "secret", "revealed", "truth", "actually", "real", "fake",
    "lie", "wrong", "mistake", "surprised", "unexpected", "never", "ever",
    "always", "suddenly", "but", "however", "wait", "listen", "important",
    "crucial", "key", "biggest", "best", "worst", "most", "least",
    "you", "your", "we", "our", "everybody", "nobody", "anyone",
    "percent", "million", "billion", "thousand",
    "why", "how", "what", "when", "who",
}

FILLER_WORDS = {"um", "uh", "like", "basically", "literally", "sort of", "kind of"}


@dataclass
class Clip:
    index: int
    start: float
    end: float
    duration: float
    score: float
    audio_score: float
    scene_score: float
    speech_score: float
    transcript: str = ""
    signals: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# ffmpeg helpers
# ---------------------------------------------------------------------------

def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    result = subprocess.run(cmd, capture_output=True, text=True)
    if check and result.returncode != 0:
        sys.exit(f"Command failed: {' '.join(cmd)}\n{result.stderr}")
    return result


def get_video_duration(video_path: str) -> float:
    result = _run([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path,
    ])
    return float(result.stdout.strip())


def extract_audio(video_path: str, out_wav: str) -> None:
    _run(["ffmpeg", "-y", "-i", video_path,
          "-ac", "1", "-ar", "16000", "-vn", out_wav, "-loglevel", "error"])


# ---------------------------------------------------------------------------
# Signal 1: Audio energy
# Returns a list of (time_seconds, loudness_dB) sampled every ~0.5 s
# ---------------------------------------------------------------------------

def analyze_audio_energy(video_path: str) -> list[tuple[float, float]]:
    """Use ffmpeg astats to sample RMS loudness over time."""
    result = _run([
        "ffmpeg", "-i", video_path,
        "-af", "astats=metadata=1:reset=1,ametadata=print:key=lavfi.astats.Overall.RMS_level:file=-",
        "-f", "null", "-",
    ], check=False)

    samples: list[tuple[float, float]] = []
    time_val = None
    for line in result.stderr.splitlines():
        if line.startswith("pts_time:"):
            try:
                time_val = float(line.split(":")[1])
            except ValueError:
                pass
        elif "lavfi.astats.Overall.RMS_level=" in line:
            try:
                db = float(line.split("=")[1])
                if time_val is not None and db > -120:
                    samples.append((time_val, db))
                    time_val = None
            except ValueError:
                pass
    return samples


def score_audio_windows(
    samples: list[tuple[float, float]],
    window_start: float,
    window_end: float,
) -> float:
    """Average normalised loudness within a window. Returns 0–1."""
    if not samples:
        return 0.0
    vals = [db for t, db in samples if window_start <= t < window_end]
    if not vals:
        return 0.0
    # Typical speech is -20 to -10 dB; silence is -60+
    avg = sum(vals) / len(vals)
    return max(0.0, min(1.0, (avg + 60) / 50))  # map [-60, -10] → [0, 1]


# ---------------------------------------------------------------------------
# Signal 2: Scene change frequency
# Returns a list of timestamps where scene cuts were detected
# ---------------------------------------------------------------------------

def detect_scene_changes(video_path: str, threshold: float = 0.35) -> list[float]:
    result = _run([
        "ffmpeg", "-i", video_path,
        "-vf", f"select='gt(scene,{threshold})',metadata=print:file=-",
        "-an", "-f", "null", "-",
    ], check=False)

    cuts: list[float] = []
    for line in result.stderr.splitlines():
        if "pts_time:" in line:
            try:
                t = float(line.split("pts_time:")[1].split()[0])
                cuts.append(t)
            except (ValueError, IndexError):
                pass
    return cuts


def score_scene_windows(
    cuts: list[float],
    window_start: float,
    window_end: float,
    duration: float,
) -> float:
    """Cuts per second in the window, normalised to 0–1."""
    if duration <= 0:
        return 0.0
    count = sum(1 for t in cuts if window_start <= t < window_end)
    cuts_per_sec = count / duration
    return min(1.0, cuts_per_sec / 2.0)   # 2+ cuts/s → score 1.0


# ---------------------------------------------------------------------------
# Signal 3: Speech content via Whisper
# ---------------------------------------------------------------------------

def transcribe(audio_path: str, model_name: str) -> list[dict]:
    import whisper
    print(f"  Loading Whisper '{model_name}' model...")
    model = whisper.load_model(model_name)
    result = model.transcribe(audio_path, word_timestamps=True, verbose=False)
    return result.get("segments", [])


def build_speech_index(segments: list[dict]) -> list[tuple[float, float, list[str]]]:
    """Flatten Whisper segments into (start, end, words) tuples."""
    index = []
    for seg in segments:
        words = [w["word"].strip() for w in seg.get("words", []) if w.get("word")]
        if not words:
            words = re.findall(r"\b\w+\b", seg.get("text", ""))
        index.append((seg["start"], seg["end"], words))
    return index


def score_speech_window(
    speech_index: list[tuple[float, float, list[str]]],
    window_start: float,
    window_end: float,
    duration: float,
) -> tuple[float, str]:
    """Return (score 0–1, transcript text) for a window."""
    if not speech_index or duration <= 0:
        return 0.0, ""

    words: list[str] = []
    for start, end, w in speech_index:
        if start >= window_end:
            break
        if end > window_start:
            words.extend(w)

    if not words:
        return 0.0, ""

    text_lower = " ".join(words).lower()
    word_list = re.findall(r"\b\w+\b", text_lower)

    wps = len(word_list) / duration
    pace_score = max(0.0, 1.0 - abs(wps - 2.5) / 2.5)

    kw_hits = sum(1 for w in word_list if w in ENGAGEMENT_KEYWORDS)
    kw_score = min(1.0, kw_hits / max(len(word_list), 1) * 10)

    filler_hits = sum(1 for w in word_list if w in FILLER_WORDS)
    filler_penalty = max(0.0, 1.0 - filler_hits / max(len(word_list), 1) * 5)

    score = pace_score * 0.3 + kw_score * 0.5 + filler_penalty * 0.2
    return score, " ".join(words)


# ---------------------------------------------------------------------------
# Window sliding and clip selection
# ---------------------------------------------------------------------------

def slide_windows(
    total_duration: float,
    window_size: float,
    step: float = 5.0,
) -> list[tuple[float, float]]:
    windows = []
    start = 0.0
    while start + window_size <= total_duration:
        windows.append((start, start + window_size))
        start += step
    if not windows:
        windows.append((0.0, total_duration))
    return windows


def select_clips(
    windows: list[tuple[float, float]],
    audio_samples: list[tuple[float, float]],
    scene_cuts: list[float],
    speech_index: list[tuple[float, float, list[str]]],
    use_speech: bool,
    top_n: int,
) -> list[Clip]:
    scored = []
    for ws, we in windows:
        dur = we - ws
        a = score_audio_windows(audio_samples, ws, we)
        s = score_scene_windows(scene_cuts, ws, we, dur)

        if use_speech:
            sp, text = score_speech_window(speech_index, ws, we, dur)
            total = W_AUDIO * a + W_SCENE * s + W_SPEECH * sp
        else:
            # Redistribute speech weight equally between the other two
            sp, text = 0.0, ""
            w_a = W_AUDIO + W_SPEECH / 2
            w_s = W_SCENE + W_SPEECH / 2
            total = w_a * a + w_s * s

        scored.append((total, a, s, sp, text, ws, we))

    scored.sort(key=lambda x: x[0], reverse=True)

    selected: list[tuple] = []
    for item in scored:
        total, a, s, sp, text, ws, we = item
        overlap = any(not (we <= sel[6] or ws >= sel[5]) for sel in selected)
        if not overlap:
            selected.append(item)
        if len(selected) >= top_n:
            break

    selected.sort(key=lambda x: x[5])   # chronological

    clips = []
    for i, (total, a, s, sp, text, ws, we) in enumerate(selected, 1):
        clips.append(Clip(
            index=i,
            start=ws,
            end=we,
            duration=we - ws,
            score=round(total, 4),
            audio_score=round(a, 4),
            scene_score=round(s, 4),
            speech_score=round(sp, 4),
            transcript=text[:300],
        ))
    return clips


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def fmt_ts(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze a video and find the best moments for Shorts/Reels."
    )
    parser.add_argument("video", help="Path to the input video file")
    parser.add_argument("--clips", type=int, default=5,
                        help="Number of clips to find (default: 5)")
    parser.add_argument("--duration", type=float, default=45.0,
                        help="Target clip length in seconds (default: 45)")
    parser.add_argument("--step", type=float, default=5.0,
                        help="Sliding window step size in seconds (default: 5)")
    parser.add_argument("--model", default="base",
                        choices=["tiny", "base", "small", "medium", "large"],
                        help="Whisper model (default: base)")
    parser.add_argument("--no-whisper", action="store_true",
                        help="Skip speech analysis (faster, audio+scene only)")
    parser.add_argument("--output", default=None,
                        help="JSON output path (default: <video_stem>_clips.json)")
    args = parser.parse_args()

    video_path = Path(args.video).resolve()
    if not video_path.exists():
        sys.exit(f"File not found: {video_path}")

    out_json = Path(args.output) if args.output else video_path.parent / f"{video_path.stem}_clips.json"
    use_speech = not args.no_whisper

    print(f"\nAnalyzing: {video_path.name}")
    print(f"  Signals: audio={'yes'} | scene={'yes'} | speech={'yes' if use_speech else 'no (--no-whisper)'}\n")

    print("[1/4] Probing video duration...")
    total_duration = get_video_duration(str(video_path))
    print(f"      Duration: {fmt_ts(total_duration)} ({total_duration:.1f}s)")

    print("[2/4] Analyzing audio energy & scene changes...")
    audio_samples = analyze_audio_energy(str(video_path))
    scene_cuts = detect_scene_changes(str(video_path))
    print(f"      Audio samples: {len(audio_samples)} | Scene cuts: {len(scene_cuts)}")

    speech_index: list[tuple[float, float, list[str]]] = []
    if use_speech:
        print("[3/4] Transcribing speech with Whisper...")
        with tempfile.TemporaryDirectory() as tmpdir:
            wav = os.path.join(tmpdir, "audio.wav")
            extract_audio(str(video_path), wav)
            segments = transcribe(wav, args.model)
        speech_index = build_speech_index(segments)
        print(f"      Transcribed {len(segments)} segments")
    else:
        print("[3/4] Skipping speech transcription (--no-whisper)")

    print(f"[4/4] Scoring windows (size={args.duration}s, step={args.step}s)...")
    windows = slide_windows(total_duration, args.duration, args.step)
    clips = select_clips(windows, audio_samples, scene_cuts, speech_index,
                         use_speech, args.clips)

    print(f"\n{'─'*60}")
    print(f"  Found {len(clips)} clip(s):\n")
    for clip in clips:
        print(f"  #{clip.index:02d} | {fmt_ts(clip.start)} → {fmt_ts(clip.end)} "
              f"({clip.duration:.0f}s) | score={clip.score:.3f} "
              f"[audio={clip.audio_score:.2f} scene={clip.scene_score:.2f} speech={clip.speech_score:.2f}]")
        if clip.transcript:
            preview = clip.transcript[:100].replace("\n", " ")
            print(f"       \"{preview}{'...' if len(clip.transcript) > 100 else ''}\"")
    print(f"{'─'*60}\n")

    result = {
        "source_video": str(video_path),
        "total_duration": total_duration,
        "clips": [asdict(c) for c in clips],
    }
    out_json.write_text(json.dumps(result, indent=2))
    print(f"Results saved to: {out_json}")
    print(f"\nNext step — export Shorts/Reels:\n"
          f"  python create_shorts.py {video_path} --clips-json {out_json}\n")


if __name__ == "__main__":
    main()
