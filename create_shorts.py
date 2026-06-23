#!/usr/bin/env python3
"""
Script 2 — Create YouTube Shorts and Instagram Reels.

Takes a local video and either:
  a) A clips JSON produced by analyze_video.py  (--clips-json)
  b) Explicit time ranges                        (--segments "0:30-1:15,2:00-2:45")
  c) No input — runs analyze_video logic inline  (--auto)

For each clip it produces a vertical 9:16 video (1080×1920) with:
  • Centre crop  — keeps the subject in frame
  • Fade in/out  — smooth 0.4 s transitions at clip boundaries
  • Subtitles    — Whisper-generated SRT burned into the lower third
  • Loudness norm — consistent audio level across all clips
  • Safe-zone padding — text inset from edge so platform UI doesn't cover it

Usage:
    # Use JSON from analyze_video.py
    python create_shorts.py video.mp4 --clips-json video_clips.json

    # Provide timestamps manually
    python create_shorts.py video.mp4 --segments "1:05-2:00,5:30-6:15"

    # Fully automatic (analyze + export in one step)
    python create_shorts.py video.mp4 --auto --clips 5 --duration 45

    # No subtitles, no crop (keep original aspect)
    python create_shorts.py video.mp4 --clips-json clips.json --no-subtitles --no-crop
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FADE_DURATION = 0.4          # seconds for fade in/out
OUTPUT_W, OUTPUT_H = 1080, 1920   # 9:16

# Subtitle style — large, bold, drop-shadow, lower-third position
SUBTITLE_STYLE = (
    "FontName=Arial,"
    "FontSize=22,"
    "Bold=1,"
    "PrimaryColour=&H00FFFFFF,"    # white text
    "OutlineColour=&H00000000,"    # black outline
    "BackColour=&H80000000,"       # semi-transparent background box
    "Outline=2,"
    "Shadow=1,"
    "Alignment=2,"                 # bottom-centre
    "MarginV=120"                  # lift above bottom (safe zone for Reels UI)
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    result = subprocess.run(cmd, capture_output=True, text=True)
    if check and result.returncode != 0:
        sys.exit(f"ffmpeg error:\n{result.stderr[-2000:]}")
    return result


def parse_timestamp(ts: str) -> float:
    """Parse HH:MM:SS, MM:SS, or raw seconds to float."""
    ts = ts.strip()
    parts = ts.split(":")
    try:
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        return float(ts)
    except ValueError:
        sys.exit(f"Cannot parse timestamp: '{ts}'")


def parse_segments(segments_str: str) -> list[tuple[float, float]]:
    """Parse 'start-end,start-end,...' into list of (start, end) tuples."""
    results = []
    for seg in segments_str.split(","):
        seg = seg.strip()
        if not seg:
            continue
        if "-" not in seg:
            sys.exit(f"Segment must be 'start-end', got: '{seg}'")
        start_str, end_str = seg.rsplit("-", 1)
        results.append((parse_timestamp(start_str), parse_timestamp(end_str)))
    return results


def fmt_ts(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def get_video_duration(video_path: str) -> float:
    r = _run(["ffprobe", "-v", "error",
               "-show_entries", "format=duration",
               "-of", "default=noprint_wrappers=1:nokey=1", video_path])
    return float(r.stdout.strip())


# ---------------------------------------------------------------------------
# Subtitle generation
# ---------------------------------------------------------------------------

def generate_srt(video_path: str, start: float, end: float,
                 model_name: str, tmp_dir: str) -> str | None:
    """
    Extract audio for the clip, transcribe with Whisper, write an SRT file.
    Returns the SRT path or None on failure.
    """
    try:
        import whisper
    except ImportError:
        return None

    wav = os.path.join(tmp_dir, "clip_audio.wav")
    _run(["ffmpeg", "-y", "-ss", str(start), "-to", str(end),
          "-i", video_path, "-ac", "1", "-ar", "16000", "-vn",
          wav, "-loglevel", "error"], check=False)

    if not os.path.exists(wav):
        return None

    try:
        model = whisper.load_model(model_name)
        result = model.transcribe(wav, word_timestamps=False, verbose=False)
    except Exception:
        return None

    srt_path = os.path.join(tmp_dir, "subtitles.srt")
    with open(srt_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(result.get("segments", []), 1):
            seg_start = seg["start"]
            seg_end = seg["end"]
            text = seg["text"].strip()
            f.write(f"{i}\n")
            f.write(f"{_srt_ts(seg_start)} --> {_srt_ts(seg_end)}\n")
            f.write(f"{text}\n\n")

    return srt_path if os.path.exists(srt_path) else None


def _srt_ts(s: float) -> str:
    ms = int((s % 1) * 1000)
    m, sec = divmod(int(s), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


# ---------------------------------------------------------------------------
# Clip export
# ---------------------------------------------------------------------------

def export_clip(
    video_path: str,
    start: float,
    end: float,
    output_path: str,
    vertical_crop: bool,
    add_subtitles: bool,
    srt_path: str | None,
    padding: float = 0.3,
) -> None:
    """Export one clip with crop, fade, subtitles, and loudness normalisation."""
    clip_start = max(0.0, start - padding)
    clip_duration = (end - start) + padding * 2
    fade_out_start = clip_duration - FADE_DURATION

    # ---- Build video filter chain ----------------------------------------
    vf_parts: list[str] = []

    if vertical_crop:
        # Centre-crop to 9:16, then scale to 1080×1920
        vf_parts.append(
            f"crop=ih*9/16:ih:(iw-ih*9/16)/2:0,"
            f"scale={OUTPUT_W}:{OUTPUT_H}:force_original_aspect_ratio=decrease,"
            f"pad={OUTPUT_W}:{OUTPUT_H}:(ow-iw)/2:(oh-ih)/2:black"
        )

    # Fades
    vf_parts.append(f"fade=t=in:st=0:d={FADE_DURATION}")
    vf_parts.append(f"fade=t=out:st={fade_out_start:.3f}:d={FADE_DURATION}")

    # Subtitles (burned-in ASS/SRT)
    if add_subtitles and srt_path and os.path.exists(srt_path):
        escaped = srt_path.replace("\\", "/").replace(":", "\\:")
        vf_parts.append(
            f"subtitles='{escaped}':force_style='{SUBTITLE_STYLE}'"
        )

    vf = ",".join(vf_parts) if vf_parts else None

    # ---- Audio filter chain ----------------------------------------------
    af_parts = [
        f"afade=t=in:st=0:d={FADE_DURATION}",
        f"afade=t=out:st={fade_out_start:.3f}:d={FADE_DURATION}",
        "loudnorm=I=-16:TP=-1.5:LRA=11",   # EBU R128 normalisation
    ]
    af = ",".join(af_parts)

    # ---- Build command ---------------------------------------------------
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(clip_start),
        "-i", video_path,
        "-t", str(clip_duration),
    ]
    if vf:
        cmd += ["-vf", vf]
    cmd += [
        "-af", af,
        "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart",   # web-optimised MP4 atom placement
        output_path,
        "-loglevel", "error",
    ]
    _run(cmd)


# ---------------------------------------------------------------------------
# Auto-analyze fallback
# ---------------------------------------------------------------------------

def auto_analyze(video_path: str, n_clips: int, duration: float,
                 whisper_model: str, no_whisper: bool) -> list[tuple[float, float, str]]:
    """Run analyze_video logic inline and return (start, end, transcript) tuples."""
    # Import from sibling script
    script_dir = Path(__file__).parent
    sys.path.insert(0, str(script_dir))
    try:
        from analyze_video import (
            get_video_duration, analyze_audio_energy, detect_scene_changes,
            extract_audio, transcribe, build_speech_index, slide_windows,
            select_clips,
        )
    except ImportError:
        sys.exit("analyze_video.py not found. Place it in the same directory.")

    print("[auto] Probing video...")
    total = get_video_duration(video_path)

    print("[auto] Analyzing audio & scene signals...")
    audio_samples = analyze_audio_energy(video_path)
    scene_cuts = detect_scene_changes(video_path)

    speech_index = []
    if not no_whisper:
        print("[auto] Transcribing with Whisper...")
        with tempfile.TemporaryDirectory() as td:
            wav = os.path.join(td, "a.wav")
            extract_audio(video_path, wav)
            segs = transcribe(wav, whisper_model)
        speech_index = build_speech_index(segs)

    windows = slide_windows(total, duration)
    clips = select_clips(windows, audio_samples, scene_cuts, speech_index,
                         not no_whisper, n_clips)
    return [(c.start, c.end, c.transcript) for c in clips]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export vertical Shorts/Reels clips with subtitles and transitions."
    )
    parser.add_argument("video", help="Path to the input video file")

    src = parser.add_mutually_exclusive_group()
    src.add_argument("--clips-json", metavar="PATH",
                     help="JSON file from analyze_video.py")
    src.add_argument("--segments", metavar="\"START-END,...\"",
                     help="Manual time ranges, e.g. \"0:30-1:15,3:00-3:45\"")
    src.add_argument("--auto", action="store_true",
                     help="Run analysis automatically (no pre-computed JSON needed)")

    parser.add_argument("--clips", type=int, default=5,
                        help="Clips to extract when using --auto (default: 5)")
    parser.add_argument("--duration", type=float, default=45.0,
                        help="Target clip duration for --auto (default: 45s)")
    parser.add_argument("--model", default="base",
                        choices=["tiny", "base", "small", "medium", "large"],
                        help="Whisper model for subtitles and --auto (default: base)")
    parser.add_argument("--no-subtitles", action="store_true",
                        help="Skip subtitle generation")
    parser.add_argument("--no-whisper", action="store_true",
                        help="Disable Whisper entirely (no subtitles, no speech analysis)")
    parser.add_argument("--no-crop", action="store_true",
                        help="Keep original aspect ratio (skip 9:16 crop)")
    parser.add_argument("--output-dir", default="shorts",
                        help="Output folder (default: ./shorts)")
    parser.add_argument("--padding", type=float, default=0.3,
                        help="Extra seconds added before/after each clip (default: 0.3)")
    args = parser.parse_args()

    video_path = Path(args.video).resolve()
    if not video_path.exists():
        sys.exit(f"File not found: {video_path}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    add_subtitles = not args.no_subtitles and not args.no_whisper

    # ---- Collect clip segments -------------------------------------------
    clip_segments: list[tuple[float, float, str]] = []

    if args.clips_json:
        data = json.loads(Path(args.clips_json).read_text())
        for c in data["clips"]:
            clip_segments.append((c["start"], c["end"], c.get("transcript", "")))
        print(f"Loaded {len(clip_segments)} clips from {args.clips_json}")

    elif args.segments:
        for start, end in parse_segments(args.segments):
            clip_segments.append((start, end, ""))
        print(f"Using {len(clip_segments)} manual segment(s)")

    elif args.auto:
        print("Running automatic video analysis...")
        clip_segments = auto_analyze(
            str(video_path), args.clips, args.duration,
            args.model, args.no_whisper,
        )
        print(f"Found {len(clip_segments)} clips\n")

    else:
        parser.error("Provide one of: --clips-json, --segments, or --auto")

    if not clip_segments:
        sys.exit("No clips to export.")

    # ---- Export each clip -----------------------------------------------
    print(f"\nExporting {len(clip_segments)} clip(s) → {output_dir.resolve()}\n")

    with tempfile.TemporaryDirectory() as tmp_dir:
        # Load Whisper once for subtitles (avoids reloading per clip)
        whisper_model_obj = None
        if add_subtitles:
            try:
                import whisper as _whisper
                print(f"Loading Whisper '{args.model}' for subtitle generation...")
                whisper_model_obj = _whisper.load_model(args.model)
            except ImportError:
                print("Warning: openai-whisper not installed, subtitles skipped.")
                add_subtitles = False

        for i, (start, end, transcript) in enumerate(clip_segments, 1):
            duration = end - start
            print(f"  [{i}/{len(clip_segments)}] {fmt_ts(start)} → {fmt_ts(end)} ({duration:.1f}s)")

            # Generate per-clip SRT
            srt_path = None
            if add_subtitles:
                clip_tmp = os.path.join(tmp_dir, f"clip_{i}")
                os.makedirs(clip_tmp, exist_ok=True)

                # Extract clip audio
                wav = os.path.join(clip_tmp, "audio.wav")
                _run(["ffmpeg", "-y", "-ss", str(start), "-to", str(end),
                      "-i", str(video_path), "-ac", "1", "-ar", "16000", "-vn",
                      wav, "-loglevel", "error"], check=False)

                if os.path.exists(wav) and whisper_model_obj is not None:
                    try:
                        result = whisper_model_obj.transcribe(wav, verbose=False)
                        srt_path = os.path.join(clip_tmp, "subs.srt")
                        with open(srt_path, "w", encoding="utf-8") as f:
                            for j, seg in enumerate(result.get("segments", []), 1):
                                f.write(f"{j}\n")
                                f.write(f"{_srt_ts(seg['start'])} --> {_srt_ts(seg['end'])}\n")
                                f.write(f"{seg['text'].strip()}\n\n")
                        print(f"         Subtitles: {len(result.get('segments', []))} lines")
                    except Exception as e:
                        print(f"         Subtitle generation failed: {e}")
                        srt_path = None

            stem = video_path.stem
            out_file = output_dir / f"{stem}_short{i:02d}.mp4"
            export_clip(
                str(video_path),
                start, end,
                str(out_file),
                vertical_crop=not args.no_crop,
                add_subtitles=add_subtitles,
                srt_path=srt_path,
                padding=args.padding,
            )

            size_mb = os.path.getsize(out_file) / 1024 / 1024
            print(f"         Saved: {out_file.name} ({size_mb:.1f} MB)")
            if transcript:
                preview = transcript[:90].replace("\n", " ")
                print(f"         \"{preview}{'...' if len(transcript) > 90 else ''}\"")
            print()

    print(f"Done! {len(clip_segments)} short(s) saved to: {output_dir.resolve()}")
    print()
    print("Platform specs:")
    print("  YouTube Shorts — upload as-is, max 60s, vertical 9:16 ✓")
    print("  Instagram Reels — upload as-is, max 90s, vertical 9:16 ✓")
    print("  TikTok          — upload as-is, max 3 min, vertical 9:16 ✓")


if __name__ == "__main__":
    main()
