#!/usr/bin/env python3
"""
make_test_video.py — build a synthetic test video with known audio peaks.

Creates test_input/test_gameplay.mp4 (90 seconds, 1280x720, 30 fps):
  * Video: FFmpeg's testsrc2 pattern (moving shapes, like gameplay footage).
  * Audio: generated with the Python stdlib only (wave + math + random).
    Mostly quiet — a low 220 Hz hum at low volume — with loud bursts
    centred at ~20 s, ~50 s and ~75 s (noise + tones, like an explosion /
    crash / chase). The clipper should find those three peaks.

Usage:
    python make_test_video.py [--seconds 90] [--output test_input/test_gameplay.mp4]

Only needs: Python 3.10+ stdlib + FFmpeg on PATH. No extra packages.
"""
from __future__ import annotations

import argparse
import math
import random
import shutil
import subprocess
import sys
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "test_input" / "test_gameplay.mp4"

# Loud-burst centres (seconds) — keep these in sync with README.md.
BURSTS = (20.0, 50.0, 75.0)
BURST_HALF_WIDTH = 2.0  # burst lasts ~4 s (centre +/- 2 s)


def check_ffmpeg() -> None:
    if not shutil.which("ffmpeg"):
        print("ERROR: FFmpeg not found on PATH. Install it first (see README.md).",
              file=sys.stderr)
        sys.exit(1)


def build_audio_wav(wav_path: Path, seconds: float = 90.0,
                    sample_rate: int = 44100) -> None:
    """Write a mono 16-bit WAV: quiet hum + loud bursts at BURSTS."""
    rng = random.Random(42)  # deterministic, so the test is reproducible
    n = int(seconds * sample_rate)
    frames = bytearray()
    for i in range(n):
        t = i / sample_rate
        # Quiet base: soft 220 Hz hum + a little hiss.
        sample = 0.06 * math.sin(2 * math.pi * 220 * t)
        sample += 0.015 * rng.uniform(-1.0, 1.0)
        # Loud bursts: white noise + 440/880 Hz tones, smooth fade in/out.
        for centre in BURSTS:
            dt = t - centre
            if abs(dt) < BURST_HALF_WIDTH:
                # Cosine envelope: 0 at the edges, 1 in the middle.
                env = 0.5 * (1 + math.cos(math.pi * dt / BURST_HALF_WIDTH))
                burst = (
                    0.45 * rng.uniform(-1.0, 1.0)
                    + 0.25 * math.sin(2 * math.pi * 440 * t)
                    + 0.15 * math.sin(2 * math.pi * 880 * t)
                )
                sample += env * burst
        # Soft-clip to [-1, 1] and quantise to 16-bit.
        sample = max(-1.0, min(1.0, sample))
        frames += int(sample * 32767).to_bytes(2, "little", signed=True)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))


def build_video(out: Path, seconds: float = 90.0) -> Path:
    check_ffmpeg()
    out.parent.mkdir(parents=True, exist_ok=True)
    wav_path = out.with_suffix(".wav")
    print(f"Generating audio ({seconds:.0f}s, bursts at "
          f"{', '.join(f'~{b:.0f}s' for b in BURSTS)}) …")
    build_audio_wav(wav_path, seconds=seconds)

    print("Generating video with FFmpeg (testsrc2 + audio) …")
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i",
        f"testsrc2=size=1280x720:rate=30:duration={seconds}",
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-shortest", "-movflags", "+faststart",
        str(out),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    try:
        wav_path.unlink()
    except OSError:
        pass
    if result.returncode != 0:
        print(f"FFmpeg failed:\n{result.stderr[-2000:]}", file=sys.stderr)
        sys.exit(1)
    size_mb = out.stat().st_size / (1024 * 1024)
    print(f"✓ Wrote {out} ({size_mb:.1f} MB, {seconds:.0f}s, 1280x720)")
    try:
        shown = out.relative_to(HERE)
    except ValueError:  # output lives outside the project folder
        shown = out
    print(f"  Now try:  python local_video_clipper.py {shown} --num-clips 3 --clip-length 20 --output clips_test")
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build a synthetic test video for Local Video Clipper.")
    p.add_argument("--seconds", type=float, default=90.0, help="Length in seconds (default: 90)")
    p.add_argument("--output", default=str(DEFAULT_OUT), help="Output .mp4 path")
    args = p.parse_args(argv)
    build_video(Path(args.output), seconds=args.seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
