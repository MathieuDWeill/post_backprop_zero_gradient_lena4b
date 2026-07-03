#!/usr/bin/env python3
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "video_pack"
SLIDES = OUT / "slides"
MP4 = OUT / "lena4b_kaggle_video.mp4"


def write_texts() -> None:
    (OUT / "README.md").write_text("""# LENA-4B Video Pack

Run `python video_pack/make_video_assets.py` to regenerate slides and the thumbnail. Run `python video_pack/make_video.py` to attempt MP4 assembly. If the video is silent, record the voiceover with the script and combine it in CapCut, Canva, OBS, or ffmpeg.
""", encoding="utf-8")
    (OUT / "recording_guide.md").write_text("""# Recording Guide

1. Open `script_voiceover.md`.
2. Record narration with Edge Read Aloud, CapCut, Canva, OBS, or any local recorder.
3. Keep the final duration between 3 and 5 minutes.
4. Align narration to the generated slides.
5. Export as MP4 and upload to YouTube as public or unlisted.
""", encoding="utf-8")
    (OUT / "youtube_title_description_tags.md").write_text("""# YouTube Metadata

Title:
LENA-4B: Auditable Zero-Gradient Local Learning for Post-Backprop AI

Description:
Technical walkthrough of LENA-4B, an auditable Kaggle research submission using local energy updates, memory-first training, no pretrained weights, and strict anti-backprop audit guards.

Links:
- GitHub: https://github.com/<username>/<repo>
- Kaggle Notebook: https://www.kaggle.com/code/<username>/<notebook>
- Kaggle Writeup: https://www.kaggle.com/competitions/the-post-backprop-challenge-zero-gradient-learning-for-efficiency/writeups/lena-4b-local-energy-no-backprop-learning

Tags:
post-backprop, zero-gradient learning, local learning, Kaggle, LENA-4B, machine learning research, energy-based learning

Pinned comment:
Final benchmark scores should be read from the executed Kaggle notebook logs.

Kaggle Media Gallery text:
Technical walkthrough of LENA-4B, an auditable zero-gradient research submission using local energy updates, memory-first training, and strict anti-backprop audit guards.
""", encoding="utf-8")
    (OUT / "kaggle_media_caption.txt").write_text("Technical walkthrough of LENA-4B, an auditable zero-gradient research submission using local energy updates, memory-first training, and strict anti-backprop audit guards.\n", encoding="utf-8")
    (OUT / "FINAL_VIDEO_CHECKLIST.md").write_text("""# Final Video Checklist

- Generate slides.
- Generate MP4.
- Verify duration is 3-5 minutes.
- Add voiceover if the generated video is silent.
- Upload to YouTube as unlisted or public.
- Copy the YouTube link into Kaggle Media Gallery.
- Verify absence of unmeasured benchmark claims.
""", encoding="utf-8")


def main() -> int:
    OUT.mkdir(exist_ok=True)
    write_texts()
    slides = sorted(SLIDES.glob("slide_*.png"))
    if not slides:
        raise SystemExit("No slides found. Run video_pack/make_video_assets.py first.")
    ffmpeg = shutil.which("ffmpeg")
    concat = OUT / "slides_concat.txt"
    seconds_per_slide = 24
    lines: list[str] = []
    for slide in slides:
        lines.append(f"file '{slide}'")
        lines.append(f"duration {seconds_per_slide}")
    lines.append(f"file '{slides[-1]}'")
    concat.write_text("\n".join(lines) + "\n", encoding="utf-8")
    command = (
        f"ffmpeg -y -f concat -safe 0 -i '{concat}' "
        f"-vf 'scale=1920:1080,format=yuv420p' -r 30 -t {len(slides) * seconds_per_slide} '{MP4}'"
    )
    (OUT / "ffmpeg_command.txt").write_text(command + "\n", encoding="utf-8")
    if not ffmpeg:
        print("ffmpeg not found; wrote ffmpeg_command.txt")
        return 0
    subprocess.run(command, shell=True, cwd=ROOT, check=False)
    if MP4.exists():
        print(MP4)
    else:
        print("MP4 was not created; use ffmpeg_command.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
