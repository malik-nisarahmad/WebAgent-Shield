"""Render promo/video.html to an MP4, frame by frame.

    # stills for checking (seconds)
    python promo/render.py --stills 2,12,24
    # full render (--blur blends two sub-frames per frame; it ghosts on fast moves, so it is off by default)
    python promo/render.py --out promo/build/WebAgentShield_promo.mp4

Needs Playwright (project venv) and an ffmpeg binary: set FFMPEG or pass --ffmpeg
(pip install imageio-ffmpeg gives one).
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent


def find_ffmpeg(arg):
    for cand in (arg, os.environ.get("FFMPEG"), shutil.which("ffmpeg")):
        if cand and Path(cand).exists():
            return cand
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("No ffmpeg found: set FFMPEG or pass --ffmpeg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "build" / "WebAgentShield_promo.mp4"))
    ap.add_argument("--audio", default=str(HERE / "build" / "audio.wav"))
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--scale", type=float, default=1.0, help="0.5 for a fast half-size preview")
    ap.add_argument("--blur", action="store_true")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--stills", default="")
    ap.add_argument("--stills-dir", default=str(HERE / "build" / "stills"))
    ap.add_argument("--ffmpeg", default=None)
    args = ap.parse_args()

    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--allow-file-access-from-files", "--disable-web-security"])
        page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=args.scale)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: m.type == "error" and errors.append(m.text))
        page.goto((HERE / "video.html").as_uri())
        page.wait_for_function("window.__ready !== undefined")
        page.evaluate("window.__ready")
        duration = page.evaluate("window.DURATION")
        if errors:
            print("page errors:", errors[:5])

        if args.stills:
            out = Path(args.stills_dir)
            out.mkdir(parents=True, exist_ok=True)
            for s in args.stills.split(","):
                t = float(s)
                page.evaluate("t => window.seekTo(t)", t)
                page.screenshot(path=out / f"t{t:06.2f}.jpg", type="jpeg", quality=88)
            print("stills ->", out, "errors:", errors[:5])
            browser.close()
            return

        end = args.end or duration
        sub = 2 if args.blur else 1
        rate = args.fps * sub
        n = int(round((end - args.start) * rate))
        ffmpeg = find_ffmpeg(args.ffmpeg)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        vf = []
        if sub > 1:
            vf.append(f"tmix=frames={sub}:weights='1 1'")
            vf.append(f"fps={args.fps}")
        # Fine film grain and a whisper of chromatic softness so it reads as camera, not screen.
        vf.append("noise=c0s=6:c0f=t+u:c1s=2:c1f=t+u:c2s=2:c2f=t+u")
        # JPEG frames are full-range; convert to standard (TV) range BT.709 so every player shows true colours.
        vf.append("scale=in_range=pc:out_range=tv:out_color_matrix=bt709")
        vf.append("format=yuv420p")
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(rate), "-c:v", "mjpeg", "-i", "-"]
        has_audio = Path(args.audio).exists() and args.start == 0
        if has_audio:
            cmd += ["-i", args.audio]
        cmd += ["-vf", ",".join(vf), "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-profile:v", "high",
                "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-r", str(args.fps)]
        if has_audio:
            cmd += ["-c:a", "aac", "-b:a", "256k", "-shortest"]
        cmd += ["-movflags", "+faststart", args.out]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        t0 = time.time()
        for i in range(n):
            t = args.start + i / rate
            page.evaluate("t => window.seekTo(t)", t)
            proc.stdin.write(page.screenshot(type="jpeg", quality=94))
            if i % (rate * 5) == 0:
                el = time.time() - t0
                print(f"{t:6.1f}s  frame {i}/{n}  {el:5.0f}s elapsed  eta {el / (i + 1) * (n - i - 1):5.0f}s", flush=True)
        proc.stdin.close()
        proc.wait()
        browser.close()
        print("done ->", args.out, "errors:", errors[:5])


if __name__ == "__main__":
    main()
