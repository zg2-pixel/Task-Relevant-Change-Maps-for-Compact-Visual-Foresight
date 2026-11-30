# download the htc clips from youtube (only the part we need). needs yt-dlp + ffmpeg
# run: python scripts/download_clips.py --split eval
import argparse
import csv
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "HowToChange")


def download_section(vid, start, dur, out):
    # 480p max is plenty for 32x32 maps
    end = float(start) + float(dur)
    cmd = ["yt-dlp", "-q", "--no-warnings",
           "-f", "bv*[height<=480][ext=mp4]/bv*[height<=480]/b[height<=480]",
           "--download-sections", "*%s-%s" % (start, end), "--force-keyframes-at-cuts",
           "-o", out, "https://www.youtube.com/watch?v=" + vid]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out):
        return r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "yt-dlp failed"
    return None


def reencode(src, dur, out):
    # no audio, h264, width at most 854
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-t", str(dur),
           "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "23",
           "-vf", "scale='min(854,iw)':-2", out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return None if r.returncode == 0 else (r.stderr.strip() or "ffmpeg failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["eval", "train"], default="eval")
    ap.add_argument("--objects", default="cake,bread,apple")
    ap.add_argument("--limit", type=int, default=0, help="only the first n rows, for a quick test")
    args = ap.parse_args()

    for c in ["yt-dlp", "ffmpeg"]:
        if shutil.which(c) is None:
            sys.exit("need %s on PATH" % c)

    keep = {"coating_" + o.strip() for o in args.objects.split(",")}
    with open(os.path.join(ROOT, "lists", "htc_coating_%s.csv" % args.split), newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["osc"] in keep]
    if args.limit:
        rows = rows[:args.limit]

    clip_dir = os.path.join(DATA, "clips")
    tmp_dir = os.path.join(DATA, "full")
    os.makedirs(clip_dir, exist_ok=True)
    os.makedirs(tmp_dir, exist_ok=True)

    ok, bad = 0, 0
    for i, r in enumerate(rows):
        clip = os.path.join(clip_dir, r["video_name"] + ".mp4")
        if os.path.exists(clip):
            continue
        print("[%d/%d] %s" % (i + 1, len(rows), r["video_name"]), flush=True)
        part = os.path.join(tmp_dir, r["video_name"] + ".part.mp4")
        err = download_section(r["video_id"], r["start_time"], r["duration"], part)
        if err is None:
            err = reencode(part, r["duration"], clip)
        if os.path.exists(part):
            os.remove(part)
        if err is None:
            ok += 1
        else:
            bad += 1
            print("   failed:", err[:200])
            # keep a list of what's gone (private / removed videos)
            with open(os.path.join(DATA, "failed.csv"), "a", newline="") as f:
                csv.writer(f).writerow([r["video_name"], r["video_id"], err[:300]])
    print("done, new %d, failed %d" % (ok, bad))


if __name__ == "__main__":
    main()
