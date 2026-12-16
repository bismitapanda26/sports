#!/usr/bin/env python3
"""
Download ORIGINAL (channel-uploaded) English subtitles from YouTube news channels.
Auto-generated captions are never downloaded.

Setup:
    pip install -U yt-dlp
    ffmpeg on PATH for .srt output (Windows: winget install Gyan.FFmpeg), or use --sub-format json3

Step 1 - survey channels (no download), see which have original subtitles:
    python download_subs.py --channels channels.txt --survey --per-channel 30

Step 2 - download:
    python download_subs.py --channels channels.txt --out data/raw --per-channel 400 --target-hours 400

Step 3 - separate evaluation set (different days than training), never overlapping:
    python download_subs.py --channels channels.txt --out data/eval --after 20261201 --target-hours 15
    python download_subs.py --channels channels.txt --out data/raw  --before 20261130 --target-hours 400 \
                            --skip-manifest data/eval/manifest.csv

Output:
    <out>/subs/<channel_id>/<YYYYMMDD>_<video_id>.<lang>.vtt
    <out>/manifest.csv   (one row per downloaded video; re-running resumes and skips these)
"""
import argparse
import csv
import re
import sys
import random
import time
from pathlib import Path

import yt_dlp

MANIFEST_FIELDS = ["video_id", "channel", "channel_id", "upload_date",
                   "duration_s", "lang", "title", "sub_file"]


def read_channels(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [l.strip() for l in lines if l.strip() and not l.strip().startswith("#")]


def channel_videos_url(url):
    url = url.rstrip("/")
    if "list=" in url or url.endswith("/videos"):
        return url
    return url + "/videos"


def list_video_ids(url, limit, cookies):
    """Fast listing of the newest `limit` video ids of a channel or playlist."""
    opts = {"quiet": True, "no_warnings": True, "extract_flat": "in_playlist",
            "playlistend": limit, "ignoreerrors": True}
    if cookies:
        opts["cookiefile"] = cookies
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(channel_videos_url(url), download=False)
    entries = (info.get("entries") or []) if info else []
    return [e["id"] for e in entries if e and e.get("id")]


def original_en_lang(info, langs):
    """Return the first ORIGINAL subtitle language matching `langs` (e.g. en, en-US, en-IN), else None.
    info['subtitles'] holds uploaded subtitles only; auto captions are in info['automatic_captions']."""
    subs = info.get("subtitles") or {}
    for want in langs:
        for key in subs:
            if key == "live_chat":
                continue
            if key == want or key.startswith(want + "-"):
                return key
    return None


class BotCheck(Exception):
    pass


BACKOFF = [60, 180, 600, 1200]      # seconds to wait after successive bot checks


def probe(video_id, cookies):
    """Video info, or None if the video is unavailable. When YouTube asks
    'Sign in to confirm you're not a bot', wait and retry instead of skipping the video."""
    opts = {"quiet": True, "no_warnings": True, "skip_download": True, "noprogress": True,
            "logger": _SilentLogger()}
    if cookies:
        opts["cookiefile"] = cookies
    for attempt, wait in enumerate([0] + BACKOFF):
        if wait:
            print(f"  YouTube bot check - pausing {wait // 60} min, then retrying {video_id} "
                  f"(attempt {attempt + 1}/{len(BACKOFF) + 1})")
            time.sleep(wait)
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                return ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
        except yt_dlp.utils.DownloadError as e:
            msg = str(e)
            if "not a bot" in msg or "Sign in to confirm" in msg or "HTTP Error 429" in msg:
                continue
            return None                                 # private, removed, members-only...
    raise BotCheck("YouTube is still blocking after all retries")


class _SilentLogger:
    def debug(self, msg): pass
    def info(self, msg): pass
    def warning(self, msg): pass
    def error(self, msg): pass


def polite_sleep(base):
    time.sleep(base + random.uniform(0, base))          # jitter looks less like a bot


def find_start(ids, before, cookies):
    """Binary search in a newest-first list for the first video uploaded on/before `before`.
    About log2(N) probes (12 for 3000 videos) instead of probing every video."""
    def date_at(i):
        for j in range(i, min(i + 4, len(ids))):      # skip unavailable videos
            info = probe(ids[j], cookies)
            if info and info.get("upload_date"):
                return info["upload_date"]
        return None

    lo, hi = 0, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        d = date_at(mid)
        if d is None or d > before:
            lo = mid + 1
        else:
            hi = mid
    return lo


def download_subs(info, lang, out_dir, cookies, sub_format):
    opts = {
        "quiet": True, "no_warnings": True,
        "skip_download": True,          # subtitles only, no video
        "writesubtitles": True,         # original subtitles
        "writeautomaticsub": False,     # never auto-generated
        "subtitleslangs": [lang],
        "outtmpl": str(out_dir / "subs" / "%(channel_id)s" / "%(upload_date)s_%(id)s.%(ext)s"),
        "ignoreerrors": True,
    }
    if sub_format == "srt":
        # YouTube serves vtt/json3; ffmpeg converts to .srt and the .vtt is removed
        opts["subtitlesformat"] = "srt/vtt/best"
        opts["postprocessors"] = [{"key": "FFmpegSubtitlesConvertor", "format": "srt",
                                   "when": "before_dl"}]
    elif sub_format == "json3":
        # YouTube's native JSON: per-caption start time and duration in ms, no ffmpeg needed
        opts["subtitlesformat"] = "json3/vtt/best"
    else:
        opts["subtitlesformat"] = "vtt/best"
    if cookies:
        opts["cookiefile"] = cookies
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.process_ie_result(info, download=True)
    folder = out_dir / "subs" / str(info.get("channel_id"))
    found = sorted(folder.glob(f"{info.get('upload_date')}_{info['id']}.{lang}.*"))
    preferred = [p for p in found if p.suffix == "." + sub_format]
    return (preferred or found or [None])[0]


def load_manifest(path):
    if not path.exists():
        return set(), 0.0
    done, secs = set(), 0.0
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            done.add(row["video_id"])
            secs += float(row.get("duration_s") or 0)
    return done, secs


def keep_video(info, args):
    """Filters: length, live status, date range."""
    if not info:
        return False, "unavailable"
    dur = info.get("duration") or 0
    if dur < args.min_seconds:
        return False, "too short"
    if dur > args.max_seconds:
        return False, "too long"
    if info.get("is_live"):
        return False, "live now"
    if args.include_title and not re.search(args.include_title, info.get("title") or "", re.I):
        return False, "title not matching --include-title"
    if args.exclude_title and re.search(args.exclude_title, info.get("title") or "", re.I):
        return False, "raw clip (title filter)"
    date = info.get("upload_date") or ""
    if args.after and date < args.after:
        return False, "before date range"
    if args.before and date > args.before:
        return False, "after date range"
    return True, ""


def survey(args, channels):
    print(f"{'channel':60s} {'checked':>7s} {'original EN':>11s} {'auto only':>9s}")
    for ch in channels:
        ids = list_video_ids(ch, args.per_channel, args.cookies)
        orig = auto = 0
        for vid in ids:
            info = probe(vid, args.cookies)
            if not info:
                continue
            if original_en_lang(info, args.langs):
                orig += 1
            elif info.get("automatic_captions"):
                auto += 1
            polite_sleep(args.sleep)
        print(f"{ch[:60]:60s} {len(ids):7d} {orig:11d} {auto:9d}")


def run(args, channels):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / "manifest.csv"
    done, total_s = load_manifest(manifest)
    other = set()
    for m in args.skip_manifest or []:                 # e.g. never put an eval video into train
        ids, _ = load_manifest(Path(m))
        other |= ids
        print(f"Skipping {len(ids)} videos already in {m}")
    target_s = args.target_hours * 3600
    new_file = not manifest.exists()

    with manifest.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        if new_file:
            writer.writeheader()

        for ch in channels:
            if total_s >= target_s:
                break
            print(f"\n== {ch}")
            date_sorted = "/search" not in ch and "list=" not in ch   # channel tabs list newest first
            if args.before and date_sorted:
                # newest videos are all after --before: list deeper, then jump to the first older one
                ids = list_video_ids(ch, args.scan_limit, args.cookies)
                start = find_start(ids, args.before, args.cookies)
                print(f"  listed {len(ids)} videos; first one on/before {args.before} is #{start}")
                ids = ids[start:start + args.per_channel]
            else:
                ids = list_video_ids(ch, args.per_channel if not args.before else args.scan_limit,
                                     args.cookies)
            got = 0
            for vid in ids:
                if total_s >= target_s:
                    break
                if vid in done:
                    continue
                if vid in other:
                    print(f"  skip {vid}: already in another set (--skip-manifest)")
                    continue
                info = probe(vid, args.cookies)
                if (args.after and date_sorted and info and info.get("upload_date")
                        and info["upload_date"] < args.after):
                    print(f"  reached {info['upload_date']} (< {args.after}); next channel")
                    break
                ok, why = keep_video(info, args)
                if not ok:
                    print(f"  skip {vid}: {why}")
                    continue
                lang = original_en_lang(info, args.langs)
                if not lang:
                    print(f"  skip {vid}: no original English subtitles")
                    continue
                sub_file = download_subs(info, lang, out_dir, args.cookies, args.sub_format)
                if not sub_file:
                    print(f"  fail {vid}: subtitle file not written")
                    continue
                writer.writerow({
                    "video_id": vid,
                    "channel": info.get("channel") or "",
                    "channel_id": info.get("channel_id") or "",
                    "upload_date": info.get("upload_date") or "",
                    "duration_s": info.get("duration") or 0,
                    "lang": lang,
                    "title": (info.get("title") or "").replace("\n", " "),
                    "sub_file": str(sub_file),
                })
                f.flush()
                done.add(vid)
                got += 1
                total_s += info.get("duration") or 0
                print(f"  ok   {vid} [{lang}] {info.get('upload_date')} "
                      f"total {total_s / 3600:.1f} h")
                polite_sleep(args.sleep)
            print(f"  {got} videos from this channel")

    print(f"\nDone: {len(done)} videos, {total_s / 3600:.1f} hours -> {manifest}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--channels", required=True, help="text file, one channel or playlist URL per line")
    p.add_argument("--out", default="data/raw")
    p.add_argument("--survey", action="store_true", help="only count videos with original subtitles")
    p.add_argument("--per-channel", type=int, default=200, help="newest N videos to check per channel")
    p.add_argument("--target-hours", type=float, default=400)
    p.add_argument("--scan-limit", type=int, default=3000,
                   help="with --before: how many newest videos to list to reach older dates")
    p.add_argument("--langs", nargs="+", default=["en"], help="language prefixes, e.g. en matches en-US, en-IN")
    p.add_argument("--min-seconds", type=int, default=120, help="skip Shorts and clips under this")
    p.add_argument("--max-seconds", type=int, default=3 * 3600)
    p.add_argument("--after", help="keep uploads on/after YYYYMMDD")
    p.add_argument("--before", help="keep uploads on/before YYYYMMDD")
    p.add_argument("--sleep", type=float, default=4, help="base seconds between videos, plus random jitter (avoid bot checks)")
    p.add_argument("--cookies", help="cookies.txt if YouTube asks to sign in")
    p.add_argument("--skip-manifest", nargs="+",
                   help="manifest.csv of other sets (e.g. data/eval/manifest.csv); their videos are skipped")
    p.add_argument("--include-title",
                   help="regex; keep ONLY videos whose title matches, e.g. \"full episode\"")
    p.add_argument("--exclude-title",
                   default=r"\b(watch|live|hearing|testif\w*|remarks|press conference|"
                           r"full speech|q\s*&\s*a|briefing|livestream|statement)\b",
                   help="regex; skip videos whose title matches (raw footage, not news). '' to disable")
    p.add_argument("--sub-format", choices=["srt", "json3", "vtt"], default="srt",
                   help="srt needs ffmpeg on PATH; json3 is YouTube's native JSON")
    args = p.parse_args()

    channels = read_channels(args.channels)
    if not channels:
        sys.exit("No channels in " + args.channels)
    if args.survey:
        survey(args, channels)
    else:
        try:
            run(args, channels)
        except BotCheck:
            sys.exit("\nStopped: YouTube keeps asking for a bot check. Everything downloaded so far is "
                     "saved in manifest.csv. Run the same command again in a few hours - it resumes.")


if __name__ == "__main__":
    main()
