#!/usr/bin/env python3
"""
merge.py - the 5/10/15-minute catch-up view. Simulates the viewer pressing "Summary".

Usage:
    python merge.py data/clean/eval/selected.jsonl --out data/clean/eval/views.jsonl
    python merge.py data/clean/eval/selected.jsonl --minutes 5 10 15 --show 3

Input: selected.jsonl from selector.py. Each window's line(s) come from, in order of preference:
    1. 'summary' field that passed guard.py ('guard_ok': true)   <- T5 output, later
    2. the window's best selected sentences                       <- extractive fallback (now)
So the same script serves Demo 1 (extractive) and Demo 2 (hybrid) unchanged.

Steps (no model, nothing new is generated -> merging cannot add hallucinations):
    1. Take the windows of the last N minutes before the button press (default: end of stream).
    2. Group consecutive windows into stories: they share names/keywords; a [Music] event of
       3 s or more is treated as a story break (transitions, ad breaks).
    3. Drop off-topic windows (ad wording, no overlap with neighbours).
    4. Remove repeated lines (news repeats headlines), keep the best-scored ones.
    5. Share the bullet budget across stories (at least 1 each), show bullets in time order.

Evaluation (eval data made with clean.py --join-day): 'seg' tells the true video/story of
each sentence, so story coverage = share of videos in the time range that got a bullet.
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from selector import tokens, cosine, NAME, ACRONYM

BUDGET = {5: 3, 10: 5, 15: 6}          # max bullets per view length
AD = re.compile(r"\b(call now|order now|limited time|free shipping|offer ends|per month|"
                r"terms apply|visit \w+\.com|ask your doctor|sale ends)\b", re.I)


def mmss(t):
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


def bow(text):
    v = defaultdict(float)
    for w in tokens(text):
        v[w] += 1.0
    return v


def keyset(text):
    names = {n.lower() for n in NAME.findall(text) if " " in n or n.isupper()}
    names |= {a.lower() for a in ACRONYM.findall(text)}
    return names | set(tokens(text))


def window_lines(w, per_window):
    """Lines a window contributes: guarded T5 summary if available, else its best selected sentences."""
    if w.get("summary") and w.get("guard_ok"):
        return [{"t": w["start"], "text": w["summary"], "score": 1.0, "source": "t5",
                 "segs": sorted({s.get("seg") for s in w["selected"]})}]
    best = sorted(w["selected"], key=lambda s: -s["score"])[:per_window]
    return [{"t": s["t"], "text": s["text"], "score": s["score"], "source": "extractive",
             "segs": [s.get("seg")]} for s in sorted(best, key=lambda s: s["t"])]


def music_break(prev_w, w):
    for e in prev_w.get("events", []) + w.get("events", []):
        if "music" in e["tag"] and e["end"] - e["t"] >= 3 and prev_w["start"] <= e["t"] < w["end"]:
            return True
    return False


def build_view(wins, minutes, at, args):
    lo = at - minutes * 60
    ws = [w for w in wins if w["end"] > lo and w["start"] < at and w["selected"]]
    if not ws:
        return []

    # 3. off-topic / ad windows
    keys = [keyset(w["input_text"]) for w in ws]
    keep = []
    for i, w in enumerate(ws):
        nb = (keys[i - 1] if i else set()) | (keys[i + 1] if i + 1 < len(ws) else set())
        overlap = len(keys[i] & nb) / max(len(keys[i]), 1)
        if AD.search(w["input_text"]) and overlap < 0.1:
            continue
        keep.append(i)
    ws, keys = [ws[i] for i in keep], [keys[i] for i in keep]

    # 2. stories
    stories, cur = [], [0]
    for i in range(1, len(ws)):
        shared = len(keys[i] & keys[i - 1]) / max(min(len(keys[i]), len(keys[i - 1])), 1)
        if shared < args.story_sim or music_break(ws[i - 1], ws[i]):
            stories.append(cur)
            cur = []
        cur.append(i)
    stories.append(cur)

    # 4 + 5. lines per story, dedupe, budget
    budget = min(BUDGET.get(minutes, max(2, minutes // 3)), args.max_bullets or 99)
    cand = []
    for sid, idxs in enumerate(stories):
        lines = []
        for i in idxs:
            for ln in window_lines(ws[i], args.per_window):
                v = bow(ln["text"])
                if any(cosine(v, bow(o["text"])) > args.max_sim for o in lines):
                    continue
                lines.append({**ln, "story": sid})
        lines.sort(key=lambda x: -x["score"])
        cand.append(lines)

    picked = [ls[0] for ls in cand if ls]                       # at least one per story
    if len(picked) > budget:                                    # too many stories: keep the strongest
        picked = sorted(picked, key=lambda x: -x["score"])[:budget]
    rest = sorted((ln for ls in cand for ln in ls[1:]), key=lambda x: -x["score"])
    for ln in rest:
        if len(picked) >= budget:
            break
        picked.append(ln)
    return sorted(picked, key=lambda x: x["t"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("selected", help="selected.jsonl from selector.py")
    ap.add_argument("--out", help="views.jsonl")
    ap.add_argument("--minutes", type=int, nargs="+", default=[5, 10, 15])
    ap.add_argument("--at", type=float, help="button press time in seconds (default: end of each stream)")
    ap.add_argument("--per-window", type=int, default=2, help="extractive lines a window can offer")
    ap.add_argument("--story-sim", type=float, default=0.15, help="below this keyword overlap = new story")
    ap.add_argument("--max-sim", type=float, default=0.5, help="lines more similar than this are repeats")
    ap.add_argument("--max-bullets", type=int, default=0)
    ap.add_argument("--show", type=int, default=2, help="print the views of the first N streams")
    args = ap.parse_args()

    streams = defaultdict(list)
    for l in Path(args.selected).open(encoding="utf-8"):
        w = json.loads(l)
        streams[w["stream_id"]].append(w)

    out = Path(args.out).open("w", encoding="utf-8") if args.out else None
    cover = defaultdict(list)
    for n, sid in enumerate(sorted(streams)):
        wins = sorted(streams[sid], key=lambda w: w["idx"])
        at = args.at if args.at is not None else max(w["end"] for w in wins)
        for m in args.minutes:
            bullets = build_view(wins, m, at, args)
            in_range = {s.get("seg") for w in wins if w["end"] > at - m * 60 and w["start"] < at
                        for s in w["selected"]}
            got = {g for b in bullets for g in b["segs"]}
            cov = len(got & in_range) / max(len(in_range), 1)
            if len(in_range) > 1:
                cover[m].append(cov)
            rec = {"stream_id": sid, "minutes": m, "at": at, "bullets": bullets,
                   "videos_in_range": sorted(in_range), "story_coverage": round(cov, 3)}
            if out:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if n < args.show:
                print(f"\n=== {sid}  last {m} min (button at {mmss(at)})  "
                      f"{len(bullets)} bullets, story coverage {cov:.0%} of {len(in_range)} videos ===")
                for b in bullets:
                    print(f"  [{mmss(b['t'])}] {b['text']}")
    if out:
        out.close()
        print(f"\nWrote {args.out}")
    for m in args.minutes:
        if cover[m]:
            print(f"Story coverage, {m:2d}-min view: {sum(cover[m]) / len(cover[m]):.0%} "
                  f"(avg over {len(cover[m])} streams with 2+ videos in range)")


if __name__ == "__main__":
    main()
