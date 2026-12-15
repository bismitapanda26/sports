#!/usr/bin/env python3
"""
view_clean.py - turn clean.py / selector.py output into files you can read and check by eye.

Usage (from the project folder):
    python view_clean.py data\\clean\\eval
    python view_clean.py data\\clean\\train --max-streams 20

Reads  windows.jsonl (and selected.jsonl if it exists) in that folder.
Writes review.txt  - every stream, window by window, sentences with mm:ss times;
                     sentences picked by selector.py are marked  >>  , sound events shown as  ~ [music]
       review.csv  - one row per sentence (opens in Excel: filter, sort, add a 'comment' column)
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def mmss(t):
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="output folder of clean.py, e.g. data\\clean\\eval")
    ap.add_argument("--max-streams", type=int, default=0, help="only the first N streams (0 = all)")
    args = ap.parse_args()
    folder = Path(args.folder)

    wins = [json.loads(l) for l in (folder / "windows.jsonl").open(encoding="utf-8")]
    picked = {}
    sel_path = folder / "selected.jsonl"
    if sel_path.exists():
        for l in sel_path.open(encoding="utf-8"):
            r = json.loads(l)
            picked[r["window_id"]] = {(s["t"], s["text"]) for s in r["selected"]}

    streams = defaultdict(list)
    for w in wins:
        streams[w["stream_id"]].append(w)
    ids = sorted(streams)
    if args.max_streams:
        ids = ids[:args.max_streams]

    txt = (folder / "review.txt").open("w", encoding="utf-8")
    cf = (folder / "review.csv").open("w", newline="", encoding="utf-8-sig")   # utf-8-sig: Excel-friendly
    cw = csv.writer(cf)
    cw.writerow(["stream", "channel", "date", "window", "time", "video", "selected", "words", "text", "comment"])

    for sid in ids:
        ws = sorted(streams[sid], key=lambda x: x["idx"])
        n_sent = sum(len(w["sentences"]) for w in ws)
        txt.write("=" * 100 + "\n")
        txt.write(f"STREAM {sid}   {ws[0]['channel']}   {ws[0]['date']}   {len(ws)} windows, {n_sent} sentences\n")
        txt.write("=" * 100 + "\n")
        last_seg = None
        for w in ws:
            sel = picked.get(w["window_id"], set())
            txt.write(f"\n--- window {w['idx']}  [{mmss(w['start'])} - {mmss(w['end'])}]  "
                      f"{w['n_words']} words" + (f", {len(sel)} selected" if sel else "") + " ---\n")
            items = [(s["t"], "s", s) for s in w["sentences"]] + [(e["t"], "e", e) for e in w.get("events", [])]
            for t, kind, x in sorted(items, key=lambda i: i[0]):
                if kind == "e":
                    txt.write(f"  {mmss(t)}  ~ [{x['tag']}]\n")
                    continue
                if x.get("seg") != last_seg:
                    txt.write(f"  ......... video {x.get('seg')} .........\n")
                    last_seg = x.get("seg")
                mark = ">>" if (x["t"], x["text"]) in sel else "  "
                txt.write(f"  {mmss(t)} {mark} {x['text']}\n")
                cw.writerow([sid, w["channel"], w["date"], w["idx"], mmss(t), x.get("seg"),
                             "yes" if mark == ">>" else "", len(x["text"].split()), x["text"], ""])
        txt.write("\n\n")

    txt.close()
    cf.close()
    print(f"Wrote {folder / 'review.txt'}  and  {folder / 'review.csv'}  ({len(ids)} streams)")


if __name__ == "__main__":
    main()
