#!/usr/bin/env python3
"""
clean.py - turn downloaded news subtitles (.srt / .vtt) into clean, timestamped sentences
and 2-minute windows for the summarization pipeline.

Usage (run from the project folder, where download_subs.py was run):
    # training data: one stream per video
    python clean.py data/raw  --out data/clean/train
    # evaluation data: also join each channel's same-day videos into one "broadcast"
    python clean.py data/eval --out data/clean/eval --join-day

Outputs (JSON Lines, UTF-8):
    sentences.jsonl  one line per stream: {stream_id, channel, date, videos, sentences:[{t, end, seg, text}]}
    windows.jsonl    one line per window: {window_id, stream_id, idx, start, end, n_words, sentences:[...]}
    clean_report.txt counts of what was removed

What it does:
    1. Parses SRT/VTT cues, ignores cue boundaries (cues are often 1-word fragments).
    2. Removes tags ([Music], (applause), <i>, music notes, >> markers become sentence breaks).
    3. Rebuilds sentences from punctuation, protecting abbreviations (Mr., U.S., a.m.).
    4. Removes stutters: "you you", "the the", "I think I think".
    5. Drops promo sentences (subscribe, sponsored by...) and fragments under 3 words.
    5b. Sound tags ([Music], (applause), (sirens)...) leave the text but are kept as timed
        'events' per stream and window - a hint for story changes and ad breaks, never model input.
    6. Keeps a timestamp per sentence (seconds from stream start) and the source video (seg).
    7. Groups sentences into fixed windows (default 120 s) by start time.
    8. --join-day: concatenates a channel's videos from the same day, oldest first, with time
       offsets, to simulate a continuous broadcast for testing the 5/10/15-minute view.
       'seg' then tells which video (story) each sentence came from - useful as story ground truth.

No external packages needed.
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# ---------------------------------------------------------------- parsing
TS = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{3})")


def _secs(h, m, s, ms):
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def parse_cues(path):
    """Return [(start_s, end_s, text)] for .srt or .vtt."""
    raw = path.read_text(encoding="utf-8-sig", errors="replace").replace("\r\n", "\n")
    cues = []
    for block in re.split(r"\n\s*\n", raw):
        lines = block.strip().split("\n")
        for i, line in enumerate(lines):
            m = TS.search(line)
            if m:
                g = m.groups()
                text = " ".join(l.strip() for l in lines[i + 1:] if l.strip())
                if text:
                    cues.append((_secs(*g[0:4]), _secs(*g[4:8]), text))
                break
    # YouTube VTT repeats rolling lines; drop exact consecutive duplicates
    out = []
    for c in cues:
        if not out or c[2] != out[-1][2]:
            out.append(c)
    return out


# ---------------------------------------------------------------- cleaning
TAGS = [
    (re.compile(r"<[^>]+>"), " "),                                   # <i>, <c>, timing tags
    (re.compile(r"\{\\[^}]*\}"), " "),                               # {\an8} positioning
    (re.compile(r"\[[^\]]*\]"), " "),                                # [Music], [Applause]
    (re.compile(r"\((?:[^)]*\b(?:music|applause|laughter|inaudible|crosstalk|"
                r"cheering|chuckles|sighs|indistinct|gunfire|gunshots?|explosions?|sirens?|crowd|"
                r"chanting|bell|thunder|cheers|booing|speaking foreign language)\b[^)]*)\)", re.I), " "),
    (re.compile(r"[♪♫]+"), " "),
    (re.compile(r"&nbsp;|&amp;"), " "),
]
SPEAKER_CHANGE = re.compile(r">>+|^-\s+|\s-\s(?=[A-Z])")             # ">>" or "- " dialogue dashes
SPEAKER_LABEL = re.compile(r"\b[A-Z][A-Z .'-]{2,30}:\s")             # "ANCHOR:", "JOHN SMITH:"
BREAK = "   "                                                    # internal sentence-break marker


def clean_text(text):
    for pat, rep in TAGS:
        text = pat.sub(rep, text)
    text = SPEAKER_LABEL.sub(BREAK, text)
    text = SPEAKER_CHANGE.sub(BREAK, text)
    return re.sub(r"[ \t]+", " ", text).strip()


# ---------------------------------------------------------------- sentence building
ABBREV = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "st.", "jr.", "sr.", "gen.", "sen.", "rep.", "gov.",
    "lt.", "col.", "sgt.", "capt.", "pres.", "vs.", "etc.", "inc.", "co.", "corp.", "ltd.",
    "no.", "vol.", "dept.", "approx.", "est.", "fig.", "jan.", "feb.", "mar.", "apr.", "jun.",
    "jul.", "aug.", "sep.", "sept.", "oct.", "nov.", "dec.", "mt.", "ft.", "u.s.", "u.k.",
    "u.n.", "e.u.", "a.m.", "p.m.", "d.c.", "i.e.", "e.g.",
}
END = re.compile(r"[.?!]+[\"')\]]*$")
PROMO = re.compile(r"\b(subscribe|sponsored by|download (our|the) app|visit our website|"
                   r"follow us on|hit the bell|like and share|link in the description|"
                   r"support our journalism|become a member)\b", re.I)


def is_sentence_end(tok):
    low = tok.lower().strip("\"')]")
    if not END.search(tok):
        return False
    if low in ABBREV:
        return False
    if re.fullmatch(r"(?:[a-z]\.){1,3}", low):     # initials: "J." "U.S."
        return False
    return True


def dedupe_stutters(words):
    """Remove back-to-back repeats: 'you you' -> 'you', 'I think I think' -> 'I think'."""
    norm = lambda w: re.sub(r"[^\w']", "", w.lower())
    out, removed = [], 0
    for w in words:
        if out and norm(w) and norm(w) == norm(out[-1]) and not END.search(out[-1]):
            removed += 1
            continue
        out.append(w)
    i, res = 0, []
    while i < len(out):                              # repeated bigrams
        if (i + 3 < len(out) and norm(out[i]) == norm(out[i + 2])
                and norm(out[i + 1]) == norm(out[i + 3]) and not END.search(out[i + 1])):
            res += [out[i], out[i + 1]]
            i += 4
            removed += 2
            continue
        res.append(out[i])
        i += 1
    return res, removed


def build_sentences(cues, max_words=60, stats=None):
    """Words carry their cue start time; sentences are rebuilt from punctuation."""
    tokens = []                                      # (time, word) ; word None = forced break
    for start, end, text in cues:
        text = clean_text(text)
        for part in text.split(" "):
            for w in part.split():
                tokens.append((start, w))
            tokens.append((start, None))
        tokens.pop()                                 # only breaks *inside* a cue are forced
    sents, cur, t0 = [], [], None

    def flush(t_end):
        nonlocal cur, t0
        if cur:
            words, rm = dedupe_stutters(cur)
            stats["stutter_words"] += rm
            sents.append({"t": round(t0, 2), "end": round(t_end, 2), "text": " ".join(words)})
        cur, t0 = [], None

    for t, w in tokens:
        if w is None:
            flush(t)
            continue
        if not cur:
            t0 = t
        cur.append(w)
        if is_sentence_end(w) or len(cur) >= max_words:
            flush(t)
    flush(cues[-1][1] if cues else 0)
    return sents


def filter_sentences(sents, min_words, stats):
    keep = []
    for s in sents:
        text = s["text"].strip(" -")
        if text and text[0].islower():
            text = text[0].upper() + text[1:]
        s["text"] = text
        if PROMO.search(text):
            stats["promo_sentences"] += 1
            continue
        if len(text.split()) < min_words:
            stats["short_fragments"] += 1
            continue
        keep.append(s)
    return keep


# ---------------------------------------------------------------- raw footage filter
RAW_TITLE = re.compile(r"\b(watch|live|hearing|testif\w*|remarks|press conference|full speech|"
                       r"q\s*&\s*a|briefing|livestream|statement)\b", re.I)
ANCHOR = re.compile(r"\b(joins us|joining us|reports?\b|correspondent|for the [\w ]*news|"
                    r"thanks? (you )?for (being|joining)|good (evening|morning)|i'?m [A-Z]\w+ \w+ in)\b", re.I)


def raw_clip_reason(row, sents, first_cue):
    """Return why a video looks like raw footage (hearing, speech, Q&A), or '' if it looks like news.
    News segments almost always have an anchor/reporter phrase ("joins us", "I'm X in Y", "reports").
    Without one, any of these marks raw footage: starts mid-sentence, many questions, under 3 minutes."""
    if RAW_TITLE.search(row.get("title", "")):
        return "title"
    text = " ".join(s["text"] for s in sents)
    if ANCHOR.search(text):
        return ""
    first = clean_text(first_cue).lstrip("\"'(- ")
    questions = sum(1 for s in sents if s["text"].rstrip().endswith("?")) / max(len(sents), 1)
    dur = float(row.get("duration_s") or 0)
    if first[:1].islower():
        return "no anchor; starts mid-sentence"
    if questions > 0.20:
        return f"no anchor; {questions:.0%} questions"
    if 0 < dur < 180:
        return f"no anchor; only {dur:.0f}s long"
    return ""


# ---------------------------------------------------------------- sound tags (kept as metadata)
SOUND_TAG = re.compile(r"\[([^\]]{2,40})\]|\(([^)]*\b(?:music|applause|laughter|cheering|gunfire|"
                       r"explosion|sirens?|crowd|chanting|bell|thunder)\b[^)]*)\)|([\u266a\u266b]+)", re.I)


def sound_events(cues):
    """[Music], (applause), music notes... -> [{t, tag}]. Removed from the text, kept as events:
    a long [Music] run usually marks a story change or an ad break (useful for merge.py)."""
    ev = []
    for start, end, text in cues:
        for m in SOUND_TAG.finditer(text):
            tag = (m.group(1) or m.group(2) or "music").strip().lower()
            if not ev or ev[-1]["tag"] != tag or start - ev[-1]["end"] > 5:
                ev.append({"t": round(start, 2), "end": round(end, 2), "tag": tag})
            else:
                ev[-1]["end"] = round(end, 2)          # merge repeated tags into one event
    return ev


# ---------------------------------------------------------------- duplicate content
def shingles(sents, n=8):
    """Hashed word 8-grams of a video's text: two videos sharing many of these say the same thing."""
    words = re.findall(r"[a-z0-9']+", " ".join(s["text"] for s in sents).lower())
    return {hash(" ".join(words[i:i + n])) for i in range(max(len(words) - n + 1, 0))}


def drop_duplicates(videos, block, max_overlap, stats, dropped):
    """Longest videos first (a full episode is kept, a clip cut from it is dropped).
    A video is dropped if more than `max_overlap` of its 8-grams were already seen,
    or if any noticeable share (> 0.2) appears in `block` (the evaluation set)."""
    seen, keep = set(), []
    for v in sorted(videos, key=lambda v: -v["length"]):
        sh = shingles(v["sentences"])
        if not sh:
            continue
        vid = v["meta"]["video_id"]
        ov_block = len(sh & block) / len(sh) if block else 0.0
        if ov_block > 0.2:
            stats["overlap_with_eval"] += 1
            dropped.append(f"{vid}\toverlaps evaluation set ({ov_block:.0%})\t{v['meta'].get('title', '')}")
            continue
        ov = len(sh & seen) / len(sh)
        if ov > max_overlap:
            stats["duplicate_videos"] += 1
            dropped.append(f"{vid}\tduplicate content ({ov:.0%} seen before)\t{v['meta'].get('title', '')}")
            continue
        seen |= sh
        keep.append(v)
    order = {id(v): i for i, v in enumerate(videos)}
    return sorted(keep, key=lambda v: order[id(v)])        # back to manifest order


# ---------------------------------------------------------------- windows
def make_windows(stream, window_s):
    buckets = defaultdict(list)
    for s in stream["sentences"]:
        buckets[int(s["t"] // window_s)].append(s)
    out = []
    for idx in sorted(buckets):
        ss = buckets[idx]
        out.append({
            "window_id": f"{stream['stream_id']}_w{idx:03d}",
            "stream_id": stream["stream_id"],
            "channel": stream["channel"],
            "date": stream["date"],
            "idx": idx,
            "start": idx * window_s,
            "end": (idx + 1) * window_s,
            "n_words": sum(len(s["text"].split()) for s in ss),
            "sentences": ss,
            "events": [e for e in stream.get("events", []) if idx * window_s <= e["t"] < (idx + 1) * window_s],
        })
    return out


# ---------------------------------------------------------------- main
def resolve(path_str, data_dir):
    p = Path(path_str)
    for cand in (p, Path.cwd() / p, data_dir / p, data_dir / "subs" / p.parent.name / p.name):
        if cand.exists():
            return cand
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", help="folder with manifest.csv (from download_subs.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=120, help="window length in seconds")
    ap.add_argument("--min-words", type=int, default=3, help="drop sentences shorter than this")
    ap.add_argument("--max-words", type=int, default=60, help="force-split run-on sentences")
    ap.add_argument("--keep-raw-clips", action="store_true",
                    help="keep hearing/speech/press-conference footage (dropped by default)")
    ap.add_argument("--max-overlap", type=float, default=0.5,
                    help="drop a video if more than this share of its text was already seen")
    ap.add_argument("--exclude-overlap-with",
                    help="sentences.jsonl of the evaluation set: drop training videos that repeat it")
    ap.add_argument("--join-day", action="store_true",
                    help="join each channel's same-day videos into one broadcast stream")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((data_dir / "manifest.csv").open(encoding="utf-8")))
    stats = Counter()

    # per-video sentences
    videos, dropped = [], []
    for r in rows:
        p = resolve(r["sub_file"], data_dir)
        if not p:
            stats["missing_files"] += 1
            continue
        cues = parse_cues(p)
        if not cues:
            stats["empty_files"] += 1
            continue
        stats["cues"] += len(cues)
        sents = filter_sentences(build_sentences(cues, args.max_words, stats), args.min_words, stats)
        if not sents:
            stats["empty_after_clean"] += 1
            continue
        if not args.keep_raw_clips:
            why = raw_clip_reason(r, sents, cues[0][2])
            if why:
                stats["raw_clips_dropped"] += 1
                dropped.append(f"{r['video_id']}\t{why}\t{r.get('title', '')}")
                continue
        length = max(float(r.get("duration_s") or 0), cues[-1][1])
        for s in sents:
            s["seg"] = r["video_id"]
        events = sound_events(cues)
        stats["sound_events"] += len(events)
        videos.append({"meta": r, "length": length, "sentences": sents, "events": events})
        stats["videos"] += 1
        stats["sentences"] += len(sents)

    # duplicate content: re-uploads, clips cut from episodes, overlap with the evaluation set
    block = set()
    if args.exclude_overlap_with:
        for l in Path(args.exclude_overlap_with).open(encoding="utf-8"):
            block |= shingles(json.loads(l)["sentences"])
    n_before = len(videos)
    videos = drop_duplicates(videos, block, args.max_overlap, stats, dropped)
    stats["videos"] -= n_before - len(videos)
    stats["sentences"] = sum(len(v["sentences"]) for v in videos)

    # streams: one per video, or one per channel-day
    streams = []
    if args.join_day:
        groups = defaultdict(list)
        for v in reversed(videos):     # manifest lists newest first per channel -> reverse = oldest first
            m = v["meta"]
            groups[(m["channel_id"], m["upload_date"])].append(v)
        for (ch_id, date), vs in sorted(groups.items()):
            offset, sents, events = 0.0, [], []
            for v in vs:
                for s in v["sentences"]:
                    sents.append({**s, "t": round(s["t"] + offset, 2), "end": round(s["end"] + offset, 2)})
                for e in v["events"]:
                    events.append({**e, "t": round(e["t"] + offset, 2), "end": round(e["end"] + offset, 2),
                                   "seg": v["meta"]["video_id"]})
                offset += v["length"]
            streams.append({"stream_id": f"{ch_id}_{date}", "channel": vs[0]["meta"]["channel"],
                            "date": date, "videos": [v["meta"]["video_id"] for v in vs],
                            "duration_s": round(offset, 1), "sentences": sents, "events": events})
    else:
        for v in videos:
            m = v["meta"]
            streams.append({"stream_id": m["video_id"], "channel": m["channel"], "date": m["upload_date"],
                            "videos": [m["video_id"]], "duration_s": round(v["length"], 1),
                            "sentences": v["sentences"], "events": v["events"]})

    n_win, words = 0, []
    with (out_dir / "sentences.jsonl").open("w", encoding="utf-8") as fs, \
         (out_dir / "windows.jsonl").open("w", encoding="utf-8") as fw:
        for st in streams:
            fs.write(json.dumps(st, ensure_ascii=False) + "\n")
            for w in make_windows(st, args.window):
                fw.write(json.dumps(w, ensure_ascii=False) + "\n")
                n_win += 1
                words.append(w["n_words"])

    words.sort()
    report = [
        f"Input videos: {len(rows)}  cleaned: {stats['videos']}  "
        f"(missing {stats['missing_files']}, empty {stats['empty_files']}, empty after clean {stats['empty_after_clean']})",
        f"Cues read: {stats['cues']}  -> sentences kept: {stats['sentences']}",
        f"Removed: {stats['stutter_words']} stutter words, {stats['promo_sentences']} promo sentences, "
        f"{stats['short_fragments']} short fragments",
        f"Sound tags removed from text, kept as events: {stats['sound_events']}",
        f"Duplicates dropped: {stats['duplicate_videos']} same content, "
        f"{stats['overlap_with_eval']} overlapping the evaluation set",
        f"Raw clips dropped (hearings, speeches, Q&A): {stats['raw_clips_dropped']}  "
        f"(list in dropped_clips.tsv; --keep-raw-clips to keep them)",
        f"Streams: {len(streams)} ({'channel-day broadcasts' if args.join_day else 'one per video'})",
        f"Windows ({args.window}s): {n_win}",
    ]
    if words:
        report.append(f"Words per window: min {words[0]}, median {words[len(words)//2]}, max {words[-1]}  "
                      f"(T5 input budget ~256 tokens is about 190 words AFTER selecting 3-5 sentences)")
    (out_dir / "dropped_clips.tsv").write_text("video_id\treason\ttitle\n" + "\n".join(dropped) + "\n",
                                               encoding="utf-8")
    text = "\n".join(report)
    (out_dir / "clean_report.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
