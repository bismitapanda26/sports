#!/usr/bin/env python3
"""
selector.py - Stage 1: pick the 3-5 key sentences of each 2-minute window (extractive, no model).

Usage:
    python selector.py data/clean/eval/windows.jsonl  --out data/clean/eval/selected.jsonl
    python selector.py data/clean/train/windows.jsonl --out data/clean/train/selected.jsonl

Method (pure Python, no packages; the same logic will be ported to C++ for the TV):
    1. TF-IDF sentence vectors (IDF learned from all windows in the input file;
       save it with --save-idf and reuse it on the TV with --idf).
    2. TextRank: PageRank over the sentence-similarity graph of the window.
    3. Boosts: names / numbers (facts), first sentence of a new story
       (new video, or right after a [Music] event), reporting verbs ("said", "announced").
    4. Penalties: questions, greetings and sign-offs, filler ("you know", "I think"),
       very short or very long sentences.
    5. MMR: skip a sentence that is too similar to one already picked (no repeats).
    6. Stops at --max-sents sentences or --max-words words (~256 T5 tokens), keeps time order.

Output: one line per window = the window record plus
    selected:   [{t, seg, text, score}]  in time order
    input_text: the selected sentences joined - this is what T5 (and the teacher) will see
    context_names: names in this window + the previous one (lets guard.py accept "Banks said..."
                   when the selected sentences only say "I"); names only, never stored raw text
"""
import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

STOP = set("""a an the and or but if then so of to in on at by for with from as is are was were be been
being it its this that these those there here i you he she we they me him her us them my your his our
their what which who whom whose when where why how all any both each few more most other some such no
nor not only own same than too very can will just do does did done have has had having would should could
may might must shall into over under again further once about above below up down out off also yeah okay
oh well like really right know think going get got say says said thing things lot one two""".split())

NAME = re.compile(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-zA-Z'\-]+(?:\s+[A-Z][a-zA-Z'\-]+)*)")
ACRONYM = re.compile(r"\b[A-Z]{2,}\b")
NUMBER = re.compile(r"\$?\b\d[\d,.]*\b%?|\b(one|two|three|four|five|six|seven|eight|nine|ten|"
                    r"hundred|thousand|million|billion|percent|first|second|third)\b", re.I)
REPORT = re.compile(r"\b(said|says|announced|reported|confirmed|told|according to|warned|accused|"
                    r"approved|passed|killed|injured|arrested|launched|signed|voted|ruled|acknowledged|"
                    r"denied|charged|sued|fined|banned|ordered|elected|resigned|testified|revealed)\b", re.I)
PERSONAL = re.compile(r"\b(i|i'm|i've|we|we're|we've|you|you're|my|our|your|me|us)\b", re.I)
OPINION_START = re.compile(r"^(well|so|look|listen|yeah|oh|now|you know|i think|i mean|unfortunately|"
                           r"frankly|honestly|of course|absolutely)\b", re.I)
GREETING = re.compile(r"\b(thanks? (you )?(so much )?for (being|joining|having)|good (evening|morning|"
                      r"afternoon)|welcome back|joins us now|good to (be|see) you|we appreciate it|"
                      r"stay with us|coming up|after the break|for the [\w ]{2,30}, i'?m|i'?m [A-Z]?\w+ \w+,? (in|at|reporting)|"
                      r"reporting from|back to you|that'?s all for)\b", re.I)
FILLER = re.compile(r"\b(you know|i mean|i think|kind of|sort of|let me|i guess)\b", re.I)


def tokens(text):
    return [w for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in STOP and len(w) > 2]


def cosine(a, b):
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def tfidf(text, idf, default_idf):
    tf = Counter(tokens(text))
    return {w: c * idf.get(w, default_idf) for w, c in tf.items()}


def pagerank(sim, d=0.85, iters=40):
    n = len(sim)
    if n == 0:
        return []
    out_w = [sum(row) or 1.0 for row in sim]
    pr = [1.0 / n] * n
    for _ in range(iters):
        pr = [(1 - d) / n + d * sum(sim[j][i] * pr[j] / out_w[j] for j in range(n)) for i in range(n)]
    return pr


def fact_score(text):
    names = len(NAME.findall(text)) + len(ACRONYM.findall(text))
    nums = len(NUMBER.findall(text))
    return min(names, 4) * 0.08 + min(nums, 3) * 0.10 + (0.10 if REPORT.search(text) else 0.0)


def story_starts(win, prev_seg):
    """Indexes of sentences that start a new story: new video, or first sentence after a [Music] event."""
    starts, seg = set(), prev_seg
    music = [e["end"] for e in win.get("events", []) if "music" in e["tag"]]
    for i, s in enumerate(win["sentences"]):
        if s.get("seg") != seg:
            starts.add(i)
            seg = s.get("seg")
        if any(0 <= s["t"] - m <= 8 for m in music):
            starts.add(i)
    return starts, seg


def window_names(win):
    """Multi-word capitalized names and acronyms in a window (not sentence-initial single words)."""
    found = set()
    for s in win["sentences"]:
        found.update(m for m in NAME.findall(s["text"]) if " " in m or m.isupper())
        found.update(ACRONYM.findall(s["text"]))
    return found


def select(win, idf, default_idf, args, prev_seg):
    sents = win["sentences"]
    vecs = [tfidf(s["text"], idf, default_idf) for s in sents]
    n = len(sents)
    sim = [[0.0 if i == j else cosine(vecs[i], vecs[j]) for j in range(n)] for i in range(n)]
    pr = pagerank(sim)
    top = max(pr) if pr else 1.0
    starts, last_seg = story_starts(win, prev_seg)

    scores = []
    for i, s in enumerate(sents):
        text, nw = s["text"], len(s["text"].split())
        sc = pr[i] / top                                   # 0..1 centrality
        sc += fact_score(text)
        if i in starts:
            sc += args.story_boost
        if text.rstrip().endswith("?"):
            sc *= 0.5
        if GREETING.search(text):
            sc *= 0.3
        if FILLER.search(text):
            sc *= 0.8
        if OPINION_START.search(text):
            sc *= 0.7                                      # "Well, unfortunately, I think..."
        personal = len(PERSONAL.findall(text)) / max(nw, 1)
        if personal > 0.08:
            sc *= 0.75                                     # interview talk; narration carries the facts
        if fact_score(text) == 0 and len(tokens(text)) < 5:
            sc *= 0.6                                      # low content: "In order to make this work."
        if nw < 6:
            sc *= 0.5
        elif nw > 45:
            sc *= 0.7
        scores.append(sc)

    picked, words = [], 0
    best = max(scores) if scores else 1.0
    for i in sorted(range(n), key=lambda k: -scores[k]):   # MMR-style greedy
        nw = len(sents[i]["text"].split())
        if len(picked) >= args.max_sents:
            break
        if words + nw > args.max_words and len(picked) >= args.min_sents:
            continue
        if len(picked) >= args.min_sents and scores[i] < args.min_rel * best:
            break                                          # beyond the minimum, only strong sentences
        if any(cosine(vecs[i], vecs[j]) > args.max_sim for j in picked):
            continue
        picked.append(i)
        words += nw
    picked.sort()                                          # back to time order
    sel = [{"t": sents[i]["t"], "seg": sents[i].get("seg"), "text": sents[i]["text"],
            "score": round(scores[i], 3)} for i in picked]
    return sel, last_seg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("windows", help="windows.jsonl from clean.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-sents", type=int, default=3)
    ap.add_argument("--max-sents", type=int, default=5)
    ap.add_argument("--max-words", type=int, default=190, help="~256 T5 tokens")
    ap.add_argument("--max-sim", type=float, default=0.5, help="skip sentences more similar than this")
    ap.add_argument("--min-rel", type=float, default=0.65,
                    help="after --min-sents, add a sentence only if its score >= this x the best score")
    ap.add_argument("--story-boost", type=float, default=0.25)
    ap.add_argument("--idf", help="load IDF from this json (use the training IDF for eval and the TV)")
    ap.add_argument("--save-idf", help="save the IDF learned from this file")
    args = ap.parse_args()

    wins = [json.loads(l) for l in Path(args.windows).open(encoding="utf-8")]

    if args.idf:
        idf = json.loads(Path(args.idf).read_text(encoding="utf-8"))
    else:
        df = Counter()
        for w in wins:
            for s in w["sentences"]:
                df.update(set(tokens(s["text"])))
        n_docs = sum(len(w["sentences"]) for w in wins) or 1
        idf = {t: round(math.log((n_docs + 1) / (c + 1)) + 1, 4) for t, c in df.items()}
        if args.save_idf:
            Path(args.save_idf).write_text(json.dumps(idf), encoding="utf-8")
    default_idf = max(idf.values()) if idf else 1.0

    n_sel, n_words, prev, prev_names = [], [], {}, {}
    with Path(args.out).open("w", encoding="utf-8") as f:
        for w in sorted(wins, key=lambda x: (x["stream_id"], x["idx"])):
            sel, prev[w["stream_id"]] = select(w, idf, default_idf, args, prev.get(w["stream_id"]))
            rec = {k: v for k, v in w.items() if k != "sentences"}
            rec["n_sentences_in"] = len(w["sentences"])
            rec["selected"] = sel
            rec["input_text"] = " ".join(s["text"] for s in sel)
            rec["n_words_selected"] = len(rec["input_text"].split())
            # names from the whole window + the previous window of the same stream (who is speaking, etc.)
            here = window_names(w)
            rec["context_names"] = sorted(here | prev_names.get(w["stream_id"], set()))
            prev_names[w["stream_id"]] = here
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_sel.append(len(sel))
            n_words.append(rec["n_words_selected"])

    if n_sel:
        n_words.sort()
        print(f"Windows: {len(n_sel)}   sentences picked per window: avg {sum(n_sel)/len(n_sel):.1f}")
        print(f"Words per selected input: min {n_words[0]}, median {n_words[len(n_words)//2]}, max {n_words[-1]} "
              f"(limit {args.max_words})")
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
