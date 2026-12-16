#!/usr/bin/env python3
"""
teacher.py - get teacher summaries for selected windows, using OFFICIAL resources only.

Mode 1: office Gemini web chat (batch paste)
    python teacher.py export data/clean/train/selected.jsonl --out teacher/gemini --limit 200 --batch 25
        -> teacher/gemini/batch_001.txt ...  Paste each file into Gemini, save the reply as
           teacher/gemini/reply_001.txt (same number).
    python teacher.py import teacher/gemini --selected data/clean/train/selected.jsonl --name gemini
        -> teacher/gemini/teacher.jsonl  (every summary already fact-checked by guard.py)

Mode 2: local model through Ollama (only if an office/team GPU machine is available)
    python teacher.py ollama data/clean/train/selected.jsonl --model qwen2.5:7b --out teacher/qwen --limit 200

Compare teachers on the same windows:
    python teacher.py compare teacher/gemini/teacher.jsonl teacher/qwen/teacher.jsonl
"""
import argparse
import json
import random
import re
import sys
import urllib.request
from pathlib import Path

from guard import check

RULES = """You write short news summaries for a TV screen.
Rules - follow every one:
1. Use ONLY facts stated in the TEXT. No background knowledge, no guesses.
2. Copy names exactly as written in the TEXT, even if they look misspelled.
3. Keep numbers and dates exactly as written. Do not turn "last year" or "today" into a date.
4. Attribute claims and opinions: "Senator Banks said ...", "police say ...".
   Never state an accusation or opinion as a fact. If the speaker is "I", use a name from
   CONTEXT NAMES only if it clearly is the speaker; otherwise write "the senator said" or "a guest said".
5. 1 or 2 sentences, at most 35 words in total.
6. If the TEXT contains two unrelated stories, summarize the main one only.
7. Plain, neutral wording. No opinions of your own, no "this report says"."""

BATCH_HEAD = RULES + """

Below is a JSON list of items. For EACH item write one summary of its TEXT.
Reply with ONLY a JSON list, no other words, in exactly this form:
[{"id": "<id>", "summary": "<summary>"}, ...]

ITEMS:
"""


def load(path):
    return [json.loads(l) for l in Path(path).open(encoding="utf-8")]


def pick(rows, limit, seed, min_words=25):
    rows = [r for r in rows if r.get("n_words_selected", 0) >= min_words]
    random.Random(seed).shuffle(rows)
    return rows[:limit] if limit else rows


def item(r):
    return {"id": r["window_id"], "context_names": r.get("context_names", [])[:12], "text": r["input_text"]}


def copy_ratio(summary, source):
    """Share of summary word-trigrams found in the source: 1.0 = copied, 0 = fully reworded."""
    w = re.findall(r"\w+", summary.lower())
    src = " ".join(re.findall(r"\w+", source.lower()))
    tri = [" ".join(w[i:i + 3]) for i in range(len(w) - 2)]
    return sum(t in src for t in tri) / len(tri) if tri else 0.0


def finish(rows_by_id, summaries, name, out_path):
    """Fact-check every summary, write teacher.jsonl, print a quality report."""
    n_ok, words, copies, missing = 0, [], [], 0
    with Path(out_path).open("w", encoding="utf-8") as f:
        for wid, r in rows_by_id.items():
            s = (summaries.get(wid) or "").strip()
            if not s:
                missing += 1
                continue
            ok, probs = check(s, r["input_text"], context_names=r.get("context_names", ()))
            n_ok += ok
            words.append(len(s.split()))
            copies.append(copy_ratio(s, r["input_text"]))
            f.write(json.dumps({"window_id": wid, "input_text": r["input_text"],
                                "context_names": r.get("context_names", []), "summary": s,
                                "teacher": name, "guard_ok": ok, "guard_problems": probs},
                               ensure_ascii=False) + "\n")
    n = len(words)
    print(f"\nTeacher '{name}': {n} summaries ({missing} missing)")
    if n:
        print(f"  Pass fact check : {n_ok}/{n} = {100 * n_ok / n:.1f}%   <- higher is better")
        print(f"  Words per summary: avg {sum(words) / n:.1f}, max {max(words)}   (target <= 35)")
        print(f"  Copy ratio       : avg {sum(copies) / n:.2f}   (0.4-0.7 good; >0.85 = just copying)")
    print(f"  -> {out_path}")


def cmd_export(a):
    rows = pick(load(a.selected), a.limit, a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_b = 0
    for i in range(0, len(rows), a.batch):
        n_b += 1
        chunk = [item(r) for r in rows[i:i + a.batch]]
        (out / f"batch_{n_b:03d}.txt").write_text(BATCH_HEAD + "[\n" + ",\n".join(json.dumps(c, ensure_ascii=False) for c in chunk) + "\n]",
                                                  encoding="utf-8")
    (out / "window_ids.json").write_text(json.dumps([r["window_id"] for r in rows]), encoding="utf-8")
    print(f"Wrote {n_b} batch files ({len(rows)} windows) to {out}")
    print("Paste each batch_NNN.txt into Gemini; save its reply as reply_NNN.txt in the same folder.")


def parse_reply(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return {}
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}
    return {d.get("id"): d.get("summary", "") for d in data if isinstance(d, dict)}


def cmd_import(a):
    folder = Path(a.folder)
    rows = {r["window_id"]: r for r in load(a.selected)}
    wanted = json.loads((folder / "window_ids.json").read_text(encoding="utf-8"))
    summaries, bad = {}, []
    for rep in sorted(folder.glob("reply_*.txt")):
        got = parse_reply(rep.read_text(encoding="utf-8"))
        if not got:
            bad.append(rep.name)
        summaries.update(got)
    if bad:
        print("Could not read JSON in:", ", ".join(bad), "- ask Gemini to resend that batch as JSON only.")
    finish({w: rows[w] for w in wanted if w in rows}, summaries, a.name, folder / "teacher.jsonl")


def cmd_ollama(a):
    rows = pick(load(a.selected), a.limit, a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for k, r in enumerate(rows, 1):
        it = item(r)
        prompt = (RULES + f"\n\nCONTEXT NAMES: {', '.join(it['context_names']) or 'none'}\n"
                  f"TEXT: {it['text']}\n\nReply with ONLY the summary.")
        body = json.dumps({"model": a.model, "prompt": prompt, "stream": False,
                           "options": {"temperature": 0.2, "num_predict": 120}}).encode()
        req = urllib.request.Request(a.host + "/api/generate", body, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                summaries[r["window_id"]] = json.loads(resp.read())["response"].strip().strip('"')
        except Exception as e:                                        # keep going on one failure
            print(f"  failed {r['window_id']}: {e}")
        if k % 25 == 0:
            print(f"  {k}/{len(rows)}")
    finish({r["window_id"]: r for r in rows}, summaries, a.model, out / "teacher.jsonl")


def cmd_compare(a):
    sets = [{r["window_id"]: r for r in load(p)} for p in a.files]
    common = set.intersection(*(set(s) for s in sets))
    print(f"{len(common)} windows summarized by all {len(sets)} teachers\n")
    print(f"{'teacher':25s} {'pass':>6s} {'words':>6s} {'copy':>6s}")
    for p, s in zip(a.files, sets):
        rs = [s[w] for w in common]
        if not rs:
            continue
        ok = sum(r["guard_ok"] for r in rs) / len(rs)
        wd = sum(len(r["summary"].split()) for r in rs) / len(rs)
        cp = sum(copy_ratio(r["summary"], r["input_text"]) for r in rs) / len(rs)
        print(f"{rs[0]['teacher'][:25]:25s} {ok:6.1%} {wd:6.1f} {cp:6.2f}")
    side = Path(a.files[0]).parent.parent / "compare_side_by_side.txt"
    with side.open("w", encoding="utf-8") as f:
        for w in sorted(common)[:a.show]:
            f.write(f"=== {w}\nTEXT: {sets[0][w]['input_text']}\n")
            for s in sets:
                r = s[w]
                f.write(f"  [{r['teacher']}] {'OK ' if r['guard_ok'] else 'FAIL'} {r['summary']}\n")
                for pr in r["guard_problems"]:
                    f.write(f"        - {pr}\n")
            f.write("\n")
    print(f"\nSide-by-side for manual review: {side}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export"); e.add_argument("selected"); e.add_argument("--out", required=True)
    e.add_argument("--limit", type=int, default=200); e.add_argument("--batch", type=int, default=25)
    e.add_argument("--seed", type=int, default=7)
    i = sub.add_parser("import"); i.add_argument("folder"); i.add_argument("--selected", required=True)
    i.add_argument("--name", default="gemini")
    o = sub.add_parser("ollama"); o.add_argument("selected"); o.add_argument("--out", required=True)
    o.add_argument("--model", default="qwen2.5:7b"); o.add_argument("--host", default="http://localhost:11434")
    o.add_argument("--limit", type=int, default=200); o.add_argument("--seed", type=int, default=7)
    c = sub.add_parser("compare"); c.add_argument("files", nargs="+"); c.add_argument("--show", type=int, default=50)
    a = ap.parse_args()
    {"export": cmd_export, "import": cmd_import, "ollama": cmd_ollama, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
