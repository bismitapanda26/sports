#!/usr/bin/env python3
"""
guard.py - the fact check. A summary passes only if every fact-bearing token in it is supported
by the source sentences. If it fails, the TV shows the selected sentences instead (0% hallucination).

Checks (all deterministic, no model):
    1. Names       every capitalized name / acronym in the summary appears in the source
                   (case-insensitive, possessive 's and plural -s ignored, titles normalized: Sen. = Senator)
    2. Numbers     every number in the summary appears in the source, after normalizing
                   ("five" = 5, "$5 million" = 5000000, "100 percent" = 100%, "2,000" = 2000)
    3. Dates       months, weekdays, years - covered by 1 and 2
    4. Negation    a "not / no / never / n't / without" in the summary must exist in the source
    5. New words   share of summary content words not found in the source must stay under --max-new
                   (catches invented events; paraphrase still allowed)

Library use (selector -> T5 -> guard on the TV, and to filter teacher summaries):
    from guard import check
    ok, problems = check(summary, source_text)

CLI (filter a jsonl file that has 'input_text' and a summary field):
    python guard.py pairs.jsonl --summary-field summary --out checked.jsonl
    python guard.py --selftest
"""
import argparse
import json
import re
from pathlib import Path

TITLES = {"sen": "senator", "rep": "representative", "gov": "governor", "pres": "president",
          "dr": "doctor", "gen": "general", "sec": "secretary", "lt": "lieutenant", "col": "colonel",
          "sgt": "sergeant", "capt": "captain", "prof": "professor", "st": "saint", "mt": "mount",
          "u.s": "us", "u.s.": "us", "usa": "us", "u.k": "uk", "u.k.": "uk", "u.n": "un", "u.n.": "un"}
WORDNUM = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
           "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
           "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
           "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
           "hundred": 100, "dozen": 12, "half": 0.5, "first": 1, "second": 2, "third": 3}
SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
NEG = re.compile(r"\b(not|no|never|none|nobody|nothing|neither|nor|without|cannot)\b|n't\b", re.I)
COMMON_START = set("""a an the this that these those it its he she they we i you his her their our my
there here then now today yesterday tomorrow and but so also however meanwhile after before when while
as in on at for from with by of to if what who why how where one some many most several all both
officials authorities police lawmakers experts critics people residents""".split())
STOP = set("""a an the and or but if then so of to in on at by for with from as is are was were be been
being it its this that these those there here i you he she we they me him her us them my your his our
their what which who whom whose when where why how all any both each few more most other some such
can will just do does did done have has had having would should could may might must shall into over
under again about above below up down out off also very said says say told according amid after before
while during new""".split())


def norm_word(w):
    w = w.lower().strip(".,;:!?\"'()[]")
    w = re.sub(r"'s$|s'$", "", w)
    w = TITLES.get(w, w)
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 3 and w.endswith("es") and not w.endswith("ses"):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    return w


def word_set(text):
    return {norm_word(w) for w in re.findall(r"[A-Za-z][A-Za-z'.\-]*", text)}


def numbers(text):
    """Canonical numbers in text: '$5 million' -> 5000000.0, 'five' -> 5.0, '100%' -> 100.0."""
    out = set()
    toks = re.findall(r"\$?\d[\d,]*(?:\.\d+)?%?|[A-Za-z]+", text)
    i = 0
    while i < len(toks):
        t = toks[i].lower()
        val = None
        if re.match(r"\$?\d", t):
            try:
                val = float(t.strip("$%").replace(",", ""))
            except ValueError:
                val = None
        elif t in WORDNUM:
            val = float(WORDNUM[t])
        elif t in SCALE:                                  # bare "million" -> skip, unit only
            i += 1
            continue
        if val is not None:
            if i + 1 < len(toks) and toks[i + 1].lower() in SCALE:
                val *= SCALE[toks[i + 1].lower()]
                i += 1
            out.add(round(val, 4))
        i += 1
    return out


def names(text):
    """Capitalized words that are not just the first word of a sentence, plus acronyms.
    A sentence-initial word counts as a name only if it is not a common word."""
    found = set()
    for sent in re.split(r"(?<=[.!?])\s+", text.strip()):
        words = re.findall(r"[A-Za-z][A-Za-z'.\-]*", sent)
        for k, w in enumerate(words):
            core = w.strip(".'")
            if not core or not core[0].isupper():
                continue
            if k == 0 and core.lower() in COMMON_START:
                continue
            if k == 0 and core.lower() in STOP:
                continue
            found.add(core)
    return found


def check(summary, source, max_new=0.35, context_names=()):
    """Return (ok, problems). problems is a list of short strings.
    context_names: names seen earlier in the same broadcast (e.g. the speaker introduced a minute ago).
    They count as known names only - numbers, negation and new words are checked against `source` alone."""
    problems = []
    src_words = word_set(source)
    src_lower = source.lower()
    ctx_words = word_set(" ".join(context_names))

    for n in sorted(names(summary)):
        parts = [norm_word(p) for p in re.split(r"[\s\-]+", n) if p]
        if not all(p in src_words or p in src_lower or p in ctx_words for p in parts):
            problems.append(f"name not in source: {n}")

    src_nums = numbers(source)
    for v in sorted(numbers(summary)):
        if v not in src_nums:
            problems.append(f"number not in source: {int(v) if v == int(v) and v < 10000 else f'{v:,g}'}")

    if NEG.search(summary) and not NEG.search(source):
        problems.append("negation not in source: " + NEG.search(summary).group(0))

    content = [norm_word(w) for w in re.findall(r"[A-Za-z][A-Za-z'\-]+", summary)]
    content = [w for w in content if w not in STOP and len(w) > 2]
    if content:
        new = [w for w in content if w not in src_words and w not in src_lower and w not in ctx_words]
        share = len(new) / len(content)
        if share > max_new:
            problems.append(f"too many new words ({share:.0%}): {', '.join(sorted(set(new))[:6])}")

    return (not problems), problems


SELFTEST = [
    ("Senator Banks said NVIDIA spent over $5 million lobbying against his bill.",
     "In fact, Jensen Huang and NVIDIA spent over $5 million last year to lobby against a bill that I "
     "introduced. Senator Jim Banks, Republican from Indiana.", True),
    ("Sen. Banks said NVIDIA spent $50 million lobbying.",
     "Jensen Huang and NVIDIA spent over $5 million last year to lobby. Senator Jim Banks.", False),
    ("Police said three people were injured in the fire.",
     "Police say the fire started at noon. Fire crews reported three people were injured.", True),
    ("Police said five people were injured.",
     "Fire crews reported three people were injured.", False),
    ("Huang did not brief the committee.",
     "Huang briefed the committee on Tuesday.", False),
    ("Tim Cook met Huang in Beijing.",
     "Huang met officials in Washington to discuss chips.", False),
    ("MedCad designs custom implants for patients in Ukraine.",
     "MedCad has worked on four mission trips in Ukraine. Hairston's team designs custom-made medical "
     "implants for each patient.", True),
    ("The company was fined and its chief executive resigned after the scandal.",
     "Huang testified before the Senate about chip exports.", False),
]


def selftest():
    ok_all = True
    for summ, src, expect in SELFTEST:
        ok, probs = check(summ, src)
        mark = "PASS" if ok == expect else "WRONG"
        ok_all &= ok == expect
        print(f"[{mark}] expected {'ok  ' if expect else 'fail'} got {'ok  ' if ok else 'fail'} | {summ}")
        for p in probs:
            print(f"         - {p}")
    print("\nAll self-tests correct." if ok_all else "\nSome self-tests are wrong - check above.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs", nargs="?", help="jsonl with input_text and a summary field")
    ap.add_argument("--summary-field", default="summary")
    ap.add_argument("--source-field", default="input_text")
    ap.add_argument("--out")
    ap.add_argument("--context-field", default="context_names")
    ap.add_argument("--max-new", type=float, default=0.35)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest or not args.pairs:
        selftest()
        return

    rows = [json.loads(l) for l in Path(args.pairs).open(encoding="utf-8")]
    n_ok = 0
    out = Path(args.out or Path(args.pairs).with_suffix(".checked.jsonl"))
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            ok, probs = check(r.get(args.summary_field, ""), r.get(args.source_field, ""), args.max_new,
                              r.get(args.context_field, ()))
            r["guard_ok"], r["guard_problems"] = ok, probs
            n_ok += ok
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{n_ok}/{len(rows)} passed ({100 * n_ok / max(len(rows), 1):.1f}%)  -> {out}")


if __name__ == "__main__":
    main()
