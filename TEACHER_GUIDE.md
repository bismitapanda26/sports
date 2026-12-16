# Teacher data guide (official resources only)

Goal: good 1–2 line summaries of the selected sentences, written by a teacher model, then filtered by `guard.py`.
These pairs train T5. **Bad teacher data = bad T5**, so we test the teacher first on 200 windows before generating thousands.

Run every command from the project folder (`D:\M.Tech_Material\subtitle_summerization`).
Before starting: `run_pipeline.bat` has run, so `data\clean\train\selected.jsonl` and `data\clean\eval\selected.jsonl` exist.

---

## Step 1 – Teacher trial: 200 windows with office Gemini

1. Export 200 windows in batches of 25:
   ```
   python teacher.py export data\clean\train\selected.jsonl --out teacher\gemini_trial --limit 200 --batch 25
   ```
   This writes `batch_001.txt` … `batch_008.txt` into `teacher\gemini_trial`.

2. For each batch file:
   - Open a **new** Gemini chat (one chat per batch keeps the answers clean).
   - Paste the whole content of `batch_001.txt`.
   - Copy Gemini's whole reply into a new file `teacher\gemini_trial\reply_001.txt` (same number as the batch).
   - If the reply is not a JSON list, write: *"Resend as a JSON list only, no other text."*

3. Read the replies back; every summary is fact-checked automatically:
   ```
   python teacher.py import teacher\gemini_trial --selected data\clean\train\selected.jsonl --name gemini
   ```

4. Read the report it prints:

   | Line | Good value | If not |
   |---|---|---|
   | Pass fact check | **85% or more** | Look at the failures in `teacher.jsonl` (`guard_problems`): teacher inventing facts, or guard too strict? Send me 5 examples |
   | Words per summary | about 15–30, max 35 | Too long: tighten rule 5 in the prompt |
   | Copy ratio | 0.4–0.7 | Above 0.85: the teacher is just copying sentences; T5 will learn nothing new |

5. Check 30 summaries **by hand** (open `teacher.jsonl` in VS Code, or run the compare step below with one file).
   For each one ask: correct facts? Who said it is clear? Main point of the window?

---

## Step 2 – (Only if an office/team GPU machine is available) local model trial

Same 200 windows, for comparison:
```
python teacher.py ollama data\clean\train\selected.jsonl --model qwen2.5:7b --out teacher\qwen_trial --limit 200
python teacher.py compare teacher\gemini_trial\teacher.jsonl teacher\qwen_trial\teacher.jsonl
```
`--limit 200` with the same default `--seed` picks **exactly the same windows**, so the comparison is fair.
`compare` prints pass rate, length and copy ratio per teacher, and writes `teacher\compare_side_by_side.txt`
to read both summaries next to the source text.

---

## Step 3 – Decide the teacher

Pick the teacher with the **highest fact-check pass rate**, then better hand-check results.
Ties → prefer the local model (automatic, no pasting).

## Step 4 – Full training set

- Local model: same command as Step 2 with `--limit 8000` (runs overnight).
- Gemini only: `export` with `--limit 2500 --batch 25` = 100 pastes; spread over several days.
  2,500 good pairs is enough for a first fine-tuning round; add more later if needed.

Only summaries with `guard_ok: true` are used for training (the next script, `build_dataset.py`, filters them).

## Step 5 – Evaluation references (always Gemini, highest quality)

```
python teacher.py export data\clean\eval\selected.jsonl --out teacher\gemini_eval --limit 0 --batch 25
```
(`--limit 0` = all evaluation windows.) Paste, save replies, `import` with `--selected data\clean\eval\selected.jsonl`.
Check **50 of them by hand** – these are the answers T5 is graded against, so they must be right.

---

## Rules

- Use only office Gemini, or a local model on an office/team machine. No personal accounts.
- Never edit the prompt between batches of the same run – all summaries in one set must use the same rules.
  If you change the prompt, start a new folder (`gemini_trial2`) and compare.
- Keep every folder. The teacher name and folder go into the run log, so each T5 model can be traced to its data.
