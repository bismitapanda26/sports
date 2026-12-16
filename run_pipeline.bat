@echo off
REM Subtitle summarization pipeline - steps before teacher data generation.
REM Run from the project folder: D:\M.Tech_Material\subtitle_summerization
setlocal

echo === 1. Clean subtitles ===
REM eval first, so training can drop anything that repeats the evaluation set
python clean.py data\eval --out data\clean\eval --join-day || goto :error
python clean.py data\raw  --out data\clean\train --exclude-overlap-with data\clean\eval\sentences.jsonl || goto :error

echo === 2. Select key sentences (IDF learned on train, reused for eval and the TV) ===
python selector.py data\clean\train\windows.jsonl --out data\clean\train\selected.jsonl --save-idf data\clean\idf.json || goto :error
python selector.py data\clean\eval\windows.jsonl  --out data\clean\eval\selected.jsonl  --idf data\clean\idf.json || goto :error

echo === 3. 5/10/15-minute views (extractive for now) ===
python merge.py data\clean\eval\selected.jsonl --out data\clean\eval\views.jsonl --show 3 || goto :error

echo === 4. Readable review files ===
python view_clean.py data\clean\eval || goto :error

echo === 5. Fact-check self-test ===
python guard.py --selftest || goto :error

echo.
echo Done. Reports: data\clean\train\clean_report.txt and data\clean\eval\clean_report.txt
goto :eof

:error
echo.
echo Pipeline stopped at the step above - see the error message.
exit /b 1
