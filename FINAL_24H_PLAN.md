# Final 24h Plan

## Hour 1 — GitHub and Kaggle setup

- Create public GitHub repo.
- Push the full repository.
- Create Kaggle Notebook attached to the competition.
- Add public datasets as inputs.

## Hour 2 — Dev execution

- Paste/upload `notebooks/lena4b_kaggle_submission.ipynb`.
- Run with `OFFICIAL_4B = False`.
- Fix only import/path bugs.
- Save successful output.

## Hour 3 — Official evidence execution

- Set `OFFICIAL_4B = True`.
- Run long enough to print parameter count and memory profile.
- Keep the run within the available wall clock.
- Export logs and generated report.

## Hour 4 — Writeup

- Paste `writeup/kaggle_writeup_draft.md` into Kaggle Writeup.
- Replace placeholder metrics with notebook logs.
- Do not claim official scores unless printed by the public notebook.

## Hour 5 — Video

Record using `video/video_script_3min.md`:

1. problem and constraints;
2. local update source code;
3. no graph storage;
4. 4B parameter count;
5. notebook output logs;
6. limitations.

## Hour 6 — Submit

- Attach notebook.
- Attach GitHub URL.
- Attach generated assets.
- Attach YouTube video.
- Click Submit on the Writeup.

## Emergency mode

If the official mode is too slow, submit the dev notebook plus official parameter-count evidence. A clean, honest, executable artifact is better than a broken full run.
