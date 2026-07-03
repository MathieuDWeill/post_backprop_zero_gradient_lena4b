# 72-Hour Submission Checklist

## Must do before submit

1. Create a public GitHub repository from this folder.
2. Create a Kaggle Notebook for the competition and paste/import `notebooks/lena4b_kaggle_submission.ipynb`.
3. Add public Kaggle input datasets. Since the hackathon provides no dataset, use public corpus datasets only. Good search terms: `FineWeb`, `RedPajama`, `SlimPajama`, `The Pile`, `C4`, `WikiText`, `HellaSwag`, `PIQA`.
4. Set accelerator to T4 if available.
5. Run with `OFFICIAL_4B = True` only for final logs. Use `False` for debugging.
6. Confirm the notebook prints:
   - deterministic seed values,
   - `trainable_parameter_count >= 4000000000`,
   - wall-clock training time,
   - memory counters,
   - benchmark/proxy outputs,
   - no pretrained asset load.
7. Run `python scripts/anti_dq_scan.py .` locally before pushing.
8. Generate media assets using `python scripts/make_assets.py --out assets`, or better, replace them with final run charts.
9. Paste `writeup/kaggle_writeup_draft.md` into a Kaggle Writeup and edit the measured numbers.
10. Record a 3-5 minute video using `video/video_script_3min.md`.
11. Attach notebook, GitHub link, assets, and video to the Kaggle Writeup.
12. Click **Submit** on the writeup before the deadline.

## Things not to do

- Do not use any pretrained model/checkpoint/embedding.
- Do not call gradient engines or standard optimizers.
- Do not use private uploads as training data.
- Do not claim proxy metrics are official benchmark scores.
- Do not leave the notebook private.
- Do not hide limitations; judges reward auditability.

## Suggested final positioning

Use this as a serious exploratory submission: “LENA-4B tests whether a 4B-scale local associative energy memory can satisfy the zero-gradient and memory-efficiency constraints, while making the gap to benchmark-grade language modeling explicit.”
