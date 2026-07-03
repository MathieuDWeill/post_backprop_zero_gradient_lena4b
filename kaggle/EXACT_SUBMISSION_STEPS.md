# Exact Kaggle submission steps

1. Create a public GitHub repo and push this folder.
2. Open Kaggle > Code > New Notebook.
3. Upload or paste `notebooks/lena4b_kaggle_submission.ipynb`.
4. Add public Kaggle datasets only. Recommended minimal set:
   - WikiText or WikiText-103 for perplexity check.
   - HellaSwag for commonsense benchmark.
   - PIQA for physical reasoning benchmark.
   - One public text corpus inspired by FineWeb/RedPajama/SlimPajama/C4/The Pile for pretraining.
5. In the first notebook run, keep dev mode enabled. Confirm the audit cells pass.
6. Switch to official mode only when enough disk/time is available.
7. Commit notebook version and make it public.
8. Create Kaggle Writeup.
9. Paste `writeup/kaggle_writeup_draft.md`, edit only actual benchmark numbers.
10. Attach `assets/cover.png`, `assets/architecture_diagram.png`, `assets/memory_profile.png`, `assets/local_energy_curve.png`.
11. Attach the YouTube video link.
12. Attach the public notebook in Project Files.
13. Paste GitHub URL in Public Project Link.
14. Click Submit, not just Save.

## Final sanity sentence
Do not upload private training data, do not use pretrained assets, and do not let Codex introduce any gradient or optimizer call.
