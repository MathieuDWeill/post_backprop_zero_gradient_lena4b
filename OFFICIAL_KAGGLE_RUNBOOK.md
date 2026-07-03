# Official Kaggle Runbook

## 1. Create public notebook

Create a Kaggle Notebook attached to the competition. Set accelerator to T4 if available. Make notebook public before final submission.

## 2. Add public datasets as inputs

The competition provides no host dataset. Add public Kaggle datasets only. Suggested search terms:

- FineWeb
- RedPajama
- SlimPajama
- The Pile
- C4
- WikiText
- HellaSwag
- PIQA

Do not upload a private dataset. Do not use a checkpoint dataset.

## 3. First run: dev smoke mode

Set:

```python
OFFICIAL_4B = False
MAX_TRAIN_STEPS = 4096
```

Confirm:

- source scan passes;
- model trains;
- generation cell prints output;
- proxy benchmark cells print JSON.

## 4. Final run: official evidence mode

Set:

```python
OFFICIAL_4B = True
MAX_TRAIN_STEPS = as large as remaining wall clock allows
```

Capture in output:

- PRNG seed;
- trainable parameter count >= 4,000,000,000;
- wall-clock timer;
- memory snapshot;
- local loss curve;
- benchmark or proxy metrics;
- generated chat example.

## 5. Submit the Writeup

Copy `writeup/kaggle_writeup_draft.md` into Kaggle Writeup editor. Attach:

- public notebook;
- cover image;
- `assets/architecture_diagram.png`;
- `assets/memory_profile.png`;
- `assets/local_energy_curve.png`;
- YouTube video;
- GitHub repo URL.

Click Submit in the Writeup editor.

## 6. Last-minute triage

If official benchmark datasets are hard to attach, submit with proxy logs and clearly mark them as proxy. A clean valid artifact beats a broken notebook.
