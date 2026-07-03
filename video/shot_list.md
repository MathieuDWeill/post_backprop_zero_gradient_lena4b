# 3–5 minute video shot list

0:00–0:20 — Problem and constraint: show challenge page and constraints.
0:20–1:10 — Architecture: show `assets/architecture_diagram.png` and explain context + candidate token -> hashed local addresses -> energy score.
1:10–2:10 — Code walkthrough: open `src/pbzg/lena4b.py`, point to `local_update`, explain positive increment / local negative decrement.
2:10–2:50 — Audit safeguards: run `python scripts/final_audit.py` and `python scripts/anti_dq_scan.py`.
2:50–3:40 — Kaggle notebook: show determinism, public dataset ingestion, 4B initialization, training timer, benchmarks.
3:40–4:30 — Results and limitations: show memory chart, energy curve and honest benchmark outputs.
