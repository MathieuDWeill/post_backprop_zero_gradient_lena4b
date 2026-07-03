# 3-5 minute video script

## 0:00 — Problem
This hackathon asks whether we can train a conversational language model without global error propagation. My submission is LENA-4B, a Local Energy N-gram Associative model.

## 0:30 — Model
The model has four billion mutable signed memory slots initialized from random seed 42. Each context and candidate token maps through deterministic hash channels into a few addresses.

## 1:15 — Update rule
Here is the key code: positive token addresses are increased, deterministic negative token addresses are decreased. The update touches only the current context addresses. There is no terminal sequence loss driving changes through earlier layers.

## 2:00 — Memory
The memory table is stored as signed bytes, so the four billion mutable scalars fit around four gigabytes before overhead. Each token touches only sixteen slots with the default eight channels.

## 2:45 — Run
The Kaggle notebook prints the seed, public input files, parameter count, wall-clock training time, memory profile, smoke generations, and benchmark output fields.

## 3:30 — Limitations
This is a transparent research attempt. The official benchmark thresholds are extremely high for a random 4B model under three hours. The contribution is the auditable local update mechanism and reproducible 4B zero-base artifact.
