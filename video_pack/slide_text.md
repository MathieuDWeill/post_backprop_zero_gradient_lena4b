# Slide Text

## 01. LENA-4B
Auditable zero-gradient local learning
No backprop | No pretrained weights

## 02. Challenge
Can useful learning happen without a global reverse pass?
The submission favors auditability over inflated claims.

## 03. Core Idea
Context + candidate token -> local addresses
Positive token up, deterministic negative token down

## 04. Architecture
Byte tokenizer
Hash channels
4B signed int8 mutable slots

## 05. Local Update
q[a+] <- clip(q[a+] + eta)
q[a-] <- clip(q[a-] - eta)

## 06. Why No Backprop
No global activation graph
No optimizer state
No downstream error signal

## 07. Memory Methodology
AdamW-style training stores parameters, moments, gradients, activations
Local update mutates sparse int8 cells

## 08. Auditability
Static scan
Runtime guards
SHA-256 manifest
No checkpoint loading

## 09. Kaggle Notebook
Smoke mode runs fast
Official 4B mode is explicit
Scores come from executed logs

## 10. Limitations
Research artifact, not a finished frontier model
Honest metrics, public data only
