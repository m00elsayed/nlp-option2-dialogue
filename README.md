# Multilingual Neural Dialogue Generation (Option 2 — NLP Final Project)

A multilingual conversational response generation system supporting **Egyptian Arabic (`ar-EG`)** and **English (`en`)** (monolingual per language), comparing three distinct neural sequence-to-sequence architectures.

## 1. Datasets
- **Egyptian Arabic (`ar-EG`):** `Kamyar-zeinalipour/arabic_multi_dialect_dialogue` (Wikipedia-grounded Egyptian dialogues).
- **English (`en`):** `roskoN/dailydialog` (everyday conversational dialogues).
- **Splits (2-turn context, deduplicated):** Train `112,328` (`42,299 ar-EG` / `70,029 en`), Val `11,708`, Test `9,167`.

## 2. Implemented Models
1. **Model 1 — Traditional Seq2Seq:** 2-layer Bi-GRU Encoder + Bahdanau Attention + 2-layer GRU Decoder (`28.08M` params, custom 16k BPE).
2. **Model 2 — Transformer From Scratch:** 4-layer Encoder / 4-layer Decoder Pre-LN Transformer built completely from scratch in PyTorch without `nn.Transformer` or `nn.MultiheadAttention` (`11.47M` params, custom 16k BPE).
3. **Model 3 — Pretrained Transformer:** Fine-tuned `google/mt5-small` (`300.18M` params, 250.1k SentencePiece vocab) on a balanced 30k subset.

## 3. Evaluation Summary (Balanced Test Sample: 200 ar-EG + 200 en)
| Model | Best Val Loss (PPL) | Lang | BLEU | ROUGE-L | Distinct-1 | Distinct-2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 1 (Bi-GRU + Attn)** | 4.70 (110.08) | ar-EG | 0.66 | 7.70 | 39.18 | 72.90 |
| **Model 1 (Bi-GRU + Attn)** | 4.70 (110.08) | en | 1.21 | 8.07 | 26.88 | 59.19 |
| **Model 2 (Scratch Transformer)** | 4.28 (72.58) | ar-EG | 1.42 | 9.13 | 16.84 | 36.27 |
| **Model 2 (Scratch Transformer)** | 4.28 (72.58) | en | 0.61 | 7.68 | 17.06 | 36.31 |
| **Model 3 (Fine-Tuned mT5-small)** | 3.06 (21.40) | ar-EG | 0.24 | 4.98 | 24.18 | 51.83 |
| **Model 3 (Fine-Tuned mT5-small)** | 3.06 (21.40) | en | 0.43 | 5.18 | 21.33 | 39.16 |

## 4. Repository Structure
- `src/data_prep.py`: Reproducible dataset loading, cleaning, deduplication, and JSONL splitting.
- `notebooks/`: Modular notebooks for EDA/Tokenization, Models 1–3, Evaluation/Plots, and the Gradio Live Demo (Bonus 5.1).
- `results/`: Saved plots (`eda_overview.png`, `loss_curves.png`, demo screenshots) and JSON metrics.
- `report/`: Final project report (PDF).

## 5. Academic Integrity & AI Disclosure
AI coding assistants were used for code structuring, debugging, and documentation drafting. All architectures, training experiments, evaluations, and analyses were executed, verified, and understood by the team.
