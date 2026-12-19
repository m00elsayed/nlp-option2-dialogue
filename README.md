# Multilingual Neural Dialogue Generation (Egyptian Arabic & English)

**Alexandria National University — Natural Language Processing Final Project (Option 2 + Bonus 5.1 & 5.2)**

- **Team:** Lan a3esh fe tokens aby
- **Instructor:** Dr. Christine Raouf Saad Basta | **TA:** Eng. Farida Mahmoud
- **Members:** Mohamed Elsayed Elsaeed (2305299), Adel Maged Moqbel El-Rashidy (2305291), Abdelaziz Shawky Abdelaziz (2305461), Ali Hassan Abdelrahim (2305462), Hassan Mohamed (2305356)

---

## 1. Datasets & Preprocessing
- **Egyptian Arabic (`ar-EG`):** ShawarmaChats (`Kamyar-zeinalipour/arabic_multi_dialect_dialogue`) — 8,455 train / 940 val / 493 test dialogues (2 overlapping `pageID` entries removed to prevent train-test leakage).
- **English (`en`):** DailyDialog (`roskoN/dailydialog`) — 11,118 train / 1,000 val / 1,000 test dialogues.
- **Cleaned Splits (`max_context_turns=2`, `normalize_ar=false`, deduplicated):**
  - **Train:** `112,328` pairs (`42,299 ar-EG` / `70,029 en`) — `6,022` duplicates removed.
  - **Validation:** `11,708` pairs (`4,703 ar-EG` / `7,005 en`) — `64` duplicates removed.
  - **Test:** `9,167` pairs (`2,469 ar-EG` / `6,698 en`) — `42` duplicates removed.

## 2. Implemented Models
1. **Model 1 — Traditional Seq2Seq (`28,075,136` params):** 2-layer Bi-GRU Encoder + Bahdanau Additive Attention + 2-layer GRU Decoder with custom 16,000-vocab SentencePiece BPE.
2. **Model 2 — Transformer From Scratch (`11,469,824` params):** 4-layer Encoder / 4-layer Decoder Pre-LN Transformer built completely from scratch in PyTorch without `nn.Transformer`, `nn.TransformerEncoder`, `nn.TransformerDecoder`, or `nn.MultiheadAttention`, using custom 16,000-vocab BPE and weight tying.
3. **Model 3 — Pretrained Transformer (`300,176,768` params):** `google/mt5-small` (250,000-vocab SentencePiece) fine-tuned in FP32 on a balanced 30,000-pair subset (`15k ar-EG` + `15k en`) for 3 epochs.

## 3. Unified Held-Out Test Evaluation (Matches Report Table 5)
*Cross-Entropy Loss & PPL computed on all `9,167` test pairs; SacreBLEU (`intl`), ROUGE-L, and Distinct-1/2 computed on a fixed stratified subset of `600` test pairs (`300 ar-EG` + `300 en`) with `no_repeat_ngram_size=3`, `repetition_penalty=1.2` (`num_beams=4` for mT5).*

| Model | Split | Test Loss | Test PPL | BLEU | ROUGE-L | Dist-1 | Dist-2 | 600-Reply Time | Live Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 1: Bi-GRU + Attn (28.1M)** | All | 4.1203 | 61.58 | 1.78 | 8.43 | 0.2979 | 0.6371 | 9.5 s | 31.1 ms |
| | ar-EG | 5.0916 | 162.65 | 1.59 | 7.96 | 0.3350 | 0.6621 | — | — |
| | en | 3.8097 | 45.14 | 1.73 | 8.90 | 0.2522 | 0.6043 | — | — |
| **Model 2: Scratch Transf. (11.5M)** | All | 3.7609 | 42.99 | 1.84 | 8.60 | 0.1488 | 0.3386 | 49.9 s | 67.5 ms |
| | ar-EG | 4.5638 | 95.94 | 2.00 | 9.70 | 0.1389 | 0.3095 | — | — |
| | en | 3.5042 | 33.25 | 1.65 | 7.50 | 0.1617 | 0.3780 | — | — |
| **Model 3: Fine-Tuned mT5 (300.2M)** | All | 3.0447 | 21.00 | 1.37 | 5.22 | 0.1888 | 0.3949 | 35.2 s | 506.5 ms |
| | ar-EG | 3.1804 | 24.06 | 0.71 | 4.70 | 0.1926 | 0.4272 | — | — |
| | en | 2.9895 | 19.88 | 1.66 | 5.75 | 0.1843 | 0.3555 | — | — |

## 4. Optional Extensions (Bonus 5.1 & 5.2)
- **Interactive Dialogue Studio (Bonus 5.1):** Live Gradio web app connected directly to all three trained checkpoints for side-by-side bilingual comparison, decoding control (Deterministic vs. Top-p), real-time latency measurement, and feedback logging.
- **Documentation-Based RAG Chatbot (Bonus 5.2):** Grounded QA assistant indexing `app_documentation.md` with `paraphrase-multilingual-MiniLM-L12-v2` (Cosine Similarity, threshold `0.25`) and `google/flan-t5-base`.

## 5. Repository Structure
- `src/data_prep.py`: Reproducible dataset loading, leakage removal, deduplication, and JSONL splitting.
- `notebooks/`: Modular notebooks (`01` EDA/Tokenizer, `02` Model 1, `03` Model 2, `04` Model 3, `05` Evaluation/Plots, `06` Live Demo).
- `results/`: Saved figures (`eda_overview.png`, `loss_curves.png`, live demo screenshots), `stats.json`, and `metrics_summary.json`.
- `report/`: Final project report PDF (`NLP Final Project Report - Lan a3esh fe tokens aby.pdf`).

## 6. Academic Integrity & AI Disclosure
In accordance with Alexandria National University's Academic Integrity policy, generative AI assistance (Google Gemini) was used for dependency debugging, pipeline structuring, and report editing. All datasets, architectures, training runs, evaluations, and live demonstrations were executed, verified, and understood firsthand by all five team members.
