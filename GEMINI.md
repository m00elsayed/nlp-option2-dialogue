# NLP Final Project — Option 2: Multilingual Neural Dialogue Generation (ar-EG + en)

## 1. Core Task & Languages
- Task: Neural Dialogue Generation (context-aware, no predefined/rule-based replies).
- Languages: **Egyptian Arabic (`ar-EG`)** and **English (`en`)**.
- Strict rule: **Monolingual per language** — if user input is in Egyptian Arabic, reply MUST be in Egyptian Arabic; if input is in English, reply MUST be in English.

## 2. Dataset Direction
- Egyptian Arabic source (planned): Egyptian subset of ShawarmaChats (`Kamyar-zeinalipour/arabic_multi_dialect_dialogue` on Hugging Face / `KamyarZeinalipour/Shawarma-Chats` on GitHub; inspect exact `dialect` label values first before filtering).
- English source (planned): Public conversational dataset (e.g., DailyDialog, PersonaChat, or Cornell Movie Dialogs) aligned into the same unified schema: `conv_id`, `lang` (`ar-EG` / `en`), `context`, `response`.
- Use **ONE unified train / val / test split** with a **fixed random seed** (e.g., `SEED = 42`) saved to disk and reused identically by ALL 3 models.
- Document dataset licenses, domain mismatch (e.g., Wikipedia-grounded Egyptian vs. everyday English), and biases/limitations.

## 3. Mandatory Three Models & Hard Restrictions
- **Model 1 — Traditional Seq2Seq (LSTM or GRU):** Full encoder-decoder architecture in PyTorch (with Attention mechanism recommended).
- **Model 2 — Transformer From Scratch (PyTorch):** Implement Scaled Dot-Product Attention, Multi-Head Attention, Positional Encoding, Encoder, Decoder, Padding Mask, and Causal Mask manually.
  - **STRICTLY FORBIDDEN in Model 2:** `nn.Transformer`, `nn.TransformerEncoder`, `nn.TransformerDecoder`, `nn.MultiheadAttention`, or loading any pretrained complete Transformer architecture.
  - Allowed: PyTorch tensors/autograd/GPU, `nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.Dropout`, and external tokenization libraries.
- **Model 3 — Pretrained Seq2Seq Transformer:** Load a suitable multilingual pretrained seq2seq checkpoint via Hugging Face Transformers (e.g., `google/mt5-small`, `google/mt5-base`, or `facebook/mbart-large-50`), use its **own tokenizer**, format input-target pairs properly (with language tag/code where required), and fine-tune on train split.

## 4. Preprocessing & Tokenization Rules (ar-EG + en)
- **DO NOT** blindly strip punctuation (`?`, `؟`, `!`, `.`, `,`) — punctuation carries conversational intent.
- **DO NOT** blindly stem or aggressively remove stopwords in Egyptian Arabic dialogues (changes tone and meaning).
- Clean only noise (broken HTML, redundant whitespace, invalid/empty turns, exact duplicates, malformed rows) and keep Unicode intact.
- Any Arabic character normalization (e.g., `أ/إ/آ`, `ى/ي`, `ة/ه`, diacritics, tatweel) MUST be explicitly justified and documented — remember Egyptian Arabic has non-standard spelling variants.
- Explain tokenization differences clearly between Models 1–2 vocabulary/tokenizer and Model 3 pretrained subword tokenizer (especially how it splits Egyptian dialect words).

## 5. Training, Evaluation & Deliverables
- For ALL 3 models: track and plot **train & validation loss curves**, use an appropriate optimizer (e.g., Adam/AdamW/Adafactor), apply regularization (dropout, weight decay, gradient clipping), use **Early Stopping**, and save the best checkpoint.
- Log hyperparameter choices, **trainable parameter count**, **training time**, and hardware used.
- Evaluate on the exact same test split **per language (`ar-EG`, `en`) AND overall** using: `ROUGE-1/2/L`, `Distinct-1/2`, and multilingual `BERTScore`.
- Compare decoding strategies (Greedy vs. Beam Search vs. Top-k/Top-p sampling) and collect 10–15 qualitative examples (good AND failure cases in both languages).
- Keep notebooks clean, reproducible, well-commented, and free of hardcoded secrets/tokens.
- Any interactive app (Streamlit bonus) must run inference from the real trained checkpoints, not hardcoded replies.