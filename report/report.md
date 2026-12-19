<div class="report-header">
  <div class="top-bar-navy"></div>
  <div class="top-bar-accent"></div>
  <div class="institution-kicker">ALEXANDRIA NATIONAL UNIVERSITY &nbsp;|&nbsp; NATURAL LANGUAGE PROCESSING FINAL PROJECT</div>
  <h1>Multilingual Neural Dialogue Generation<br>(Egyptian Arabic &amp; English)</h1>
  <p class="report-subtitle">Option 2: A Comparative Study of Recurrent Attention, From-Scratch Transformer, and Fine-Tuned Pretrained Seq2Seq Architectures with Live Interactive Studio &amp; Documentation RAG</p>
</div>

<table class="meta-table">
  <tbody>
    <tr>
      <td class="meta-label">TEAM NAME</td>
      <td class="meta-value"><strong>Lan a3esh fe tokens aby</strong></td>
      <td class="meta-label">INSTRUCTOR</td>
      <td class="meta-value">Dr. Christine Raouf Saad Basta</td>
    </tr>
    <tr>
      <td class="meta-label">COURSE</td>
      <td class="meta-value">Natural Language Processing</td>
      <td class="meta-label">TEACHING ASST.</td>
      <td class="meta-value">Eng. Farida</td>
    </tr>
    <tr>
      <td class="meta-label">TEAM MEMBERS</td>
      <td class="meta-value" colspan="3">Mohamed Elsayed Elsaeed (<strong>2305299</strong>) &bull; Adel Maged Moqbel El-Rashidy (<strong>2305291</strong>) &bull; Abdelaziz Shawky Abdelaziz (<strong>2305461</strong>) &bull; Ali Hassan Abdelrahim (<strong>2305462</strong>) &bull; Mahmoud Hassan Mohamed (<strong>2305356</strong>)</td>
    </tr>
  </tbody>
</table>

**Executive Summary — Key Experimental Findings Across All Three Architectures (Test Split: 9,167 Pairs)**

| Model Architecture | Parameters | Epoch Time (T4) | Test PPL (All) | BLEU / ROUGE-L | Live Latency |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Model 1:** Bi-GRU + Bahdanau Attention | 28.08M | ~262 s | 61.58 | 1.78 / 8.43 | **31.1 ms** |
| **Model 2:** From-Scratch Transformer (No `nn.Transformer`) | **11.47M** | **~127 s** | 42.99 | **1.84 / 8.60** | 67.5 ms |
| **Model 3:** Fine-Tuned `google/mt5-small` (FP32) | 300.18M | ~695 s | **21.00** | 1.37 / 5.22 | 506.5 ms |

## 01 Introduction

Neural dialogue generation aims to produce contextually relevant, fluent, and coherent conversational responses directly from user input and prior dialogue history, without relying on hand-crafted rules or retrieval templates. Building a multilingual dialogue system introduces substantial linguistic challenges: the system must handle distinct writing scripts, morphological richness, and domain-specific conversational styles while maintaining strict monolingual consistency per language—replying in Egyptian Arabic when prompted in Egyptian Arabic, and in English when prompted in English.

In this project (Option 2), team **Lan a3esh fe tokens aby** designs, trains, evaluates, and compares three distinct sequence-to-sequence (Seq2Seq) paradigms on a unified bilingual dataset covering Egyptian Arabic (`ar-EG`) and English (`en`): (1) a traditional **Bi-GRU with Bahdanau Attention** baseline, (2) a complete **Encoder-Decoder Transformer implemented entirely from scratch** in PyTorch without high-level Transformer modules, and (3) a **pretrained multilingual Transformer (`google/mt5-small`)** fine-tuned on our dialogue splits. Beyond the core requirements, we deliver both optional extensions: a live **Interactive Dialogue Studio (Bonus 5.1)** connected directly to all three trained checkpoints and a grounded **Documentation-Based RAG Chatbot (Bonus 5.2)**.

## 02 Dataset Description & Exploratory Data Analysis

To satisfy the bilingual requirement with authentic conversational data, we merged two publicly available dialogue corpora into a unified JSONL schema (`lang`, `context`, `response`):

- **Egyptian Arabic (`ar-EG`):** *ShawarmaChats* (`Kamyar-zeinalipour/arabic_multi_dialect_dialogue`), consisting of multi-turn Egyptian dialect conversations grounded in informational topics (8,455 training dialogues, 940 validation dialogues created via a 10% dialogue-level split with `seed=42`, and 493 test dialogues).
- **English (`en`):** *DailyDialog* (`roskoN/dailydialog`), consisting of everyday human-written English conversations covering daily life, commerce, and social interactions (11,118 training, 1,000 validation, and 1,000 test dialogues).

During exploratory data analysis and integrity auditing, we detected and resolved two critical data-quality issues: (1) **train-test leakage** in ShawarmaChats, where 2 overlapping `pageID` entries appeared in both train and test and were removed; and (2) **exact duplicate context-response pairs**, resulting in the removal of 6,022 duplicates from `train`, 64 from `val`, and 42 from `test`. Table 1 details the final cleaned corpus statistics.

**Table 1: Final Cleaned Bilingual Dataset Splits and Utterance Length Statistics**

| Split | Language | Dialogues | Cleaned Pairs | Avg / Max Context (Words) | Avg / Max Response (Words) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Train** | Egyptian Arabic (`ar-EG`) | 8,455 | 42,299 | 15.74 / 34 | 8.49 / 19 |
| **Train** | English (`en`) | 11,118 | 70,029 | 22.52 / 278 | 11.72 / 254 |
| **Train Total** | **Bilingual Combined** | **19,573** | **112,328** | **—** | **—** |
| **Validation** | `ar-EG` / `en` | 940 / 1,000 | 4,703 / 7,005 (**11,708**) | 15.65 / 22.31 (avg) | 8.45 / 11.54 (avg) |
| **Test** | `ar-EG` / `en` | 493 / 1,000 | 2,469 / 6,698 (**9,167**) | 15.78 / 22.62 (avg) | 8.55 / 11.86 (avg) |

<figure class="report-figure">
  <img src="../results/figures/eda_overview.png" alt="Figure 1: Dataset split sizes and utterance length distributions" />
  <figcaption><strong>Figure 1:</strong> Bilingual dataset overview — cleaned pair counts across Train/Val/Test splits and word-length distributions for contexts and responses in Egyptian Arabic (<code>ar-EG</code>) and English (<code>en</code>).</figcaption>
</figure>

**Dataset Limitations & Structural Biases:** Two dataset characteristics directly influenced downstream generation behavior: (1) *Language Imbalance*, with English representing 62.3% of training pairs (70,029 vs. 42,299 `ar-EG`); and (2) *Domain Mismatch*, where DailyDialog reflects casual everyday speech while ShawarmaChats is heavily weighted toward encyclopedic, Wikipedia-style informational exchanges. As confirmed in our error analysis, models trained on this mixture occasionally answer casual Egyptian greetings with informational phrasing.

## 03 Data Preprocessing & Tokenization

**Task-Appropriate Preprocessing:** In accordance with dialogue-modeling best practices, we deliberately avoided blind text normalization or punctuation stripping (`normalize_ar=false`). Punctuation marks (such as question marks `؟` / `?` and commas) encode essential conversational intent, and preserving authentic Egyptian Arabic orthography prevents meaning distortion. Each sample pairs up to `max_context_turns=2` preceding utterances joined by `" || "` with the target reply, filtering out degenerate turns shorter than `min_chars=2`.

**Tokenization Pipelines & Cross-Tokenizer Implications:** We implemented two subword tokenization strategies aligned with our model families:

- **Shared SentencePiece BPE (16,000 Vocabulary) for Models 1 & 2:** Trained strictly on `train.jsonl` to prevent test vocabulary leakage. Explicit control IDs (`PAD=0`, `UNK=1`, `BOS=2`, `EOS=3`) and language/turn markers (`<ar-EG>`, `<en>`, `<sep>`) structure inputs as `<lang> turn1 <sep> turn2 <EOS>` with sequence bounds `MAX_SRC_LEN=96` and `MAX_TGT_LEN=64`.
- **Pretrained mT5 SentencePiece (250,000 Vocabulary) for Model 3:** Uses the official multilingual Unigram SentencePiece tokenizer bundled with `google/mt5-small`, formatted with natural-language task prefixes (`"reply ar-EG: ..."` and `"reply en: ..."`) and target padding masked with `-100`. Because the two tokenizers differ vastly in vocabulary size (16k vs. 250k), perplexity is directly comparable 1-to-1 between Model 1 and Model 2, whereas cross-tokenizer comparison with Model 3 is anchored on text-level metrics (BLEU, ROUGE-L, Distinct-1/2) and qualitative inspection. Empirically, on the Egyptian Arabic diagnostic prompt (*"سمعت عن مدينة اسمها أبردين في إسكتلندا؟"*), our domain-specific 16k BPE produces **13 tokens** versus **22 tokens** for `mT5` (and **10 vs. 15 tokens** on *"What do you usually do on weekends?"*), reflecting how mT5 allocates its 250k vocabulary across 101 languages.

## 04 Model Architectures

All three systems implement the Encoder-Decoder Seq2Seq paradigm, progressing from recurrent additive attention to self-attention built from first principles, and finally to large-scale multilingual pretraining. Table 2 contrasts their architectural specifications.

**Table 2: Architectural Specifications of the Three Implemented Dialogue Models**

| Specification | Model 1: Bi-GRU + Bahdanau | Model 2: Scratch Transformer | Model 3: Fine-Tuned mT5-small |
| :--- | :--- | :--- | :--- |
| **Architecture Family** | Recurrent Seq2Seq + Additive Attention | Pre-LN Transformer (100% From Scratch) | Pretrained Multilingual T5 Seq2Seq |
| **Trainable Parameters** | 28,075,136 | **11,469,824** | 300,176,768 |
| **Encoder / Decoder Depth** | 2-layer Bi-GRU / 2-layer GRU | 4 Encoder / 4 Decoder Layers | 8 Encoder / 8 Decoder Layers |
| **Hidden / Model Dim** | `emb=256`, `hid=256` (512 Bi-GRU) | `d_model=256`, `n_heads=8`, `d_ff=1024` | `d_model=512`, `n_heads=6`, `d_ff=1024` |
| **Tokenizer & Vocab** | Custom BPE (16,000) | Custom BPE (16,000) + Weight Tying | mT5 SentencePiece (250,000) |

### 4.1 Model 1: Traditional Seq2Seq (Bi-GRU + Bahdanau Attention)

The encoder embeds source tokens and processes them through a 2-layer Bidirectional GRU using packed padded sequences, projecting concatenated forward/backward final hidden states through a `tanh` bridge layer to initialize the decoder. At each decoding step *t*, Bahdanau additive attention computes alignment scores *e*<sub>*t,i*</sub> = *v*<sup>*T*</sup> tanh(*W*<sub>*enc*</sub> *h*<sub>*i*</sub> + *W*<sub>*dec*</sub> *s*<sub>*t*&minus;1</sub>) over unmasked encoder states, produces a weighted context vector *c*<sub>*t*</sub>, and feeds [*emb*(*y*<sub>*t*</sub>); *c*<sub>*t*</sub>] into a 2-layer GRU. The output projection maps [*o*<sub>*t*</sub>; *c*<sub>*t*</sub>; *emb*(*y*<sub>*t*</sub>)] (dimension 1,024) to the 16,000-token vocabulary.

### 4.2 Model 2: Complete Transformer Implemented From Scratch

In strict compliance with Option 2 implementation restrictions, Model 2 (`ScratchTransformerSeq2Seq`) is implemented **entirely from scratch using core PyTorch primitives** (`nn.Linear`, `nn.LayerNorm`, `nn.Embedding`) with **zero usage** of `nn.Transformer`, `nn.TransformerEncoder`, `nn.TransformerDecoder`, or `nn.MultiheadAttention`. Its custom modules include:

- **Sinusoidal Positional Encoding:** Injects sequence order into scaled token embeddings (*emb*(*x*) &times; &radic;*d*<sub>*model*</sub>).
- **Scaled Dot-Product & Multi-Head Attention:** Projects *Q*, *K*, *V* into 8 parallel heads (*d*<sub>*k*</sub> = 32), computes *softmax*(*Q K*<sup>*T*</sup> / &radic;*d*<sub>*k*</sub>) *V* in FP32 for numerical stability under mixed precision, and concatenates heads via `W_o`.
- **Explicit Padding & Causal Masking:** `make_src_mask` masks padding tokens (`src != PAD_ID`); `make_tgt_mask` intersects target padding masks with a lower-triangular causal mask (`torch.tril`) to enforce autoregressive generation.
- **Pre-LN Encoder & Decoder Layers with Weight Tying:** Each encoder layer applies Pre-LN Multi-Head Self-Attention and a GELU Position-wise Feed-Forward Network (`256 → 1024 → 256`) with residual connections. Each decoder layer chains Masked Self-Attention, Encoder-Decoder Cross-Attention, and FFN. Tying output projection weights to the embedding matrix (`fc_out.weight = emb.weight`) reduces trainable parameters to 11.47M.

### 4.3 Model 3: Pretrained Multilingual Transformer (`google/mt5-small`)

Model 3 loads the official Hugging Face `google/mt5-small` Encoder-Decoder checkpoint (300.18M parameters), pretrained on the mC4 corpus spanning 101 languages including Arabic and English. Fine-tuning adapts its multilingual representations to our bilingual dialogue style via task-prefixed text-to-text supervision.

## 05 Model Training, Hyperparameters & Engineering Challenges

All models were trained on an NVIDIA T4 GPU (15 GB VRAM) in Google Colab with fixed random seed (`SEED=42`), gradient clipping (`CLIP=1.0`), per-epoch validation monitoring, and automatic best-checkpoint persistence to Google Drive. Tables 3 and 4 summarize the training configurations and convergence trajectories.

**Table 3: Training Hyperparameters, Precision, and Convergence Summary**

| Training Parameter | Model 1 (Bi-GRU) | Model 2 (Scratch Transformer) | Model 3 (`mt5-small`) |
| :--- | :--- | :--- | :--- |
| **Training Data Used** | Full 112,328 pairs | Full 112,328 pairs | 30,000 balanced (15k `ar-EG` + 15k `en`) |
| **Optimizer & Schedule** | AdamW (`lr=1e-3`, ReduceLROnPlateau, TF 0.5, Drop 0.2) | AdamW (`lr=5e-4`, 800 warmup + cosine) | AdamW (`lr=3e-4`, 10% warmup + cosine) |
| **Batch Size & Precision** | Batch 128, AMP FP16, Label Smooth 0.05 | Batch 128, AMP FP16, Label Smooth 0.05 | Batch 16 &times; 2 accum (eff. 32), FP32 |
| **Epochs & Time / Epoch** | 12 epochs (~262 s/epoch) | 10 epochs (**~127.2 s/epoch**) | 3 epochs (~695.5 s/epoch) |
| **Best Validation Epoch** | Epoch 6 (Overfitting after Ep 6) | Epoch 10 (Smooth convergence) | Epoch 3 (Steady descent) |
| **Best Val Loss / Val PPL** | 4.7012 / 110.08 | 4.2847 / 72.58 | **3.0635 / 21.40** |

**Table 4: Training and Validation Loss Progression Across Key Epochs**

| Model & Epoch Trajectory | Ep 1 (Tr / Val) | Ep 2 (Tr / Val) | Ep 3 (Tr / Val) | Ep 6 (Tr / Val) | Final Ep (Tr / Val) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Model 1 (Bi-GRU, 12 Ep)** | 6.06 / 5.19 | 5.58 / 4.89 | 5.35 / 4.77 | 4.85 / **4.70** (best) | 4.17 / 4.76 (Ep 12) |
| **Model 2 (Scratch Transformer, 10 Ep)** | 6.34 / 5.29 | 5.09 / 4.87 | 4.80 / 4.66 | 4.35 / 4.36 | 4.14 / **4.28** (Ep 10) |
| **Model 3 (Fine-Tuned mT5-small, 3 Ep)** | 5.80 / 3.21 | 3.48 / 3.09 | 3.34 / **3.06** | — | 3.34 / **3.06** (Ep 3) |

<figure class="report-figure">
  <img src="../results/figures/loss_curves.png" alt="Figure 2: Training and Validation Loss Curves for All Three Models" />
  <figcaption><strong>Figure 2:</strong> Training and Validation Loss Curves for All Three Models. Panel 1: Model 1 (Bi-GRU + Bahdanau, best Epoch 6). Panel 2: Model 2 (Scratch Transformer, best Epoch 10). Panel 3: Model 3 (Fine-Tuned mT5-small, best Epoch 3). Vertical dashed lines mark best-checkpoint epochs.</figcaption>
</figure>

> **KEY ENGINEERING & TRAINING CHALLENGES DIAGNOSED AND RESOLVED**
>
> - **Weight-Tying Logit Explosion in Model 2:** On the initial run, default PyTorch `nn.Embedding` variance (*&sigma;*=1) combined with weight tying caused Epoch 1 `train_loss` to spike to **51.7966**. Implementing custom `_init_weights()` (Xavier uniform for weight matrices and *N*(0, *d*<sub>*model*</sub><sup>&minus;0.5</sup>) for embeddings with zeroed PAD) immediately stabilized Epoch 1 to **6.3404** and drove final validation loss down to **4.2847**.
> - **mT5 FP16 Instability & Language Balancing:** Because `mT5` activations overflow under FP16 on T4 GPUs, Model 3 was fine-tuned in FP32 on a strictly balanced 50/50 subset (15k `ar-EG` + 15k `en`) to prevent English dominance while fitting within Colab compute budgets.
> - **Dependency & VRAM Management:** A Protobuf gencode/runtime mismatch (`6.33.6` vs. `7.36.1`) blocked loading `mt5-small`'s SentencePiece model and was resolved by upgrading to `protobuf 7.37.1`. During unified evaluation, offloading inactive models to CPU and evaluating mT5 at `batch_size=8` eliminated CUDA out-of-memory errors.

## 06 Model Evaluation: Quantitative & Qualitative Results

**Evaluation Protocol & Metrics:** All three checkpoints were evaluated on the held-out `test.jsonl` split. Standard token-level **Cross-Entropy Loss** and **Perplexity (PPL)** were computed over all **9,167 test samples** (2,469 `ar-EG`, 6,698 `en`). Generation quality was measured on a fixed stratified subset of **600 test pairs** (300 `ar-EG` + 300 `en`) using `no_repeat_ngram_size=3` and `repetition_penalty=1.2` (with `num_beams=4` for mT5) across four complementary metrics: **SacreBLEU** (`tokenize="intl"` for multilingual n-gram overlap), **Multilingual ROUGE-L F1** (longest common subsequence), and **Distinct-1 / Distinct-2** (unique unigram/bigram ratios measuring lexical diversity).

**Table 5: Unified Held-Out Test Evaluation Results Across All Models and Languages**

| Model | Split | Test Loss | Test PPL | BLEU | ROUGE-L | Dist-1 | Dist-2 | 600-Reply Time |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Model 1**<br>Bi-GRU + Attn (28.1M) | **All** | 4.1203 | 61.58 | 1.78 | 8.43 | **0.2979** | **0.6371** | **9.5 s** |
| | `ar-EG` | 5.0916 | 162.65 | 1.59 | 7.96 | 0.3350 | 0.6621 | |
| | `en` | 3.8097 | 45.14 | 1.73 | 8.90 | 0.2522 | 0.6043 | |
| **Model 2**<br>Scratch Transf. (11.5M) | **All** | 3.7609 | 42.99 | **1.84** | **8.60** | 0.1488 | 0.3386 | 49.9 s |
| | `ar-EG` | 4.5638 | 95.94 | **2.00** | **9.70** | 0.1389 | 0.3095 | |
| | `en` | 3.5042 | 33.25 | 1.65 | 7.50 | 0.1617 | 0.3780 | |
| **Model 3**<br>Fine-Tuned mT5 (300.2M) | **All** | **3.0447** | **21.00** | 1.37 | 5.22 | 0.1888 | 0.3949 | 35.2 s |
| | `ar-EG` | **3.1804** | **24.06** | 0.71 | 4.70 | 0.1926 | 0.4272 | |
| | `en` | **2.9895** | **19.88** | 1.66 | 5.75 | 0.1843 | 0.3555 | |

### 6.1 Qualitative Side-by-Side Output Analysis

Table 6 presents representative outputs from both held-out test dialogues and diagnostic prompts, illustrating the progression in fluency, contextual grounding, and error patterns across all three models.

**Table 6: Qualitative Side-by-Side Comparison of Generated Responses**

| Lang & Input Context | Model 1 (Bi-GRU) | Model 2 (Scratch Transf.) | Model 3 (mT5-small) |
| :--- | :--- | :--- | :--- |
| **[ar-EG]** تعرف إن هوندا سيفيك دي كانت صغيرة خالص في الأول؟<br>*Ref: آه، وسمعت إنها تطورت وبقت فخمة أوي بعدين.* | بجد؟ أول مرة أسمع عنها. إيه اللي حصل بالظبط؟ | بجد؟ أنا كنت فاكرها بس. كانت فين بالظبط؟ | بالظبط، وبعدين كانت صغيرة أوي. |
| **[ar-EG]** سمعت عن مدينة اسمها أبردين في إسكتلندا؟ *(Diagnostic)* | آه، دي عاصمة مدينة في؟ *(broken syntax)* | آه، دي عاصمة ولاية في أمريكا. *(fluent, wrong fact)* | آه طبعًا، دي عاصمة أبردين في إسكتلندا. *(entities preserved)* |
| **[en]** Economy or Business Class? \|\| Economy, please. How much is it?<br>*Ref: It will be $ 850.* | Econom dollars. *(subword fragment)* | It's $ 80. *(contextually accurate)* | I'm looking for a few dollars. |
| **[en]** Well, you can have fries... \|\| I'll have the potatoes. What are you having? | I'm a pair of orange juice. | I'll have a glass of wine. *(matches dining context)* | I'm having fries and fries. |

## 07 Model Comparison & Analysis

- **Which Model Achieved the Best Results?** Each architecture excelled along a distinct dimension. **Model 2 (Scratch Transformer)** achieved the highest n-gram overlap (BLEU **1.84**, ROUGE-L **8.60**) and decisively outperformed Model 1 on the identical 16k tokenizer (Test PPL **42.99** vs. **61.58**; Egyptian Arabic PPL dropped from 162.65 to 95.94). **Model 3 (`mt5-small`)** achieved the lowest Test Loss/PPL (**3.0447 / 21.00**) and the most natural Arabic morphology and entity preservation.
- **Traditional RNN vs. Scratch Transformer:** Despite using **59% fewer parameters** (11.47M vs. 28.08M), the Scratch Transformer trained **2.06&times; faster per epoch** (127s vs. 262s) due to parallel self-attention across sequence positions, avoided the post-Epoch-6 overfitting of the Bi-GRU, and eliminated broken subword fragments (e.g., `"Econom dollars."`).
- **Pretrained mT5 vs. From-Scratch Models:** Multilingual pretraining gave `mt5-small` superior fluency in Egyptian Arabic and entity copying (preserving *Aberdeen* and *Scotland*), even with only 3 epochs on 30k balanced samples. Its lower BLEU/ROUGE-L (1.37 / 5.22) reflects both the smaller fine-tuning budget and the well-known *one-to-many* limitation of open-domain dialogue metrics, where beam search favors safe generic replies (e.g., `"I'm sorry."`) that diverge lexically from the single reference.
- **Diversity vs. Fluency Trade-off:** Model 1 recorded the highest Distinct-1/2 (0.2979 / 0.6371), but qualitative inspection revealed that part of this lexical variety stemmed from noisy, ungrammatical token combinations rather than genuinely richer semantics.
- **Computational & Latency Trade-offs:** At inference time, Model 1 was fastest (9.5s for 600 replies; **31.1 ms** single-turn latency in the live app) because recurrent decoding caches a compact hidden state, whereas Model 2 without KV-caching took 49.9s (**67.5 ms**/turn), and Model 3 with 300M parameters and 4-beam search took **506.5 ms**/turn (35.2s batched).

## 08 Optional Extensions (Bonus 5.1 & Bonus 5.2)

To deliver a complete, user-facing NLP system, we built a unified two-tab **Gradio Web Application** hosted live from Colab and connected directly to all three trained checkpoints stored on Google Drive.

### 8.1 Interactive Dialogue Studio (Bonus 5.1)

Tab 1 enables users to select the conversation language (`ar-EG` or `en`), optionally supply a previous dialogue turn, choose either a single model or **Compare All 3 Models** side by side, toggle between Deterministic decoding (with 3-gram blocking and repetition penalty 1.2) and Top-p Nucleus Sampling with configurable temperature, inspect real-time per-model latency in milliseconds, and log qualitative ratings to `user_feedback.jsonl` on Google Drive. Figures 3 and 4 capture the live application comparing all three models on an Egyptian Arabic prompt.

<figure class="report-figure">
  <img src="figures/fig1.png" alt="Figure 1: Interactive Dialogue Studio controls and prompt" />
  <figcaption><strong>Figure 3:</strong> Interactive Dialogue Studio (Bonus 5.1) — Language selector, model comparison mode, decoding strategy controls, optional context turn, and user input prompt.</figcaption>
</figure>

<figure class="report-figure">
  <img src="figures/fig2.png" alt="Figure 2: Side-by-side outputs and latencies across all 3 models" />
  <figcaption><strong>Figure 4:</strong> Live side-by-side outputs and measured latencies from all three trained models: Model 1 (31.1 ms), Model 2 (67.5 ms), and Model 3 (506.5 ms), alongside built-in bilingual test examples and user feedback logging.</figcaption>
</figure>

### 8.2 Documentation-Based RAG Chatbot (Bonus 5.2)

Tab 2 implements a Retrieval-Augmented Generation (RAG) assistant grounded strictly in our system documentation (`app_documentation.md`, stored on Google Drive). The pipeline segments the documentation by section, embeds both chunks and user queries using the multilingual dense encoder `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (mean pooling + L2 normalization), retrieves the Top-3 chunks via Cosine Similarity (refusing to guess if the top score falls below 0.25), and generates grounded answers using `google/flan-t5-base`. Both the retrieved passages and their exact similarity scores are displayed for full transparency (Figures 5 and 6). Table 7 summarizes four verified RAG queries.

**Table 7: Verified Documentation RAG Queries, Top Cosine Similarity Scores, and Grounded Answers**

| User Question | Top Cosine Sim. | Grounded RAG Answer |
| :--- | ---: | :--- |
| Which three models are supported in the application and which one got the lowest test perplexity? | **0.6051** | Model 1 (Bi-GRU + Bahdanau Attention), Model 2 (From-Scratch Transformer), Model 3 (Fine-Tuned google/mt5-small). |
| How do I compare all three models side by side in the interactive application? | 0.4455 | Select "Compare All 3 Models" to see side-by-side responses and latencies from all models simultaneously. |
| What dataset and tokenizers were used to train the models? | 0.5618 | ShawarmaChats (Egyptian Arabic) and DailyDialog (English). |
| Why do the models sometimes give encyclopedic answers to casual Egyptian greetings? | **0.6341** | Because ShawarmaChats consists largely of encyclopedic Wikipedia-style conversations. |

<figure class="report-figure">
  <img src="figures/fig3.png" alt="Figure 3: Documentation RAG Chatbot query and grounded answer" />
  <figcaption><strong>Figure 5:</strong> Documentation RAG Chatbot (Bonus 5.2) — User query interface and grounded response generated strictly from <code>app_documentation.md</code>.</figcaption>
</figure>

<figure class="report-figure">
  <img src="figures/fig4.png" alt="Figure 4: Retrieved documentation chunks and Cosine Similarity scores" />
  <figcaption><strong>Figure 6:</strong> Transparent retrieval display showing the top-ranked documentation chunks with exact Cosine Similarity scores (Chunk #1: 0.5618; Chunk #2: 0.4831).</figcaption>
</figure>

## 09 Conclusion, Future Work & Academic Integrity

This project demonstrated the complete lifecycle of a bilingual Egyptian Arabic and English neural dialogue system. By implementing a Bi-GRU baseline, a 100% from-scratch Transformer, and a fine-tuned `google/mt5-small` model under controlled experimental splits, we quantified the architectural trade-offs between parameter efficiency, training speed, inference latency, perplexity, n-gram overlap, and lexical diversity. Extending the system with a live Gradio comparison studio and a transparent documentation RAG chatbot validated practical deployment and grounded retrieval.

**Future Work:** Key next steps include (1) augmenting `ar-EG` training data with casual everyday Egyptian dialogues to mitigate the encyclopedic bias of ShawarmaChats, (2) implementing KV-caching in our from-scratch Transformer decoder to reduce inference latency, and (3) fine-tuning `mt5-small` on the full 112k training set with LoRA or expanded compute budgets.

**Academic Integrity & AI-Tool Disclosure:** In accordance with Alexandria National University's Academic Integrity policy, we explicitly disclose that generative AI assistance was used during development: Google Gemini was used for debugging dependency conflicts (Protobuf/SentencePiece), structuring training and evaluation pipelines, and refining report organization; Claude (Anthropic) was used for code review, critical feedback, and cross-checking experimental results. All datasets, model architectures, experiments, checkpoints, metrics, and live application outputs were executed, verified, and understood firsthand by all five members of team **Lan a3esh fe tokens aby**.

## 10 References

1. Vaswani, A., et al. (2017). *Attention Is All You Need*. NeurIPS.
2. Bahdanau, D., Cho, K., & Bengio, Y. (2015). *Neural Machine Translation by Jointly Learning to Align and Translate*. ICLR.
3. Xue, L., et al. (2021). *mT5: A Massively Multilingual Pre-trained Text-to-Text Transformer*. NAACL.
4. Li, Y., et al. (2017). *DailyDialog: A Manually Labelled Multi-turn Dialogue Dataset*. IJCNLP.
5. Kamyar-zeinalipour. *arabic_multi_dialect_dialogue (ShawarmaChats)*. Hugging Face Datasets. https://huggingface.co/datasets/Kamyar-zeinalipour/arabic_multi_dialect_dialogue
6. Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP.
7. Sanh, V., et al. (2022). *Multitask Prompted Training Enables Zero-Shot Task Generalization*. ICLR.
8. Papineni, K., et al. (2002). *BLEU: a Method for Automatic Evaluation of Machine Translation*. ACL.
9. Lin, C.-Y. (2004). *ROUGE: A Package for Automatic Evaluation of Summaries*. Text Summarization Branches Out Workshop.
10. Li, J., et al. (2016). *A Diversity-Promoting Objective Function for Neural Conversation Models*. NAACL.
