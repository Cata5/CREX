# AgentPass — Technical Recommendation: A Mixture of Small Vision Experts with a Deterministic Orchestrator

**Status:** research report, grounded in a direct audit of `D:\proiecte\AgentPass\dataset` (≈198.6k images, 20 folders) plus primary-source literature.
**Deliverable location:** `docs/technical-recommendation.md` (no pre-existing docs convention in the repo, so this path is new).
**Audit date:** current session. All dataset numbers below were measured, not assumed.

---

## 0. TL;DR

1. **Do not build one model for all 19 task types, and do not start from YOLO11 + Qwen3-VL.** YOLO is a closed-set box regressor with no output vocabulary for cell sets, permutations, strings, angles, or drag vectors; a single VLM is the wrong *primary* model for ~200k templated samples on a hackathon GPU.
2. **The dataset is not one task.** It is 19 task types that collapse into **six output algebras**: (a) cell-set selection, (b) ordered/unordered box sets, (c) OCR string, (d) numeric/free-text answer, (e) continuous angle, (f) drag vector.
3. **Recommended system: a mixture of small experts + a deterministic orchestrator.** E1 CellNet (grid cell sets), E2 YOLO11n (all box families), E3 CRNN/CTC (OCR strings), E4 GlyphNet (crop letter/orientation classifier), E5 solver/QA (deterministic arithmetic, subset-sum, commonsense), E6 AlignNet (angle/drag). The orchestrator routes from metadata + instruction regex, composes experts (detector → glyph → solver), validates, calibrates, and escalates only when unsure.
4. **Size:** ~25–30M parameters total, ~60–80 MB fp16, each expert trains on **2–6 GB VRAM**, inference ≤ 12 ms per request. Six experts, not nineteen: split where the output algebra differs, share where it does not.
5. **Fastest credible baseline (day 1):** zero-shot CLIP/SigLIP cell tagging for the grid categories + CRNN/CTC on `classic` + a template arithmetic parser + a YOLO11n box expert. That already covers most of the 8 families in your brief, without a shared trunk.
6. **The single highest-value engineering decision is label normalization**, not model choice. The labels ship in six different serializations (cell indices, `(x1,y1,x2,y2)`, `(x1,y1) to (x2,y2)`, whitespace-separated indices, free text, CSV), some with leading OCR artifacts, and a small number of ambiguous multi-digit cell lists. Convert everything to one canonical schema before touching a model.
7. **Verified conventions** (do not re-assume): grid categories are **3×3, row-major, 0-indexed**; boxes are **absolute pixel `xyxy` in the original image resolution**; `classic character CAPTCHA` has **no label files — the filename is the label** (6-char alphanumeric).
6. **Verified conventions** (do not re-assume): grid categories are **3×3, row-major, 0-indexed**; boxes are **absolute pixel `xyxy` in the original image resolution**; `classic character CAPTCHA` has **no label files — the filename is the label** (6-char alphanumeric).

---

## 1. Scope and ethics

Everything below is for **authorized evaluation**: the provided offline dataset, synthetic CAPTCHA generators, and local controlled test pages. The agent must not be pointed at live anti-bot endpoints; the same models are useful for accessibility research, robustness evaluation, and human-in-the-loop automation, and that is the framing to use in the hackathon writeup.

---

## 2. What the dataset actually contains (verified)

### 2.1 Inventory

The dataset is a **per-sample directory tree**, not a flat image folder with a CSV. Layout is inconsistent across categories:

- `instruction.txt` / `<name>.txt` inside a per-sample folder (most categories),
- `generated_text.txt` (distorted word), `output.txt` (hollow pattern),
- **flat image folders with no label file at all** (`classic character CAPTCHA`: 99,997 files; `alignment sliders`, `rotation-block`, `sliding-block`: `*_bg.png` / `*_tg.png` pairs),
- **two CSV-only categories** with no images (`commonsense reasoning`, `text-based arithmetic`; 1,000 rows each, columns `question,answer`).

| Folder (exact name) | Images | Label source | Output per sample | k |
|---|---:|---|---|---|
| `3×3 grid selection` | 5,500 | `instruction.txt` | cell indices, bracketed list | 3 |
| `3×3 jigsaw-swap selection` | 6,505 | `<id>.txt` | ordered pair of cell indices (`1   0`) | 2 |
| `alignment sliders` | 5,006 | none (bg/tg pair) | horizontal/vertical drag offset | 1 |
| `arithmetic‐character CAPTCHA` | 5,000 | `<expr>.txt` | numeric result + English number words | 1 |
| `arithmetic‐selection` | 5,064 | `<sum>.txt` | 3 × `(value, box)` | 3 |
| `brightness discrimination` | 5,377 | `<id>.txt` | 2 boxes (darkest / brightest) | 2 |
| `classic character CAPTCHA` | 99,997 | **filename** | 6-char `[0-9A-Za-z]` string | 1 |
| `color discrimination` | 5,000 | `<id>_1.txt` | 1 box | 1 |
| `commonsense reasoning` | 0 | `logical_qa_pairs.csv` | free-text answer | 1 |
| `distorted‐word CAPTCHA` | 5,000 | `generated_text.txt` | 2 English words | 2 |
| `full-image grid selection` | 5,015 | `<cells>.txt` | cell indices, plain CSV | 5–10 |
| `geometric‐shape recognition` | 5,900 | `<shape>_<id>.txt` | boxes | 2–3 |
| `hollow‐pattern recognition` | 5,000 | `output.txt` | boxes | 2 |
| `inverted‐letter selection` | 5,000 | `<id>.txt` | boxes | 1–6 |
| `rotated‐letter selection` | 5,015 | `A.txt` | 1 box (angle named in the instruction) | 1 |
| `rotation‐block` | 10,082 | none (bg/tg pair) | rotation angle | 1 |
| `sequential‐letter ordering` | 4,816 | `<letters>.txt` | ordered `(letter, box)` | 2–3 |
| `sliding‐block` | 10,024 | none (bg/tg pair) | slide vector | 1 |
| `text‐based arithmetic` | 0 | `math_captcha_data.csv` | integer | 1 |
| `vowel selection` | 5,322 | `vowel_1.txt` | 2 × `(letter, box)` | 2 |

**Total: ≈198.6k images, 19 labelled task types, 18 image-bearing folders + 2 CSV-only.** `classic character CAPTCHA` alone is 50% of all pixels, which has consequences for balanced sampling (§11).

### 2.2 Label serializations (six of them)

```text
S1  cells, bracketed      Position coordinates: [4, 6, 8]
S2  cells, plain CSV       0,1,2,3,4,5
S3  cells, whitespace      1   0
S4  boxes, xyxy            (141, 58, 175, 92)
S5  boxes, corner pair     (144, 82) to (176, 114)
S6  free text              result: minus Seven   /   : -7
    plus CSV rows           "2 × 17 = ?,34"
```

Some S4/S5 files prefix each box with an instance identity: `349: (16, 19, 80, 48)`, `A (159, 92, 191, 138)`, `E: (157, 84, 186, 119)`. That prefix is the **value/label of the region** (the number to add, the letter to click), not decoration — it must be parsed as a per-box class, not stripped.

### 2.3 Geometry and indexing (verified by measurement)

- **Boxes:** absolute pixel coordinates, `x1,y1,x2,y2` (top-left, bottom-right). Max observed coordinate 219 on 224×224 images → in-bounds, no normalization.
- **Grids:** `full-image grid selection` images are 512×512 with white separator lines at **x = y = 170 and 340**, i.e. a 3×3 grid. `3×3 grid selection` is a 672×672 collage of nine 224×224 cells.
- **Indexing:** 0-indexed, row-major. Cell-value histogram over `3×3 grid selection` is nearly uniform over `{0..8}`; `3×3 jigsaw-swap` uses all 72 ordered pairs from `{0..8}²`. A rendered index overlay confirmed the convention on sample images.
- **Image sizes vary by family**, not within a family (except jigsaw): 130×48 (arithmetic-character), 160×60 (classic), 224×224 (six categories), 300×150 (sequential), 672×672 (3×3 collage), 512×512 (full-image grid), 600×360 (slider/block), 800×200 (distorted word), up to 1600×1067 (jigsaw).

### 2.4 Data hygiene findings

- **Leading artifact lines:** ~69% of sampled label files (360/520) begin with a stray preamble (`。`, `，1000。`) produced by the generator. Any parser that assumes line 1 is the instruction silently corrupts the instruction. Strip lines that do not start with `Please` / `Click` / `Pick`, but preserve a numeric first line when it belongs to the answer.
- **Ambiguous multi-digit cells:** 25 files in `full-image grid selection` contain a token `10` inside a 9-cell grid (e.g. `0,1,2,3,4,5,6,7,10`; folder `0123456710`). This is a separator-loss bug (labels `1,0` concatenated), not a 10th cell. Treat as a 0.5% label-noise slice; either drop or re-derive from geometry.
- **Instruction redundancy:** `arithmetic‐character` stores both a numeric result and its English spelling (`: -7` / `result: minus Seven`). Pick one canonical target; the other is free data for a normalization/verbalization head.
- **No split is provided.** You must create one, grouped by sample folder and checked for near-duplicates (the same collage may appear with different instructions).

### 2.5 Confirmed vs. still unverified

| Property | Status | How to settle it |
|---|---|---|
| 19 task types, 6 serializations, per-sample folders | **Confirmed** (measured) | done |
| Grid = 3×3, row-major, 0-indexed | **Confirmed** on 2 grid families | extend check to jigsaw + all grid categories |
| Boxes = pixel `xyxy`, original resolution | **Confirmed** (bounds + visual overlay) | spot-check 50 random overlays |
| `classic` filename = label, 6-char alnum | **Confirmed** (visual match) | check full charset/length distribution |
| Background/target pairs for 3 interaction families | **Confirmed** (file naming) | define the action/answer format yourself |
| Vendor ↔ folder mapping (Normal / Click / Rotate / Text / Turnstile / KeyCAPTCHA / Lemin / MTCaptcha) | **Unverified — no mapping file exists** | ask organizers whether scoring is per vendor or per task family |
| Ordering semantics of multi-box answers (e.g. first box = darkest?) | **Unverified** | compare predicted vs. label order on 100 brightness samples |
| Whether every visible target is labelled (exhaustiveness) | **Unverified** | recall audit on 200 samples per category |
| Duplicate images across categories/splits | **Unverified** | perceptual-hash index over the full corpus |
| Hidden test distribution (resize? new templates? new entities?) | **Unverified** | design for shift; see §14 stress tests |

---

## 3. The 8 vendor categories in your brief do not match the dataset

Your brief lists **Normal Captcha, Click Captcha, Rotate Captcha, Text Captcha, Cloudflare Turnstile, KeyCAPTCHA, Lemin CAPTCHA, MTCaptcha** — that is a *vendor* taxonomy. The disk has a *task* taxonomy (19 folders above), and **there is no vendor column anywhere in the dataset**. Two consequences:

1. If the leaderboard is per vendor, you need a mapping table. Do not invent one; the same task family (e.g. 3×3 grid selection) plausibly appears under several vendors.
2. If the leaderboard is per task folder, your router should key on the **folder/instruction**, not on a vendor name.

This mismatch is the first thing to clarify with the organizers — it changes whether the orchestrator is a 19-way router or an 8-way one.

---

## 4. The right abstraction: six output algebras, not eight vendors

Every sample reduces to `(image, instruction) → structured answer`, and the answer space is one of six shapes:

| Family | Tasks | Answer space | Head |
|---|---|---|---|
| **F1 Cell-set** | 3×3 grid, full-image grid, jigsaw-swap | subset of `{0..8}` (jigsaw: ordered pair) | 9-dim sigmoid (multi-label) |
| **F2 Box-set** | brightness, color, geometric, hollow, inverted, rotated, vowel, arithmetic-selection | set of `(box[, class])`, variable k | DETR-style queries + Hungarian |
| **F3 Ordered boxes** | sequential-letter ordering | permutation of boxes with letter classes | F2 + order token |
| **F4 String** | classic, distorted-word, arithmetic-character | character sequence | CTC / small decoder |
| **F5 Scalar/text** | text arithmetic, commonsense | integer or short phrase | classifier over small vocab |
| **F6 Continuous** | alignment sliders, sliding-block, rotation-block | Δx/Δy or angle | regression head |

F1 is *not* a detection problem; F4 is not a detection problem; F6 is not a detection problem. A single detector cannot express any of them, which is the core reason not to make YOLO the backbone of the whole system.

---

## 5. Direct answers to your architecture options

### Q1. Is YOLO suitable?

**Partially, and not as the unified architecture.** YOLO11n is an excellent real-time *closed-set box regressor*: 2.6M parameters, 6.5 GFLOPs at 640px, 39.5 COCO mAP at 1.5 ms on a T4 with TensorRT ([Ultralytics YOLO11 docs](https://docs.ultralytics.com/models/yolo11/)). It is the right tool for exactly one family: **F2 box-set detection with a fixed class vocabulary**. For the other five families it cannot express the output at all: a 9-cell multi-label needs 9 logits, a permutation needs order, OCR needs a character sequence, a slider needs a scalar, and an angle needs a periodic target.

Where YOLO genuinely helps here:
- as a **fast localizer** for F2/F3 (convert labelled boxes to YOLO format, train at 320–640), where it will beat a DETR at low data and low latency;
- as a **negative/positive region proposer** for arithmetic-selection and sequential ordering, with the text/letter class assigned by a second head;
- as a **feature backbone** (CSP blocks) if you want speed on CPU.

It cannot be the whole model because the label space is heterogeneous. Claims that YOLO is 'multimodal' are wrong: it is class-index conditioned at best.

### Q2. Should YOLO be combined with a text encoder?

**Not by bolting a frozen text encoder onto a trained YOLO.** Late concatenation gives the text no spatial influence and collapses to a re-ranker. If you want text-conditioned detection, use the architectures that actually fuse: GLIP (language-image pre-training for detection), YOLO-World (re-parameterizable vision-language PAN, 35.4 AP at 52 FPS on V100 for open-vocabulary LVIS, [arXiv:2401.17270](https://arxiv.org/abs/2401.17270)), or Grounding DINO.

For this dataset, the instruction vocabulary is tiny and templated: one phrase per category plus an entity (**car, bridge, zebra crossing, fire hydrant, sheep, whale, wolf, goose, buffalo, star, circle…**) and a handful of letters/digits. You do **not** need open-vocabulary text-image pre-training at 52 FPS. You need **entity classification** over ~30–100 nouns plus **intent classification** over ~19 templates. A 2-layer text transformer on word embeddings is sufficient and trains in minutes.

### Q3. Would a custom ViT + text transformer be appropriate?

**Yes, but only with pretrained initialization.** A from-scratch ViT+text transformer at 5k samples/task will underperform a frozen CLIP/SigLIP linear probe. The right form is: frozen or partially unfrozen **pretrained** vision tower + small **pretrained** text tower + a learned cross-attention adapter, trained on your labels. That is still 'custom architecture' (your fusion and heads), but not 'train from scratch'.

Architecturally, the literature is clear that **early/mid fusion beats late fusion** when the text selects *where* to look: MDETR fuses text and image at an early stage and detects objects conditioned on a raw text query ([arXiv:2104.12763](https://arxiv.org/abs/2104.12763)); Grounding DINO adds a feature enhancer, language-guided query selection and a cross-modality decoder ([arXiv:2303.05499](https://arxiv.org/abs/2303.05499)). Your dataset needs exactly that behaviour for F2/F3 and almost none of it for F1/F4. So build the fusion module once, and let heads opt into it.

### Q4. Grounding DINO, MDETR, or another visual-grounding architecture?

- **Grounding DINO** is the strongest off-the-shelf open-set grounding baseline and a good **teacher for pseudo-labels**, but it is heavyweight (Swin-T variant ≈172M parameters), box-only, and has no notion of sets/order/strings. Use it to bootstrap labels on the interaction families where supervision is missing, not as the deployed model.
- **MDETR** is conceptually the closest match (text-conditioned set prediction with Hungarian matching on boxes), and its design is the template for the recommended fusion. Do not train MDETR itself: ResNet-101 + text encoder is far heavier than needed for 224px synthetic images and its pretraining is on general web images.
- **OWLv2 / OWL-ViT** is a clean zero-shot open-vocabulary detector ([arXiv:2205.06230](https://arxiv.org/abs/2205.06230)) and a useful second opinion, but its box quality on synthetic shapes (hollow rings, inverted letters, rotated glyphs) is poor, and it is again box-only.
- **DETR / Deformable DETR** is the right *head* design (set prediction with bipartite matching, no NMS — [arXiv:2005.12872](https://arxiv.org/abs/2005.12872)), and Deformable DETR's sparse attention gives ~10× fewer epochs to converge, which matters in a 48-hour build ([arXiv:2010.04159](https://arxiv.org/abs/2010.04159)).

**Verdict:** steal DETR's set-prediction head and Hungarian loss; steal MDETR/Grounding DINO's text-guided query selection; do not deploy any of them wholesale.

### Q4b. Should I use a pretrained multimodal model or train small from scratch?

**Pretrained encoders + custom heads per expert, with a small VLM as a fallback.** See §10.2 for the cost comparison. From-scratch is not viable at 5k samples/task, and even 100k classic-CAPTCHA samples buy you a narrow OCR model, not transferable representations.

---

## 6. Candidate A: single shared two-tower trunk — **TAP-Net** (evaluated, then superseded)

> Kept for the comparison in §7 and because its fusion block is reused by E1. **The recommended design is in §12: a mixture of small experts + orchestrator.** Read this section as the baseline it is being compared against.

```text
                        ┌──────────────────────────────┐
  instruction ─────────►│ Parser → intent + entities   │──► router key
                        └──────────────────────────────┘        │
                                                                ▼
  image ──► Vision tower (frozen SigLIP-B/16) ──► patch tokens ──┤
                     │                                          │
                     └──► pooled embedding ──► Family heads ◄────┘
                                              ├ F1 cell multi-label
                                              ├ F2/F3 box-set (queries + Hungarian)
                                              ├ F4 CTC sequence
                                              ├ F5 text/number classifier
                                              └ F6 angle/drag regression
```

### 6.1 Components

| Block | Choice | Params | Why |
|---|---|---:|---|
| Vision tower | SigLIP-B/16 or CLIP ViT-B/16, 224–384px, **frozen** first | 86–93M (frozen) | strong zero-shot semantics; SigLIP's sigmoid loss is batch-size friendly ([arXiv:2303.15343](https://arxiv.org/abs/2303.15343)), CLIP is the canonical image-text baseline ([arXiv:2103.00020](https://arxiv.org/abs/2103.00020)) |
| Text tower | word embedding (vocab ≈ 8k) + 2-layer Transformer, d=256, L≤32 | ≈6M | instructions are templated; a BERT-base is 110M of overkill |
| Fusion | 2 cross-attention blocks: text→patches (language-guided query selection) + FiLM on pooled vector | ≈12M | matches MDETR/Grounding DINO behaviour at 1/10 the size |
| F1 head | LayerNorm + linear → 9 logits (sigmoid) | <0.1M | cells are a fixed, tiny space |
| F2/F3 head | 2-layer decoder, 16 learned queries, per-query `(obj, cx, cy, w, h, class)`; order embedding added for F3 | ≈8M | variable k, no NMS, handles multiple objects |
| F4 head | 2-layer BiGRU (256) or 2-layer Transformer + CTC over 64 symbols | ≈3M | CRNN-style sequence recognition ([arXiv:1507.05717](https://arxiv.org/abs/1507.05717)) |
| F5 head | linear over pooled fused vector → 4k answer vocabulary | <1M | answers are a closed set in this dataset |
| F6 head | `(cos θ, sin θ)` for rotation; `(dx, dy)` normalized by image size | <0.1M | avoids the ±180° discontinuity |

**Trainable:** ~20–25M. **Frozen:** ~90M. **Disk:** ~200 MB fp16. **Inference:** ~10–20 ms/image at 224 on a T4, ~4–8 ms at 224 on an RTX 3060 with AMP.

### 6.2 Why a shared trunk and not 19 models

- The low-level features (text on noisy backgrounds, small colored glyphs, thin shapes on 224px) are shared; 19 separate CNNs would each see ≤6.5k samples.
- Sharing also makes the **orchestrator** cheap: routing chooses a head, not a model reload. You can keep all heads resident in one process (~0.5 GB fp16) and batch across families.
- Keep **one attached head per request** (masked loss), so a batch can mix families without interference in the heads. This is standard multi-task practice and is what lets you use a single dataloader.

### 6.3 The two exceptions worth splitting out

1. **classic character CAPTCHA (100k samples).** A dedicated 6-char CTC model at 160×60 will reach very high accuracy within an hour on one GPU, and mixing it into the shared trunk's batches would dominate the gradient. Train it separately as the F4 specialist; share only the preprocessing code.
2. **The three interaction families** (bg/tg pairs). These are fundamentally different: the answer is a *relative transform between two images*. Use a Siamese encoder on `(bg, tg)` + a regression head, trained on synthetically generated pairs (you can generate thousands by applying known rotations/translations to any image). Do not force them through the single-image trunk.

---

## 7. Alternatives compared

| Opt | Architecture | What it is | Strengths | Weaknesses on this data | Verdict |
|---|---|---|---|---|---|
| **1** | YOLO11n detector only | closed-set box regressor | 1.5 ms, 2.6M params, trivial to train | no cells/strings/order/angles; 6 output algebras impossible | use as the E2 expert, not the system |
| **2** | Grounding DINO / OWLv2 zero-shot + OCR + rules | open-vocab boxes | no training; decent open-set recall | ~172M params, slow on CPU/edge; poor on synthetic shapes and glyphs; box-only | pseudo-label teacher / last-resort fallback |
| **3** | Qwen3-VL-2B + LoRA, JSON answers | one generative VLM | all families; strong OCR and instruction following; 2B/4B/8B/32B sizes ([Qwen3-VL report](https://arxiv.org/abs/2511.21631)) | 5–10× latency; precise pixel boxes are weak unless tuned on grounding data (GUI-grounding work shows coordinate prediction needs dedicated tuning — [SeeClick](https://arxiv.org/abs/2401.10935)); 14–18 GB to LoRA-tune 2B | adjudicator on ≤10% of requests, not the workhorse |
| **4** | Single shared trunk + heads (TAP-Net, §6) | multi-task discriminator | one pass, ~20–25M trainable, coupled features | heads compete for capacity at 5k/task; one crash degrades all families; hard to parallelize | reasonable runner-up; superseded by **6** |
| **5** | 19 per-task specialists | one small model per folder | highest per-task accuracy; simplest debugging | 19× engineering; no cross-task transfer; brittle demo | over-split; collapse into **6**'s algebras |
| **6** | **Mixture of 6 small experts + deterministic orchestrator (§12)** | one specialist per output algebra, routed | 2–6 GB per expert; ~25–30M total; ≤ 12 ms; isolated debugging; team-parallel; exact solvers where possible | extra plumbing (registry, composition, calibration) — ~300 lines | **recommended** |

**Accuracy expectation (order of magnitude, to be measured):** option 6 should match option 5 within 1–2 points after label normalization, and beat option 4 on F2/F3/F4 because each expert sees its full family and does not compete for capacity. Option 3 wins on F5 (commonsense) and unusual wording — exactly why it belongs in the escalation path, not the routing path.

---

## 8. Proposed PyTorch structure

```python
# agentpass/model.py — minimal, framework-agnostic skeleton
from dataclasses import dataclass
from typing import Dict, List
import torch
import torch.nn as nn
import torch.nn.functional as F

FAMILIES = ['cell', 'box', 'seq', 'text', 'angle', 'drag', 'ocr']

@dataclass
class Batch:
    image: torch.Tensor          # B,3,H,W  (pixel / 255, normalized)
    token_ids: torch.Tensor      # B,L
    token_mask: torch.Tensor     # B,L bool
    family: torch.Tensor         # B  (index into FAMILIES)
    target: Dict[str, torch.Tensor]

class TextEncoder(nn.Module):
    def __init__(self, vocab=8192, d=256, layers=2, heads=4, max_len=32):
        super().__init__()
        self.emb = nn.Embedding(vocab, d, padding_idx=0)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)

    def forward(self, ids, mask):
        x = self.emb(ids) + self.pos[:, : ids.size(1)]
        return self.norm(self.enc(x, src_key_padding_mask=~mask))

class CrossFusion(nn.Module):
    """Text-guided query selection over patch tokens (MDETR/Grounding-DINO style)."""
    def __init__(self, d=256, heads=8, layers=2):
        super().__init__()
        self.t2p = nn.ModuleList([
            nn.MultiheadAttention(d, heads, batch_first=True) for _ in range(layers)
        ])
        self.ffn = nn.ModuleList([nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
                                  for _ in range(layers)])
        self.norm_t = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.norm_p = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])

    def forward(self, text, patch, patch_mask):
        for attn, ffn, nt, np_ in zip(self.t2p, self.ffn, self.norm_t, self.norm_p):
            q = nt(text)
            a, _ = attn(q, patch, patch, key_padding_mask=~patch_mask)
            text = text + a
            text = text + ffn(nt(text))
        return text

class CellHead(nn.Module):
    def __init__(self, d=256, n_cells=9):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, n_cells))

    def forward(self, pooled):
        return self.proj(pooled)                      # B,9 logits

class BoxHead(nn.Module):
    """DETR-style variable-k set prediction. Order head optional (F3)."""
    def __init__(self, d=256, n_queries=16, n_classes=64, n_orders=16):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, n_queries, d) * 0.02)
        layer = nn.TransformerDecoderLayer(d, 8, 4 * d, batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(layer, 2)
        self.cls = nn.Linear(d, n_classes + 1)        # +1 = no-object
        self.box = nn.Linear(d, 4)                    # cx,cy,w,h (normalized)
        self.order = nn.Linear(d, n_orders)           # F3 order/position token

    def forward(self, patch, patch_mask):
        q = self.q.expand(patch.size(0), -1, -1)
        h = self.dec(q, patch, memory_key_padding_mask=~patch_mask)
        return {'logits': self.cls(h), 'boxes': self.box(h).sigmoid(), 'order': self.order(h)}

class SeqHead(nn.Module):
    def __init__(self, d=256, n_symbols=64):
        super().__init__()
        self.rnn = nn.GRU(d, d // 2, num_layers=2, batch_first=True, bidirectional=True)
        self.out = nn.Linear(d, n_symbols)

    def forward(self, patch):                          # B,P,d  (row-major tokens)
        h, _ = self.rnn(patch)
        return self.out(h)                             # B,P,C  -> CTC

class TAPNet(nn.Module):
    def __init__(self, d=256, n_cells=9, n_classes=64, n_symbols=64, n_answers=4096):
        super().__init__()
        # Swap for SigLIP/CLIP: hidden 768 -> 1x1 conv projection to d.
        self.vision = nn.Identity()                    # returns (patch B,P,768, pooled B,768, mask B,P)
        self.vproj = nn.Linear(768, d)
        self.text = TextEncoder(d=d)
        self.fusion = CrossFusion(d=d)
        self.cell = CellHead(d, n_cells)
        self.box = BoxHead(d, n_classes=n_classes)
        self.seq = SeqHead(d, n_symbols)
        self.text_head = nn.Linear(d, n_answers)
        self.angle = nn.Linear(d, 2)                   # cos, sin
        self.drag = nn.Linear(d, 2)                    # dx, dy in [-1,1]

    def forward(self, image, token_ids, token_mask):
        patch, pooled, pmask = self.vision(image)
        patch, pooled = self.vproj(patch), self.vproj(pooled)
        text = self.text(token_ids, token_mask)
        fused = self.fusion(text, patch, pmask)
        g = fused.mean(1) + pooled                     # global fused vector
        return {
            'cell': self.cell(g),
            'box': self.box(patch, pmask),
            'seq': self.seq(patch),
            'text': self.text_head(g),
            'angle': F.normalize(self.angle(g), dim=-1),
            'drag': torch.tanh(self.drag(g)),
        }

def multi_task_loss(out, batch):
    """Only the routed head contributes; 1.0 weights, tune in §12."""
    f = batch.family
    losses = {}
    if (f == 0).any():
        losses['cell'] = F.binary_cross_entropy_with_logits(
            out['cell'][f == 0], batch.target['cell'][f == 0])
    if (f == 1).any():
        losses['box'] = box_set_loss(out['box'], batch.target, f == 1)
    if (f == 2).any():
        losses['ocr'] = F.ctc_loss(out['seq'][f == 2].log_softmax(-1),
                                   batch.target['seq'][f == 2],
                                   batch.target['seq_len'][f == 2],
                                   batch.target['tok_len'][f == 2],
                                   blank=0, zero_infinity=True)
    if (f == 3).any():
        losses['text'] = F.cross_entropy(out['text'][f == 3], batch.target['answer'][f == 3])
    if (f == 4).any():
        losses['angle'] = (1 - (out['angle'][f == 4] * batch.target['angle'][f == 4]).sum(-1)).mean()
    if (f == 5).any():
        losses['drag'] = F.smooth_l1_loss(out['drag'][f == 5], batch.target['drag'][f == 5])
    return losses
```

**Design notes that matter more than the layer counts:**

- `vision` returns **patch tokens, not a pooled vector only**. Every coordinate task needs the spatial grid.
- The box head predicts normalized `cx,cy,w,h` and **sigmoid** bounds; decode to pixels by the per-image scale recorded in the sample metadata.
- The angle head predicts `(cos, sin)`, not degrees. Degrees regress badly across ±180°.
- The cell head is a *multi-label* problem: `BCE`, not `softmax`. Jigsaw-swap is the only ordered cell task here (ordered pair), so handle it as a 72-way classification for simplicity; do not use a permutation loss for k=2.
- Do not add a task-classification head inside the model. The router is deterministic (§13) and the head is an input, not a prediction.

---

## 9. Dataset preprocessing pipeline

Build this before any model code. It is ~400 lines and determines your score ceiling.

### 9.1 Ingest and normalize

1. **Enumerate** every sample: pick the `.txt`/`.csv` next to the image; for flat folders, `label = filename stem`; for bg/tg folders, register a *pair*.
2. **Repair** the instruction: drop leading lines that are not `Please|Click|Pick|Solve|Select`; join continuation lines; strip full-width punctuation.
3. **Parse the answer** with a small grammar, not regex-only, because the same file may contain `label: (box)` lines:

```python
CELL_EQ = re.compile(r'\[\s*([0-9,\s]+)\]')
BOX4 = re.compile(r'\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)')
BOXPAIR = re.compile(r'\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*to\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)')
PREFIX = re.compile(r'^\s*([A-Za-z0-9]+)\s*[: ]\s*')

def parse_label(cat, text, w, h, grid=(3, 3)):
    # returns canonical dict, always normalized to the ORIGINAL image size
    ...
```

Canonical record (serialize once to JSONL with an image hash):

```json
{
  "id": "3x3 grid selection/jiusuoge_0001",
  "image": ".../collage.jpg",
  "width": 672, "height": 672,
  "instruction": "Please click the car in the 3x3 grid",
  "intent": "click",
  "entities": ["car"],
  "grid": {"rows": 3, "cols": 3, "index_base": 0, "layout": "row_major"},
  "family": "cell",
  "answer": {"cells": [4, 6, 8]}
}
```

and for boxes:

```json
"answer": {"boxes": [{"xyxy": [141, 58, 175, 92], "class": null},
                        {"xyxy": [146, 132, 206, 192], "class": null}],
            "ordered": false}
```

### 9.2 Images

- **Resize policy:** preserve aspect ratio, longer side to the target (224 or 384), pad to a square with the mean color or black, and keep the affine transform per sample. Do **not** stretch: the 160×60 and 800×200 images distort badly and box coordinates become non-linear.
- **Coordinates:** normalize boxes in the *original* frame, then apply the exact same affine transform at batch time. Never re-derive from the resized raster.
- **Augmentation:** random resized crop only for F2/F6 (keep boxes consistent); mild color jitter, JPEG quality 40–90, Gaussian noise, small rotation (±10°) for OCR; **no horizontal flip** for letters/digits, and no flips at all for `inverted/rotated` tasks unless you also transform the label.
- **Cache** decoded tensors for 224px categories (~198k × 224 × 224 × 3 bytes ≈ 30 GB, so cache as uint8 memmap or pre-resize to JPEG quality 92 at 256 and decode on the fly).

### 9.3 Instruction encoding

- Build a vocabulary from the parsed labels (entities, verbs, digits, letters); expect <2k tokens; keep a `[UNK]` bucket.
- Canonicalize **synonyms** in one table (`fire hydrant → hydrant`, `zebra crossing → crosswalk`, `upside down → inverted`). Do not let the text encoder learn synonymy from 5k samples.
- Grid configuration should be a *parsed field*, not learned from text: extract `(rows, cols)` from the instruction, default `3×3`. Verify the default on the jigsaw family (its instruction always says nine-square).

### 9.4 Class vocabulary

Entities observed so far: car, bridge, zebra crossing, fire hydrant, sheep, whale, wolf, goose, buffalo, star, circle, and letters/digits. Cap classes at ~64 for the box head. Keep `class = None` for F2 families where the label does not name the object; the class head still trains on the named subset (brightness/color/geometric/hollow are class-implicit — encode as `objectness` only, or as the entity from the instruction, which is free supervision).

---

## 10. Training strategy

### 10.1 Three-stage curriculum

| Stage | What is trained | Data | LR | Epochs | Gate |
|---|---|---|---|---|---|
| 0. Probe | heads only on frozen trunk | all, balanced sampling | 1e-3 | 3–5 | beats majority baseline on every family |
| 1. Adapters | fusion + heads; last 2 vision blocks unfrozen | all | 2e-4 | 10–15 | val macro-F1 improves; no family regresses >3 pts |
| 2. Polish | unfreeze top 6 blocks, low LR | all | 2e-5 | 5–10 | early stop on macro-F1 |

- **Optimizer:** AdamW, betas (0.9, 0.999), weight decay 0.05, cosine schedule with 5% warmup, gradient clip 1.0.
- **Batch:** 64–128 at 224, AMP fp16 or bf16; gradient accumulation to reach 128 if VRAM is tight.
- **Sampling:** inverse-frequency sampling over the 19 categories, but cap `classic` at ~10% of each batch, otherwise it dominates. Or hold `classic` out entirely and train the F4 specialist on it (§6.3).
- **EMA** of weights (decay 0.999) for evaluation; **early stop** on macro-F1 over families, not on loss.
- **Ordering:** never shuffle labels for F1; for F3 add the order embedding as an input to the decoder queries.
- **Reproducibility:** seed everything, log the config hash, version the label-normalizer (a parser bug changes the task).

### 10.2 Which approach for which data budget

**Applies per expert.** The three labels below are *training-data strategies*; the recommended ensemble uses strategy B for E1/E2 and strategy C for E3/E4/E6, i.e. pretrained init wherever a pretrained backbone exists for that output algebra, small from-scratch models where it does not.

| Approach | Data needed | VRAM (train) | Complexity | Generalization | When to use |
|---|---|---|---|---|---|
| **A. From scratch** | 50k–500k/task, pretraining corpus | 8+ GPUs, weeks | highest | poor at 5k/task | never, for this budget |
| **B. Pretrained encoders + heads** | 1k–5k/task | 8–16 GB (bs 32 @ 320) | low–medium | strong zero-shot from CLIP/SigLIP; good on new entities | **default** |
| **C. Small custom vision + pretrained LM** | 500–5k/task | 6–12 GB | medium | good on text/intent, weaker on rare glyphs | fallback on weak GPUs |

Concrete VRAM figures for B: SigLIP-B/16 frozen, 384px, batch 32, AMP ≈ **10–12 GB**; at 224px, batch 64 ≈ **8–10 GB**; heads-only probe ≈ **4–6 GB**. The F4 OCR specialist (CRNN, 32×128 input, batch 256) ≈ **4 GB**. LoRA on Qwen3-VL-2B, batch 1 with gradient checkpointing ≈ **14–18 GB** (estimate; the dense family ships 2B/4B/8B/32B variants per the [Qwen3-VL report](https://arxiv.org/abs/2511.21631)).

### 10.3 Data volume reality check

This dataset is *small per task* and *noisy*. A 25M-parameter model needs roughly 10–50k *effective* samples per family; you have 5k. Therefore: freeze most of the trunk, freeze the text tower, use strong augmentation, and accept that the F2 box head will be the bottleneck. The 100k OCR samples are the one place where a larger model pays off — the opposite of intuition.

---

## 11. Losses and metrics

### 11.1 Per-family losses

| Family | Loss | Notes |
|---|---|---|
| F1 cell-set | `BCEWithLogits` (or focal, γ=2) | multi-label; do **not** softmax 9 cells |
| F2/F3 box-set | Hungarian matching → `L1` + `GIoU` + `CE` (class) + `CE` (order) | set loss with `N_queries=16`, no NMS ([DETR](https://arxiv.org/abs/2005.12872)); GIoU via [arXiv:1902.09630](https://arxiv.org/abs/1902.09630) |
| F4 OCR | CTC (`zero_infinity=True`) | CRNN-style ([arXiv:1507.05717](https://arxiv.org/abs/1507.05717)); label smoothing 0.05 |
| F5 text | `CE` over answer vocabulary | exact-match metric; normalize case/whitespace |
| F6 angle | `1 - cos(θ_pred - θ_gt)` on `(cos,sin)` | periodic, no wraparound bug |
| F6 drag | `SmoothL1` on normalized `(dx,dy)` | report in pixels at native resolution |

**Multi-task weighting:** start with equal weights per *active* head, then use uncertainty weighting `Σ (1/2σ_t²)·L_t + log σ_t` ([Kendall et al., arXiv:1705.07115](https://arxiv.org/abs/1705.07115)) or a simple grid search per family on validation. Do not tune 19 weights manually.

### 11.2 Metrics (report per family, aggregate macro)

| Family | Primary | Secondary | Trap |
|---|---|---|---|
| F1 | exact-set accuracy (all cells correct) | per-cell F1 / mAP | exact-set is harsh at k=9; also report F1 |
| F2 | set F1 at IoU ≥ 0.5 | mAP@[.5:.95] | greedy matching order dependence — use Hungarian at eval too |
| F3 | sequence accuracy (ordered) | set F1 (unordered) | a correct set in the wrong order scores 0 — intentional |
| F4 | exact-string accuracy (case-sensitive **and** insensitive) | 1 − CER | dataset has mixed case; report both |
| F5 | exact match | normalized EM | number words (`minus Seven`) need a normalizer |
| F6 | success @ tolerance (e.g. ≤1° / ≤4% diagonal) | MAE | report tolerance curve, not one number |
| System | macro-F1 over families | p50/p95 latency, ECE, abstain rate | macro-F1 hides the 100k sample skew |

**Click tolerance:** use ≤ 4% of the image diagonal (a common pointing convention, and roughly a 9–28 px radius on these images). Calibrate it with the organizers; if the harness clicks, tolerance is the score.

---

## 12. Revised recommendation: **Mixture of Small Experts + Orchestrator**

> This section supersedes the single-trunk design in §6–§7 for your constraints. The reasoning: the label spaces are heterogeneous, per-expert debugging is far cheaper under hackathon time pressure, and each expert trains independently on 2–8 GB of VRAM. Total parameters stay under ~30M — smaller than one CLIP tower.

### 12.1 The shape of the system

```text
                    ┌─────────────────────────────────────────────┐
  instruction ─────►│ Orchestrator                                │
  task_hint ───────►│  1. metadata / regex / 19-way probe router  │
  image ───────────►│  2. expert plan (1..3 experts + solver)     │
                    │  3. run → validate → confidence → escalate  │
                    └───────┬───────────────┬─────────────────────┘
                            │               │
        ┌───────────────────┼───────────────┼──────────────────────┐
        ▼                   ▼               ▼                      ▼
   E1 CellNet          E2 YOLO11n      E3 CRNN/CTC          E6 AlignNet
   grid cell sets      box families    OCR strings          angle / drag
        │                   │               │                      │
        │                   ▼               ▼                      │
        │            E4 GlyphNet      E5 Solver / QA              │
        │            crop classes      arithmetic, commonsense    │
        └───────────────────┴───────────────┴──────────────────────┘
                            ▼
                   JSON prediction + confidence
```

**Six experts (E1–E6) plus one router (E7), not nineteen models.** Specialization follows the *output algebra* (§4), which is what actually differs. Two categories that both emit boxes share E2; two categories that both emit strings share E3. This is the efficient form of your idea: split where the head differs, share where it does not.

| Expert | Covers | Model | Params | Train VRAM | Infer (T4, fp16) |
|---|---|---|---:|---:|---:|
| **E1 CellNet** | `3×3 grid`, `full-image grid` | ResNet18 / ConvNeXt-T + FiLM text + 9-way sigmoid | 12–20M | 6 GB | 3–6 ms @224 |
| **E1b SwapHead** | `3×3 jigsaw-swap` | 9-cell embedding + 72-way ordered-pair classifier | +0.2M | shares E1 | +0.5 ms |
| **E2 Detector** | brightness, color, geometric, hollow, inverted, rotated, vowel, arithmetic-selection | YOLO11n (2.6M, 6.5 GFLOPs @640) | 2.6M | 6 GB | 2–4 ms @640 |
| **E3 OCR** | classic, distorted-word, arithmetic-character | CRNN: 7-layer CNN + 2×BiLSTM + CTC | 5–8M | 4 GB | 2–3 ms @32×128 |
| **E4 GlyphNet** | crop-level letters/digits/orientation | MobileNetV3-Small / ResNet18, 62 classes + 4 orientations | 1.5–3M | 2 GB | <1 ms @64 |
| **E5 Solver/QA** | text arithmetic, commonsense, arithmetic-selection logic | parser + calculator + subset-sum; tiny text MLP only for commonsense | <1M | CPU | <1 ms |
| **E6 AlignNet** | sliders, sliding-block, rotation-block | Siamese CNN (shared trunk), 2 heads (`cos,sin`; `dx,dy`) | 2–5M | 4 GB | 2–4 ms @224 |
| **E7 Router** | fallback task ID | linear probe on frozen CLIP/SigLIP embedding (19-way) | 1M | CPU | <1 ms |

**Totals:** ~25–30M parameters, ~60–80 MB fp16, all experts resident in one process, ≤ 12 ms of compute for any single request. Nothing needs to be evicted; no model reload latency.

### 12.2 Why this beats a single shared trunk here

| Criterion | 6 experts + router | one shared trunk + heads | one VLM |
|---|---|---|---|
| Per-task accuracy at 5k samples | **highest** — each expert is small, fully fine-tuned | slightly lower (shared capacity competes) | lower on precise boxes |
| Debuggability | **isolated**: one expert, one metric, one bug | coupled: a head regression can be a trunk issue | worst |
| Parallel work | **one teammate per expert** | one training pipeline | one pipeline |
| Total params | ~30M | ~25M | 2B+ |
| Latency | **sum of invoked experts only** | one pass | 100 ms+ |
| Failure isolation | one expert down → one family degraded | one crash → everything | one crash → everything |
| Extra plumbing | expert registry + composition + calibration | less | least |

The plumbing cost is real but small (~300 lines): a registry, a plan, a validator, a calibrator. That is cheaper than debugging a coupled multi-task model in 48 hours.

---

## 13. Expert specifications

### 13.1 E1 CellNet — grid cell sets

- **Input:** full image resized to 224 or 384 (aspect preserved, padded). **Text:** entity embedding from the instruction (`car`, `sheep`, …) injected with FiLM (`γ, β = MLP(e)` on the pooled feature). **Output:** 9 logits, sigmoid.
- **Why text-conditioned at all:** the same grid can ask for a different entity; conditioning avoids one model per entity and makes the head work on new entities whose word embedding is close to a known one.
- **Head-only baseline:** frozen CLIP/SigLIP image embedding × frozen text embedding of the entity, cosine over 9 cell crops → zero-shot. Run this on day 1; it tells you whether training is worth it. Expect large gains from fine-tuning because the entity list is closed.
- **Jigsaw:** reuse the 9 cell embeddings; classify the ordered pair as one of 72 classes (`E1b`). Do not add a permutation decoder for k=2.
- **Sampling:** 16.5k samples across the three grid categories; cell positive rate is high (3/9, 5–9/9), so plain BCE works. Check per-cell calibration, not just exact-set accuracy.

### 13.2 E2 Detector — YOLO11n for all box families

- **Labels:** convert every box family to YOLO format. Class = entity when the label names it (arithmetic numbers, letters); otherwise a single `object` class. Keep the source category as a metadata field so the orchestrator can attach the right post-processor.
- **Why YOLO11n:** 2.6M parameters, 6.5 GFLOPs, 39.5 COCO mAP, 1.5 ms on T4-TensorRT ([docs](https://docs.ultralytics.com/models/yolo11/)). Fine-tuning at 640 on 40k boxes is minutes-to-hours, and it handles variable k, overlapping shapes, and small glyphs better than anything else at this size.
- **Do not** ask E2 to decide order, darkness, or correctness. It localizes; other experts decide.
- **Brightness / color / geometric / hollow:** E2 finds candidate boxes; the *comparator* is deterministic or a tiny crop scorer (mean luminance, hue distance). Cheapest and most accurate: mean luminance for darkest/brightest, Lab color distance for the pink/light-green star.
- **Inverted / rotated letters:** E2 finds glyphs; E4 classifies orientation; the orchestrator picks the one matching the instruction (`counterclockwise by 79°`).
- **Thresholds:** per-category confidence and NMS-free top-k selection, tuned to maximize set-F1. Cap k at 16.

### 13.3 E3 OCR — CRNN + CTC

- **Architecture:** 7-layer CNN (32→256 channels), 2-layer BiLSTM (256), linear to 64 symbols, CTC loss — the standard CRNN recipe ([arXiv:1507.05717](https://arxiv.org/abs/1507.05717)).
- **Targets:** `classic` (6 chars, mixed case; 100k samples), `distorted-word` (2 words), `arithmetic-character` (expression + result). Train one model per target shape, or one model with a task token.
- **Mixed case matters:** `0O`, `1lI`, `5S`, `2Z` confusions dominate errors. Keep case in the vocabulary and report case-sensitive accuracy; if the harness is case-insensitive, map at post-process, not in training.
- **Fallback:** PaddleOCR/EasyOCR can read clean arithmetic and classic images with no training; use them to bootstrap pseudo-labels and to sanity-check E3. They are slower and weaker on adversarial distortion but need zero GPU.
- **Augmentation:** JPEG, blur, noise, perspective warp, small rotation, per-character spacing jitter. No flips.

### 13.4 E4 GlyphNet — crop classifier

- 62-class (digits + upper + lower) or 36-class classifier on 64×64 crops, plus 4-way orientation (for inverted/rotated families). ~2M params, <1 ms.
- Used as the *second stage* of E2 for `vowel`, `sequential`, `arithmetic-selection`, `rotated-letter`. Train it on crops cut from the labels (free, exact supervision) plus synthetic glyphs.
- This two-stage split is why YOLO alone can never do these tasks: detection gives the box, classification gives the identity, and a solver gives the answer.

### 13.5 E5 Solver/QA — deterministic wherever possible

- `text-based arithmetic`: parse `2 × 17 = ?` with a restricted grammar/AST, compute with Python integers. 100% correct on well-formed input; no model needed.
- `arithmetic-selection`: E2+E4 give `(value, box)` for all numbers; a subset-sum solver over combinations of 3 finds the *set* that sums to the target. This converts a hard regression into an exact search and typically beats any end-to-end model. If several triples exist, pick the one with the highest detector confidence sum.
- `commonsense reasoning`: template/retrieval first (`Either A or B. If not A → B`), small text classifier second. The CSV has 1,000 rows; do not train a language model on it.
- **Rule:** if the answer space is finite and checkable, solve it. Models should read, not conclude.

### 13.6 E6 AlignNet — continuous actions

- **Siamese** shared CNN (ResNet18-ish) on `(bg, tg)`; concat features; head 1: `(dx, dy)` normalized; head 2: `(cos θ, sin θ)`.
- **Training data:** generate thousands of synthetic pairs by applying known translations/rotations to any image in the dataset (including grid collages). You have no labels for these three categories — synthetic pairing is the only honest route, and it generalizes because the transform is the label.
- **Output convention:** predict the transform that maps *target* onto *background* (or the reverse — pick one and document it). Ambiguity here is the classic source of sign errors.
- **Tolerance metric:** angle MAE in degrees; endpoint error in pixels.

---

## 14. Orchestrator: deterministic routing and composition

### 14.1 Routing table (evaluated top-down, first match wins)

| Priority | Signal | Example | Routes to |
|---|---|---|---|
| 1 | explicit `task_hint` / folder | `3×3 grid selection` | `E1` |
| 2 | grid + entity regex | `click the (\w+) in the (\d+)x(\d+) grid` | `E1` |
| 3 | grid parts regex | `click the parts of the grid that contain a` | `E1` |
| 4 | misplaced tiles | `two misplaced tiles` | `E1b` |
| 5 | arithmetic | `calculate the result` (no image) / `sum up to (\d+)` (image) | `E5` / `E2+E4+E5` |
| 6 | shape/star/letter regex | `darkest and brightest` / `hollow shapes` | `E2` (+comparator) |
| 7 | rotation/drag words | `rotates? counterclockwise by` / `align` / `slide` | `E6` |
| 8 | free-text question | no visual keyword | `E5` |
| 9 | fallback | none matched | `E7` probe → plan |

Regex rules are inspectable, instant, and cover the templated instruction set in this dataset; the 19-way probe is a safety net, not the primary router. **Never** call an LLM to route.

### 14.2 Composition plans

```text
full-image grid   ──► E1 ──► cells
jigsaw            ──► E1 ──► swap pair
arithmetic-sel    ──► E2 ──► boxes ──► E4 ──► (value,box) ──► subset-sum ──► 3 boxes
sequential        ──► E2 ──► boxes ──► E4 ──► (letter,box) ──► sort by instruction order
vowel             ──► E2 ──► boxes ──► E4 ──► (letter) ──► filter {A,E,I,O,U}
brightness        ──► E2 ──► boxes ──► luminance ──► argmin/argmax
rotated letter    ──► E2 ──► boxes ──► E4-orient ──► match θ
classic           ──► E3 ──► string
slider/block      ──► E6 ──► vector
```

Each plan is a list of `(expert, op)` steps with typed inputs and outputs. The orchestrator runs a plan only if the previous step's validation passes; otherwise it falls through to the escalation ladder (§14.4).

### 14.3 Validation before confidence

- **Range:** cells ∈ `[0, rows*cols)`, boxes inside the image, angle in `[0,360)`, drag within the image bounds.
- **Cardinality:** expected k from the instruction (`two misplaced`, `three numbers`, `all`); reject 0 or > cap.
- **Geometry:** detections must not overlap more than 70% (duplicate boxes); grid answers must be distinct cells.
- **Composition consistency:** subset-sum must equal the target *exactly*; letters must match the requested set; ordering must be a permutation.
- A validator failure is a routing signal, not an exception: re-run with TTA or escalate.

### 14.4 Escalation ladder

1. **Retry with TTA** (2–3 scales/crops) and merge by confidence.
2. **Second expert** when available (`E2+E4` vs `E1` for grid tasks; OCR vs detector on glyphs).
3. **Optional VLM adjudicator** (Qwen3-VL-2B, JSON-constrained) for the small slice where experts disagree. Budget: ≤10% of requests, ≤5 s timeout.
4. **Abstain** with a structured reason. A calibration-aware abstain is better than a confident wrong click.

### 14.5 Confidence and calibration

- Calibrate each expert with temperature scaling on its validation split; store `T` in the registry.
- For composed plans, fit an **isotonic regressor** on `(plan_score, correct)` validation pairs; the product of step scores is not calibrated and will be systematically overconfident.
- Choose per-expert thresholds `τ_e` to maximize F1 at a target escalation rate (≤ 15%); report accuracy at 85% coverage.
- Log every decision (route, plan, scores, timings) as JSONL — this is your evaluation engine and your demo story.

---

## 15. Training each expert

### 15.1 Shared contract, independent runs

Every expert is a directory with the same interface, so the orchestrator never changes:

```text
experts/<name>/
  config.yaml     # data, model, optim, calibration
  train.py        # reads the normalized JSONL from §9
  eval.py         # emits metrics.json + predictions.jsonl
  calibrate.py    # fits temperature/isotonic, writes calib.json
  export.py       # ONNX / TorchScript for the demo
  README.md       # owner, accuracy, latency, known failure modes
```

```python
class Expert(Protocol):
    name: str
    accepts: set[str]           # families it can serve
    def predict(self, image, instruction, meta) -> dict: ...
    def confidence(self, pred) -> float: ...
```

- **Data:** all experts read the same canonical JSONL (§9); no expert re-parses raw labels. This is the single highest-leverage invariant in the project.
- **Splits:** one shared grouped split file (hash-based), so no expert accidentally trains on another's validation images.
- **Seeds and configs:** log the git hash, config hash, and split hash in `metrics.json`. A submission that cannot be reproduced cannot be defended.
- **Budgets:** E1 ~4 h, E2 ~2 h, E3 ~3 h, E4 ~1 h, E6 ~2 h on one 8–16 GB GPU. Run them in parallel across teammates/GPUs.

### 15.2 Training details that matter

| Expert | Optimizer | LR | Batch | Epochs | Key trick |
|---|---|---|---:|---:|---|
| E1 | AdamW | 3e-4 (head) / 1e-5 (backbone) | 64 | 15–25 | FiLM on entity embedding; class-balanced cell BCE |
| E2 | SGD/AdamW (Ultralytics default) | 1e-2 → cosine | 32 @640 | 60–100 | mosaic off for small glyphs; cache `ram` |
| E3 | AdamW | 1e-3 | 256 | 30–50 | CTC + case-preserving vocab; curriculum clean→noisy |
| E4 | AdamW | 1e-3 | 256 | 10–20 | crops from detector labels + synthetic glyphs |
| E6 | AdamW | 3e-4 | 64 | 20–30 | synthetic pairs over all images; sin/cos target |

- **Frozen first, then unfreeze** for E1 and E2's backbone; E3/E4 train from scratch (they are small and the domains are narrow).
- **AMP** everywhere; `channels_last` for CNN experts; `torch.compile` optional (measure before adopting, it can add minutes to a hackathon iteration loop).
- **Early stopping** on the family metric, not loss. Keep the best checkpoint by macro-metric.

---

## 16. Hardware and optimization

| Resource | Minimum | Comfortable | Notes |
|---|---|---|---|
| GPU | 1 × 8 GB (RTX 3060/T4) | 1 × 16–24 GB (4090/A10) | experts train sequentially/parallel; no 40 GB needed |
| RAM | 16 GB | 32 GB | caching decoded 224px images is the real RAM cost |
| Disk | 12 GB free | 25 GB | dataset + checkpoints + ONNX exports |
| CPU-only demo | possible | — | E1 ResNet18 ONNX ~15 ms, YOLO11n ONNX ~30 ms, CRNN ~10 ms |

**Optimization order (stop when the latency budget is met):**
1. Resize to the smallest size that preserves accuracy (ablations at 224/320/384).
2. fp16 + `channels_last`; export each expert to ONNX, run with ONNX Runtime or TensorRT.
3. Run experts concurrently only when a plan needs them (E2→E4), batch the crops in E4.
4. Cache the vision embedding for repeated grid images.
5. Dynamic batching at the service layer (FastAPI + a queue); keep p95 under the harness timeout.

**Do not** optimize by quantizing to INT8 before you have a calibration set — accuracy drops on small glyphs first.

---

## 17. Evaluation methodology

### 17.1 Three levels

1. **Per-expert unit eval** on its own held-out split (fast CI gate on every commit).
2. **Pipeline eval** on the canonical JSONL with the real orchestrator (routing + composition + calibration).
3. **Robustness eval** on transformed inputs: resize ±20%, JPEG q40, Gaussian noise, ±5° rotation, brightness shifts, and **held-out instruction templates/entities**.

### 17.2 Reporting

- Per-category: n, accuracy (family metric), 95% bootstrap CI (1,000 resamples), latency p50/p95.
- Macro-F1 over families (unweighted) as the headline; micro accuracy as the secondary — `classic` would otherwise dominate.
- **Oracle routing** (always pick the correct expert) as the ceiling; **router confusion** to show where the orchestrator wastes accuracy.
- **Coverage–accuracy curve**: accuracy at 100/95/85% coverage after abstention. This is the honest way to present a confidence mechanism.
- **Calibration:** ECE (10 bins) before/after temperature scaling; reliability diagram for the demo slides.
- **Ablations:** frozen vs unfrozen, text conditioning on/off, TTA on/off, solver vs model for arithmetic-selection. One row each, same split.

### 17.3 Leakage and validity checks

- Split by perceptual hash; assert zero hash overlap between train/val/test.
- Assert no duplicate `(image, instruction)` pairs across splits.
- Check that the OCR train set does not contain the exact images of the grid collages (they come from the same scene pool).
- For the synthetic-pair families, split by *source image*, not by generated pair — otherwise you leak the background.

---

## 18. Roadmap (5 working days, 3–5 people)

| Day | Workstream A (data) | Workstream B (experts) | Workstream C (system) | Gate |
|---|---|---|---|---|
| 1 | canonical JSONL, parser tests, hash split, entity/synonym table | E1 zero-shot CLIP baseline; E2 YOLO baseline on box families | FastAPI skeleton, JSON schemas, router regex table | every category has a baseline number |
| 2 | crop dataset for E4; synthetic pairs for E6 | E1 fine-tune; E3 CRNN on classic; E2 full box union | validator + calibration harness + JSONL logging | 3 experts beat baseline |
| 3 | hard-case audit, label-noise fixes, class balance | E4, E6, E5 solver; per-expert calibration | composition plans (E2→E4→solver) | pipeline runs end-to-end |
| 4 | robustness transforms, held-out templates | error analysis, targeted retraining, TTA | escalation ladder, ONNX export, latency | macro-F1 target met |
| 5 | final eval report, failure gallery | freeze weights, versioning | demo UI + fallback story | reproducible submission |

**Minimum viable demo (end of day 3):** grid cells, OCR string, one box family, arithmetic solver. That already covers 5 of the 8 families in your brief.

---

## 19. Verification checklist before you trust any number

- [ ] Confirm the vendor ↔ folder mapping with the organizers (none exists on disk).
- [ ] Confirm whether the harness expects cell indices, normalized points, or pixel boxes.
- [ ] Confirm whether grading is per vendor or per task folder.
- [ ] Confirm case sensitivity for OCR answers.
- [ ] Re-run the box-overlay spot check; 50 random samples is enough.
- [ ] Quantify duplicates with a perceptual hash across the full corpus.
- [ ] Decide how the 3 unlabelled interaction families are scored (angle? endpoint? success at tolerance?).
- [ ] Freeze a `test` split and **do not touch it** until day 5.

---

## 20. Direct answers, restated for the expert design

1. **YOLO suitable?** Yes for the eight box families, as *one expert*. No as the system — it cannot emit cells, strings, order, angles, or drag vectors.
2. **YOLO + text encoder?** Only if the text conditions *where* to look (FiLM/cross-attention). For this data, condition E1 on the entity and let E2 stay class-agnostic; that is cheaper and more accurate than bolting text onto a detector.
3. **Custom ViT + text transformer?** Worth it only for E1 (entity-conditioned cell sets), and only with a pretrained ViT. Elsewhere a small CNN is better per FLOP.
4. **Grounding DINO / MDETR / OWLv2?** Use as pseudo-label teachers for the unlabelled families and as an open-set fallback; do not deploy (≈172M params, box-only).
5. **Pretrained or from scratch?** Pretrained encoders + heads for every expert except E3/E4, which are small enough to train from scratch on 100k/60k crops.
6. **Position labels?** Canonicalize to cells (multi-hot) and normalized boxes; store the affine transform per sample; use exact grid↔box conversion for consistency checks.
7. **Losses/metrics?** BCE for cells, Hungarian L1+GIoU+CE for boxes, CTC for strings, CE for text, `1-cos` for angles, SmoothL1 for drag; per-family metrics in §11.
8. **Different sizes/grids?** Aspect-preserving letterbox to a fixed square + padding mask; parse grid `(rows, cols)` from the instruction; derive cell geometry at runtime.
9. **Multiple objects?** Set prediction in E2 (k up to 16, no NMS), multi-label in E1, and solvers for multi-answer arithmetic/ordering.
10. **Efficient architecture?** Six small experts (~30M total, ~60–80 MB fp16), one shared preprocessing contract, deterministic routing, ONNX for the demo. That is the lowest-resource design that still covers all six output algebras.

---

## 21. Final decision table

| Criterion | Shared trunk + heads (§6) | **6 small experts + orchestrator (recommended)** | YOLO11n only | Grounding DINO / OWLv2 zero-shot | Qwen3-VL-2B LoRA |
|---|---|---|---|---|---|
| Cell sets (F1/F1b) | good | **best** | impossible | weak (no cell output) | good |
| Box sets (F2/F3) | good | **best** (YOLO + glyph + solver) | good | good zero-shot, weak on synthetic shapes | medium |
| OCR (F4) | medium | **best** (dedicated CRNN) | impossible | weak | good |
| Text/number (F5) | good | **best** (deterministic) | impossible | impossible | good |
| Angle/drag (F6) | good | **best** (Siamese + synthetic pairs) | impossible | impossible | medium |
| Trainable params | ~20–25M | ~25–30M | 2.6M | 0 | ~2B base + LoRA |
| Train VRAM | 8–16 GB | **2–6 GB per expert** | 6 GB | none | 14–18 GB |
| Inference latency | 10–20 ms | **≤ 12 ms** | 1–2 ms | 40–120 ms | 100–400 ms |
| Data efficiency at 5k/task | medium | **high** (each expert sees all its family) | medium | n/a (zero-shot) | low without SFT |
| Debuggability | medium | **high** (per-expert CI) | high | low | low |
| Parallelizable across team | low | **high** (one expert per person) | high | high | medium |
| Implementation risk | medium | low–medium (plumbing) | low (but scope-limited) | low (but scope-limited) | high (VRAM, latency, coordinate precision) |
| Hackathon fit | good | **best** | insufficient | useful teacher | optional adjudicator |

