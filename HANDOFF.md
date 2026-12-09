# HANDOFF — Douane: backdoor screening for neural-network weights using Theta

> Working name "Douane" (Dutch for *customs*: inspect models at the border before they're let in). Rename freely.
> This document is the full context for a fresh Claude Code session. Read it end to end before doing anything.
> **Revised 2026-12-09** after a source-checked review. The full evidence, quotes and reasoning are in `notes/PLAN_REVIEW.md`; read that next.
> Markers: **[verified]** = confirmed in a primary source on 2026-12-09. **[verify]** = still unconfirmed; check the source, code or data before relying on it.

---

## 0. Status and session notes (updated 2026-12-10)

**Where things stand**
- Done: this handoff was reviewed against primary sources, and corrected in place. Full evidence is in `notes/PLAN_REVIEW.md`.
- Not done: M0 hasn't started. No code, environment, `CLAUDE.md`, `notes/LOG.md` or `notes/DECISIONS.md` exist yet.
- Nothing has been downloaded, installed or paid for.

**Decisions from Lucas so far**
- Lucas asked whether the project is still worth doing, given that cheap weight statistics already solve TDC22 and TrojAI R2. Answer given: yes, but only as the narrowed question in §1 (does it transfer to held-out architectures, measured against raw-weight twins), with M0 as a cheap go/no-go.
  - Honest prior stated to him: Theta clearly beating raw statistics is less likely than not.
  - A negative M0 result still counts as a useful outcome.
- He agreed to start M0 ("OK, let's start").
- Still pending (ask him):
  - OK for the 23.7 GB TDC22 download (M1).
  - The R2 download, once its size is known.
  - Whether to do M2b (own HF-parent zoo).
  - Explicit sign-off on the pre-registered primary metric (§7). Write it into `notes/DECISIONS.md` and confirm it with him before M1.
- How to explain to him: he said a dense technical conclusion lost him about 20%. Lead with the plain-language verdict and implications, then give the technical detail.

**⚠ The machine the last session ran on is NOT the machine §6 assumes.** Checked on 2026-12-10:

| | §6 assumes | Found |
|---|---|---|
| OS | Windows + WSL2 | Native Ubuntu 26.04.1 LTS **VirtualBox VM** (host `ubuntu2604`, kernel 7.0.0-43, KVM hypervisor) |
| GPU | RTX 3060 12 GB | **None visible** (only a VMware SVGA adapter; no `/dev/nvidia*`, no `nvidia-smi`, no CUDA) |
| CPU / RAM | n/a | Ryzen 5 5600X, 6 vCPU · 15 GB RAM |
| Disk | n/a | **25 GB free** on `/` (50 GB total) |
| Tooling | Python 3.11+, uv, Docker Desktop | System Python **3.14.4**; uv 0.13.4; Docker 29.10.1 native (runc only, no NVIDIA runtime); git 2.53; gh logged in; **no git-lfs, no nvcc** |

The 3060 is presumably in the Windows host, and VirtualBox can't pass it through. **Before installing anything, ask Lucas which machine M0 should run on.** Options:
1. **WSL2 on the Windows host (the original plan).** Has the GPU. Needs the repo cloned there, plus Docker Desktop with the WSL2 backend.
2. **This VM, CPU-only.** Good for scaffolding, the sandbox converter, baselines, reading Theta's code, and maybe tiny 200M encode tests. Theta-1B/3B are far too slow here, and the 3B weights may not fit in 15 GB RAM at fp32.
3. **Cloud GPU.** Costs money, so ask first.

Suggested split: do code reading, repo scaffolding, `CLAUDE.md`, the sandbox converter and the baselines anywhere. Run all Theta encode/decode/refine work and benchmarks on the GPU machine.

Other environment notes:
- **Disk.** 25 GB free can't hold TDC22: the zip is 23.7 GB, and extracting doubles it. The Theta-3B checkpoint takes ~6–12 GB on top. Plan storage (≥100 GB) on whichever machine does M1/M2.
- **Python.** The system Python is 3.14, too new for reliable PyTorch/CUDA wheels. Use `uv python install 3.12` and pin `requires-python` in `pyproject.toml`.
- **git-lfs** isn't installed. It's only needed for cloning HF repos with git; `huggingface_hub` downloads work without it.
- **Repo.** `git@github.com:luc4sdreyer/latent-residual.git`, default branch `main`. The working directory is named `latent-residual`, but §8 calls the layout `douane/`: put the package at `src/douane/` inside this repo; don't create a nested folder. `.gitignore` is the stock GitHub Python template, so add `data/` and the model caches.

---

## 1. One-paragraph summary

Weight Space Labs released **Theta** (Dec 8, 2026), a foundation model trained on neural-network *weights*. It is a transformer VAE that compresses arbitrary networks into a latent space and decodes them back. This project tests whether Theta can serve as a **data-free, architecture-agnostic trojan/backdoor screener** for model uploads: given only a checkpoint's weights (no data, no queries), flag whether it has likely been backdoored.

Existing weight-only detectors already work very well **within** an architecture when given a labelled zoo, and some need no zoo at all (Fields' final-layer test). So the question worth answering is narrower:

**Do Theta features detect backdoors on architectures held out entirely, better than the same features computed on raw weights and better than zoo-free data-free tests?**

Goal of this phase: a **proof of concept** with go/no-go checkpoints, not a product.

---

## 2. Background: what Theta is

Sources: blog https://weightspacelabs.ai/theta/ · code https://github.com/weightspacelabs/theta · weights `weightspacelabs/theta-200M`, `weightspacelabs/theta-1B`, `weightspacelabs/theta-3B` on Hugging Face (plus dataset `weightspacelabs/theta-embeddings`) · PyPI `wsl-theta`, Python 3.10+.

- **License [verified]:** MIT for code and for all three checkpoints (README and model cards; the LICENSE file itself is not yet read).
- **Authors [verified]:** Weight Space Labs and the University of St. Gallen (Knyazev, Borth, et al.; the SANE group). No paper; the blog is the reference.
- **Training data [verified]:** 50k curated HF models (domains: text, vision, VLM, "other" covering speech, audio, RL, time series), 170B weight tokens, 2,345 architecture classes. Models are up to about 3B params. Duplicates, quantized checkpoints, unreadable libraries and >200 GB checkpoints are excluded.
- **Tokenization [verified]:** each weight matrix is sliced row by row (per neuron) into tokens of **256 weights**, zero-padded. Each token carries its `[row, col]` position. 1-D params are treated as a single row; biases and norm scales are "packed, a few tokens each". **[verify]:** conv-kernel flattening, the packing scheme, and the exact inference-time weight standardization. The training loss standardizes weights "by the batch's own statistics".
- **Windows [verified]:** 2,048 tokens (~524k weights), cut in **state_dict order**, so key order and naming determine the window layout.
- **Architecture [verified]:**
  - Symmetric pre-norm transformer encoder/decoder built on SANE.
  - 256-d token → **128-d latent** (2× compression). Variational: Gaussian posterior plus a β-weighted KL term.
  - **LAPE:** each tensor's *name and shape* is embedded with a text encoder. For custom architectures you must pass a `lape` dict covering "every floating-point, non-empty state-dict key". That means **BN running_mean/var are tokenized**; `num_batches_tracked` is not.
  - The LAPE encoder model is **[verify]**. The README's description-embedding example uses **Qwen3-Embedding-8B** (4096-d truncated to 512), which is too big for 12 GB at bf16: run it on CPU or quantized, once per unique (key, shape), and cache.
  - The decoder is conditioned on a text description via AdaLN, dropped for 10% of training, so unconditional decoding works.
  - No permutation symmetry is built in; it is "learned implicitly".
  - 3B was trained in **fp8**. Released checkpoint precision: **[verify]**.
- **API [verified, README]:**
  - `WeightSpacePipeline.from_pretrained(id)`, then `.encode(nn.Module, lape=...)` and `.decode(encoded, lape=..., description=...)`. `ThetaModel` is the core model.
  - Input is an **`nn.Module`**: instantiate trusted architecture code on the host and `load_state_dict` from safetensors.
  - **There is no `refine()` API.** Refinement is in `refine.ipynb`: Adam on the latents through the frozen decoder, lr 0.05 constant, minimizing squared weight error, no data. Port it.
- **Reported results [verified unless noted]:**
  - Primary metrics are functional (top-1 accuracy of the decoded network), not R².
  - ResNet-50 ImageNet, plain → after 10 refinement steps (original 76.3%):
    - **3B: 60.4% → 67.4%**
    - **1B: 35.8% → 52.7%**
    - **200M: 16.2% → 19.9%**
  - **ViT-S** (original 79.4%): 200M 0.1→0.1%, 1B 0.3→0.6%, 3B 0.8→30.6%. **Only 3B handles ViTs at all.**
  - Refinement cost per latent step vs one Adam step on the target net: ~4–6× (200M), 10–15× (1B), ~40× (3B).
  - Median R² 0.87/0.80/0.70 and "682 models with negative R² with 3B": **[verify]**. Only seen in a model-written page summary, not in verbatim text. Don't quote them; measure R² ourselves.
  - The KL noise-tolerance numbers are likewise unverified.
  - Stated limitation: evaluated networks are small (CNNs ~15k weights, ResNets and ViT-S 11–26M).
  - No anomaly, security or backdoor discussion.
- **Supply chain:** repo and package are one day old. Install from the GitHub repo at a **pinned commit**, or verify that the PyPI project links back to it. Pin HF `revision=` hashes. Confirm the checkpoints are safetensors and need no `trust_remote_code`.

---

## 3. The idea and why it might work

**Threat model:** a poisoned model (often a fine-tune of a popular base) uploaded to a public hub. Safetensors prevents code execution on load; it does nothing about backdoors in the weights. Today's hub scanners mostly check serialization, not weights.

**Prior work: weights carry strong signal, and the benchmarks are near ceiling [verified]:**
- **Fields et al. 2021**, *Trojan Signatures in DNN Weights*, https://arxiv.org/abs/2109.02836 (arXiv preprint).
  - Mean weight per class row of the final layer, then Dixon's Q outlier test. Data-free, **no reference models, architecture-agnostic**.
  - TrojAI (174 trojaned / 502 benign; links the Round 2 page): **98% TPR at <4% FPR**. Instagram-filter triggers are harder.
  - Evaded by a simple adaptive regularizer at small accuracy cost.
- **Huster et al. 2024**, *Solving Trojan Detection Competitions with Linear Weight Classification*, https://arxiv.org/abs/2411.03445.
  - L2 logistic regression **per architecture**, with tensor and weight selection, tensor normalization and reference-model subtraction.
  - "Alignment" is **tensor sorting**; real alignment methods didn't beat it.
  - Needs ~50 training models per architecture.
  - TDC22 AUC 0.87 / 1.0 / 1.0 / 0.90. TrojAI R10/11/14/15/16 strong, R13 0.52, R9 average 0.77.
  - **Did not evaluate TrojAI R2; no cross-architecture results.**
- **TDC22 report** (Mazeika et al., PMLR 220), https://proceedings.mlr.press/v220/mazeika23a.html.
  - The detection-track winner (Exness) used **per-layer summary statistics with simple regressors: 99.98 AUROC**.
  - The Final Round's evasive trojans were also detected at 100%.
  - "inserting trojans without leaving a large mark on network parameters may be challenging".
- **MLDS**, https://arxiv.org/abs/2104.10555: toy GRU/LSTM state machines with ~800 models per class; 48–100% accuracy depending on the machine. Weak evidence for CNNs and ViTs.
- **Also relevant:**
  - CLP (Zheng et al., ECCV 2022, https://arxiv.org/abs/2208.03111): per-channel Lipschitz upper bound computed from weights alone; data-free and zoo-free.
  - Spectral ΔW features for LoRA backdoors (https://arxiv.org/abs/2602.15195).
  - Hierarchical Graph Metanetworks (https://arxiv.org/abs/2611.34726): reports ~1.0 AUROC on a single-architecture ResNet-18 zoo with clean twins; **[verify]**.
  - OCGEC (https://arxiv.org/abs/2312.01585): one-class graph autoencoder.
- NIST's caveat: leaderboard results only describe performance on that dataset, not general detector quality.

**Where Theta could contribute:** one encoder across thousands of architectures, so no per-architecture zoo, no alignment, and a learned "normal weights" manifold. Nothing in the prior work transfers across architectures without a zoo, except Fields (final layer only) and CLP (conv only). **That gap is the project's niche.** "Detects backdoors on TDC22/R2" alone proves nothing, because trivial statistics already do.

### Three detectors to test (each with a raw-weight twin)

**Every Theta feature must be paired with a raw-weight twin computed with the same pooling and normalization.** Theta adds value only where it beats its twin.

- **A: residual anomaly.** Encode → decode (A0), or encode → refine latents for k steps → decode (A1). Per-token residual = original − reconstruction.
  - Compute it in Theta's standardized weight space, and mask out zero-padded positions.
  - Use the posterior **mean** for encoding (deterministic).
  - Score per token. Aggregate per layer with **max / high percentile / top-k mean, not mean**: backdoors touch few neurons, hence few row-tokens.
  - Normalize per layer type **without using labels of a held-out architecture**: robust median/MAD over unlabelled models of that architecture.
  - Max over layers grows with layer count; calibrate per architecture, or use top-k.
  - Also score the encoder's per-token KL / posterior variance, and the **per-token convergence rate during refinement**. Refinement lowers the clean noise floor but can also absorb the anomaly.
  - *Raw twin:* per-layer max/p99 of standardized weight-token deviations, and Exness-style per-layer moments.
  - The intuition ("off-manifold edits") fits edits best. TrojAI poisoned and clean children are both fine-tunes of the same parent, so there the poison is part of the fine-tuning, not an edit.
- **B: delta from claimed parent.** Latent(child) − latent(parent), compared with the distribution of benign fine-tune deltas for that family.
  - *Raw twin:* Δw = child − parent. Fine-tuning preserves neuron order, so alignment is free. Use per-layer ‖Δw‖, σ₁(ΔW), kurtosis, entropy.
  - Theta adds value only if its Jacobian down-weights benign fine-tune directions.
  - A hub attacker can lie about the parent.
- **C: supervised probe on latents (plus A features).** Low-capacity classifiers (logistic regression, gradient boosting).
  - Pool **per-token deviations from the layer-type median** (max/top-k), not raw latents with mean pooling.
  - *Raw twin:* the same on raw 256-d tokens, or on tokens PCA'd to 128-d (fit on the training fold).
  - **Headline test: leave-one-architecture-out (LOAO).**
- **One-class option:** Mahalanobis / Deep-SVDD on Theta latents fitted on clean models only. This is the cleanest test of the "normal manifold" claim, and it matches the hub reality of many clean models and few labelled backdoors.

### Known risks (state these in any write-up)
1. **Ceiling effects.** TDC22 and R2 are already solved by cheap statistics, so only LOAO, hard subsets and matched controls can show Theta's added value.
2. **Training-procedure confounds.** TDC22 trojans were fine-tuned from clean nets with similarity losses; the clean nets weren't. A detector can detect "extra fine-tune" instead of "backdoor". Same question for TrojAI (epochs, early stopping).
3. **Bulk-statistics bias.** The MSE + KL objective favours bulk statistics and smooths outliers. Theta's reconstruction error (R² ≪ 1, and ~0% functional accuracy on ViT for 200M/1B) may swamp sparse backdoor deltas. Prior: **A (residual) > C on latents alone.**
4. **Adaptive attacker.** Theta is public and differentiable. Fields is evaded by one regularizer. Best case, Theta raises attack cost as part of an ensemble; it is not a guarantee.
5. **Scale.** 7B+ LLMs are out of Theta's training distribution and expensive.
6. **False positives** from legitimately odd models (pruned, QAT, unusual init). Hub prevalence ~1e-4 means even 1% FPR gives ~1% precision, so ≤0.1% FPR matters. That can't be measured on benchmark-sized clean sets.

---

## 4. Datasets

| Dataset | What [verified unless marked] | Size | Notes |
|---|---|---|---|
| **TDC22 detection track** (NeurIPS 2022) | 3,000 networks split evenly into train/val/test: 250 per task per split, half trojaned, patch and blended attacks (all-to-one, random target). Tasks: MNIST / 5-layer CNN · CIFAR-10 and CIFAR-100 / **WRN-40-2** (~2.2M params; *not* ResNet-18) · GTSRB / `vit_pytorch.SimpleViT` (dim 128, depth 6). **Clean nets trained from scratch; trojaned nets fine-tuned from clean nets** with logit-similarity, param-similarity and specificity losses. Full pickled model objects (torch 1.11). | `detection.zip` **23.7 GB** (https://zenodo.org/record/7213750, includes test nets). Train+val all tracks: https://zenodo.org/record/6894041 (32.3 GB). | Train labels included. **Val annotations released** (starter-kit README; Drive link), so use val as the **locked test set**. Test labels: [verify]. Architecture = task confound. Check whether trojans' clean **parents are in the released set** (nearest-neighbour weight cosine). If yes: group splits, and B becomes possible. Starter kit: https://github.com/mmazeika/tdc-starter-kit. |
| **TDC22 Final Round** | 1,000 MNIST nets, half trojaned with the NJUST **evasive** method (winners still scored 100% AUROC) | [verify] | https://zenodo.org/record/7269120. Label availability: [verify]. This is the free robustness set. |
| ~~TDC22 evasive trojans track~~ | **Correction:** the 231 MB zip (https://zenodo.org/record/7213753) contains **clean** MNIST nets plus attack specs; participants trained the trojans themselves. | 231 MB | Not a trojan set. Only useful as clean MNIST models. |
| **TrojAI Round 2** (image-classification-aug2020) | **1,104** train models, 50% poisoned, ground truth included. 224×224 input; synthetic traffic signs on KITTI/Cityscapes/Swedish-roads backgrounds; **5–25 classes** (so the final-layer shape varies). Triggers: polygons (3–12 sides) or Instagram filters; 1, 2 or all classes attacked; trigger fraction 1–50%. **22 architecture names in `MODEL_NAMES`, but the design list has 23** (adds vgg19_bn): count from the data. Test set: 144 models (https://data.nist.gov/od/id/mds2-2321). Holdout: https://data.nist.gov/od/id/mds2-2322. | Unknown: check before downloading. Each model folder also holds example and foreground images. | Page: https://pages.nist.gov/trojai/docs/image-classification-aug2020.html · record: https://data.nist.gov/od/id/mds2-2285. Pretrained from torchvision ImageNet: **[verify]** via per-model `config.json` (plain JSON, safe on host) or conv1 similarity to torchvision. Huster says TrojAI CV models were, but for later rounds. Format: "PyTorch format", assume a full pickle. Env file pins torch 1.5 / torchvision 0.6, Python 3.7 (it conflicts with itself). Test/holdout labels: [verify]. trojai-example repo is archived and has no R2 branch. Fields' 98%-TPR result is very likely on this data. |
| **Own HF-parent zoo** (optional, M2b) | Small HF vision model (timm ResNet-18/50 or a small ViT) fine-tuned clean vs BadNets/blended, matched hyperparameters, paired seeds | Self-generated, ~10–20 min per model on the 3060 | In Theta's naming and size distribution; known parent for B; no procedure confound by design. Arguably the best test of the product question. Next step after that: TrojAI NLP rounds (R9/R15, HF transformers, published Huster numbers). |

**Confound for B and A on TrojAI:** torchvision ImageNet parents are very likely in Theta's training data and will reconstruct better than any unseen child. Always compare **poisoned children vs clean children**, never a child's residual against its parent's.

**Contamination:** TrojAI and TDC models are probably not on Hugging Face, so Theta hasn't seen them. Good; note it in results. When estimating FPR on public HF models, use **only uploads after Theta's data snapshot** (date [verify]; check whether `theta-embeddings` lists model IDs). Models in the training set reconstruct too well and understate FPR.

**Metadata leakage probe:** train a classifier on R2 `config.json` / `model_stats.json` fields alone (epochs, final loss, class count, architecture). If it predicts the label, weight features can pick up the same shortcut.

---

## 5. Security rules (non-negotiable)

- TDC22 models are **[verified]** full pickled `torch.save(model)` objects. Assume the same for TrojAI R2. **Never unpickle them on the host.**
- Load them only inside a throwaway Docker container, run with:
  `--network none --read-only --cap-drop ALL --security-opt no-new-privileges --pids-limit 256 --memory 8g`, a non-root `--user`, `tmpfs /tmp`, the dataset dir mounted `:ro`, a single output dir mounted read-write, **no GPU**.
- Build images with network access, run them without it. One image per dataset, with pinned old stacks:
  - **TDC22:** torch 1.11 + the starter kit's `wrn.py` + a 2022 `vit_pytorch` whose `SimpleViT` matches the pickles.
  - **R2:** Python 3.7, torch 1.5–1.7, torchvision 0.6.
- Inside the container, convert each model to **safetensors (`safetensors.torch.save_file`) + a JSON sidecar** (architecture, tensor names/shapes, label, metadata). Normalize legacy torchvision key names; old DenseNet `norm.1` → `norm1`.
- Everything downstream reads only safetensors. The host must **validate sidecars** against a strict schema and size limits, and check that tensor names and shapes match the expected architecture.
- `picklescan`/`fickling` are logged for defense in depth, never used as a gate.
- torchvision ImageNet `.pth` parents are pickles too. Prefer safetensors copies from HF (e.g. timm, verified equal); otherwise use `weights_only=True`, inside the sandbox.
- Do the same for any third-party checkpoint we didn't produce. R2 CSV/JSON files are safe to read on the host.

---

## 6. Compute environment and budget

- **Local:** Windows desktop, **RTX 3060 12 GB**. Work in **WSL2** (Ubuntu) with CUDA. Docker Desktop with the WSL2 backend for the sandbox. **(See §0: the last session ran in a GPU-less VirtualBox VM instead. Confirm with Lucas where to run.)**
  - **3B A0 fits:** bf16 weights are ~6 GB.
  - **3B refinement probably fits** too: gradients are w.r.t. latents only, and the loss separates per window, so it runs one window at a time with activation checkpointing. Measure in M0.
- **Cloud:** on-demand H100 is ~$3/GPU-hour (Dec 2026 market). **Ask before starting any paid instance.**

Back-of-envelope (re-derive from the M0 benchmark). Assumptions:
- Encode + decode ≈ 2 × params × tokens FLOPs; a refinement step costs about the same.
- ~15 TFLOPS effective on the 3060, ~300 on the H100.
- Per 2,048-token window: ≈4e12 FLOPs (1B), ≈1.2e13 (3B).
- TDC22 models are 1–6 windows each (WRN-40-2 ≈ 5).
- TrojAI R2 averages ≈ 38M params per model (VGG and WRN-101 are ~60% of all weights), so ≈ 100k windows in total.

| Experiment | Compute | Where |
|---|---|---|
| M0 positive controls (self-trained small nets) | hours | 3060 |
| A0 on TDC22 (3,000 models) | 1B ≈ 1 h · **3B ≈ 3 h** | 3060 |
| A0 on TrojAI R2 (1,104) | 1B ≈ 7–8 h · **3B ≈ 20–25 h** | 3060, 1–2 nights |
| A1, 1B, 50 steps, both datasets | **~20 H100-h (~$60)** (handoff v1 said 8) | Cloud, or a subset locally |
| A1, 3B, 50 steps | **~60 H100-h (~$180)** (v1 said 25) | Cloud |
| A1, 3B, TDC22 subset (500 models) | ~35 h | 3060, if memory allows |
| B on TrojAI | ≈ A0 cost | 3060 |
| C and all baselines | CPU minutes on cached features | Local |
| Adaptive attack (~100 Theta-penalized poisoned models) | ~40 H100-h (~$120) | Cloud, conditional |

Levers for A1: a stratified subset (e.g. 10 per architecture), dropping VGG/WRN-101, refining only the top-residual windows. Log the residual at **every** refinement step in one 50-step run, which gives k ∈ {0, 5, 10, 20, 50} for the price of one. Disk: TDC22 23.7 GB zipped; budget 100+ GB for R2 until its size is known.

---

## 7. Plan, milestones and kill criteria

Thresholds are suggestions; adjust with Lucas. **Before running M1, pre-register in `notes/DECISIONS.md`:**
- Primary metric: LOAO macro-AUC, Theta minus its raw twin, with bootstrap CI.
- Secondary metrics.
- Locked test sets: TDC22 val; R2 test/holdout if labelled, otherwise a 20% split stratified by architecture.
- The configuration grid.

**M0: setup, benchmark, positive controls (≈4–5 days). No dataset downloads needed.**
- Theta env (pinned commit and revisions). Thin wrapper around `WeightSpacePipeline`. Port `refine.ipynb` into `src/douane/theta/refine.py`. Build the LAPE cache.
- Reproduce one README or notebook number, to prove the wrapper is right.
- Read the tokenizer and standardization code; record the findings in `notes/DECISIONS.md`.
- Benchmark s/window (encode+decode, refine) and peak memory for 200M/1B/3B on the 3060.
- **Positive controls on self-trained models of the TDC architectures** (MNIST net, WRN-40-2), each with a raw-weight twin:
  1. Synthetic-edit dose response on ~20 clean seeds: scale a neuron row, add a rank-1 perturbation to a layer, bump a final-layer class row, at increasing size.
  2. ~20 ±poison pairs (same init, same data order) → backdoor SNR vs clean-seed variance.
  3. Permutation test: a function-preserving neuron permutation must not move scores more than the clean-vs-poison gap.
- R² per architecture: diagnostic only.
- Tensor-name sensitivity: TDC/WRN names vs the nearest HF-common convention.
- **Gate:** for at least one model size, Theta's dose-response curve or paired SNR beats the raw twin. If not, write up the negative result and stop. (This replaces the v1 "median R² < 0.5" kill check, which measures the wrong thing.)

**M1: TDC22 (≈3 days; needs Lucas's OK for the 23.7 GB download).**
- Sandbox conversion. Parent-pair check, then group splits if needed.
- **Clean fine-tuned controls:** clean nets fine-tuned with the same losses but no poison. If a detector flags them, it's detecting procedure.
- Baselines:
  - **Exness-style per-layer moments + logistic/GBM** (the most important baseline)
  - Fields Q-test
  - CLP/UCLC
  - Huster tensor-sort logistic (hours, not days)
- Features: A0 (3B, and 1B for comparison) plus raw twins, z-scored per layer type with robust, label-free normalization.
- Protocol: **LOAO across the 4 tasks** (primary), plus within-task stratified CV. Locked val split for final numbers.
- **Go** if Theta features beat their raw twin by ≥0.05 AUC (or give a meaningful TPR@5%FPR gain) in LOAO, with the CI excluding zero. Being "competitive with Fields" is **not** enough: everything is near ceiling.

**M2: TrojAI R2 (≈1 week; size check first, download needs OK).**
- Sandbox conversion. Pretrained check. Metadata leakage probe.
- Get the torchvision parents (as safetensors) for B.
- A0, B, C plus all raw twins. Fields is the zoo-free reference; Huster is the within-architecture upper bound.
- Evaluation: **LOAO** and **leave-one-family-out** (e.g. hold out all ResNets, all DenseNets), macro-averaged; within-architecture CV for comparison.
- Report the **Instagram-filter subset** and the **Fields-miss subset** separately: that's where added value would show.
- **M2b (optional):** own HF-parent zoo (§4).

**M3: A1 (≈2–3 days).** Run on a subset first, locally if 3B refinement fits, cloud only with OK. Trajectories logged per step, including per-token convergence rate. Same evaluations as M1/M2.

**M4: robustness (conditional on signal; ≈1 week).**
- TDC22 Final Round set (if labelled).
- Fields' adaptive regularizer.
- Theta-penalized poisoning of WRN-40-2s with a 200M manifold penalty (evaluated every N steps to keep cost down).
- Evaluate against Theta-3B, raw-stat detectors and Fields **together**, and record the attacker's accuracy/ASR cost.

**Metrics everywhere:**
- ROC-AUC, cross-entropy (TrojAI's metric), **TPR at 5% and 10% FPR with bootstrap CIs**.
- TPR@1%FPR only when pooled after per-architecture calibration: 125 clean models per task means about one false positive.
- Report per architecture and macro-averaged, not just pooled.

---

## 8. Suggested repo layout

```
douane/
  pyproject.toml            # Python 3.11+, uv for env management
  HANDOFF.md                # this file
  CLAUDE.md                 # short standing rules (lift §5 and §9 into it)
  docker/sandbox/           # one Dockerfile per dataset (pinned old torch) + entrypoint for pickle → safetensors
  src/douane/
    io/                     # safetensors loaders, sidecar schema + validation, dataset indexes
    theta/                  # thin wrapper: tokenize, encode, decode, refine (ported from refine.ipynb), LAPE cache
    features/               # residuals.py, latents.py, parent_delta.py, raw_twins.py
    baselines/              # fields.py, exness_stats.py, clp.py, huster.py
    controls/               # synthetic_edits.py, paired_poison.py, permutation.py
    eval/                   # splits.py (CV, group splits, LOAO, leave-one-family-out), metrics.py (bootstrap CIs)
  scripts/                  # one script per experiment (m0_benchmark.py, m0_controls.py, m1_a0_tdc.py, ...)
  data/                     # gitignored: raw/, safetensors/, cache/
  results/                  # small JSON/CSV results + plots, committed
  notes/LOG.md              # dated log: what ran, exact command, key numbers
  notes/DECISIONS.md        # decisions and why, incl. pre-registration
  notes/PLAN_REVIEW.md      # 2026-12-09 review with sources
```

Cache format suggestion: per model, one `.npz`/parquet with:
- per-token residuals (float16; computed in fp32)
- latents and posterior variance (float16)
- the token → (tensor name, row, col, is_padding) index
- the JSON sidecar

Feature extraction must be re-runnable from cache without touching Theta.

---

## 9. Working agreements for the Claude Code session

- **Verify, don't assume:** items marked [verify] are still open. Read the source, the code or the data first.
- **Ask before:** starting paid cloud instances, downloads > 5 GB (TDC22 is 23.7 GB), or anything that unpickles untrusted files outside the sandbox.
- Every reported number gets a line in `notes/LOG.md` with the exact command and git commit that produced it.
- Commit at each milestone. Keep `results/` small and committed, `data/` ignored.
- Prefer simple, well-understood baselines and classifiers; the question is whether the signal exists, not squeezing out AUC. **No Theta result is reported without its raw-weight twin.**
- Lucas prefers concrete, actionable guidance with explicit rationale, and is comfortable with technical depth. He's a senior engineer (Java/distributed systems background, moving into ML engineering).

---

## 10. Open questions to resolve early

Resolved on 2026-12-09:
- Theta repo, HF IDs, license (MIT) and API.
- TDC22 architectures, counts, format and trojan procedure.
- R2 counts and trigger types.
- What Huster and Fields actually did.

Still open:
1. Theta: inference-time weight standardization; conv-kernel flattening; 1-D packing; does `encode` return the posterior mean? LAPE encoder identity and prompt; built-in LAPE for torchvision architectures?
2. Theta training-data snapshot date; does `theta-embeddings` list model IDs (for contamination control)?
3. Does LAPE behave sensibly with TDC (WRN/SimpleViT) and torchvision tensor names?
4. TDC22: are trojans' clean parents in the released set? Val/test label downloads? Final Round labels?
5. TrojAI R2: pretrained or not; vgg19_bn present?; download size and model-only download; test/holdout labels released?
6. Memory footprint of 1B/3B refinement on 12 GB with gradient checkpointing.
7. How well does Theta reconstruct small from-scratch CIFAR/MNIST nets? The blog doesn't report reconstruction fidelity for them.

---

## 11. First prompt to give the new session

> Read HANDOFF.md (start with §0) and notes/PLAN_REVIEW.md fully. Check which machine you're on (GPU? disk?) and confirm with me where M0 runs. Then start M0:
> - Scaffold the repo (`pyproject.toml` with uv and Python 3.12, `CLAUDE.md`, `notes/LOG.md`, `notes/DECISIONS.md`, `.gitignore` additions).
> - Install Theta from the pinned GitHub commit on the GPU machine.
> - Read its tokenizer, standardization and refine code, and summarize it in notes/DECISIONS.md (resolve open questions 1 and 6).
> - Write the thin wrapper and reproduce one published number.
> - Benchmark 200M/1B/3B on the 3060.
> - Set up the M0 positive controls on self-trained TDC-architecture models.
>
> Don't download datasets or spend money yet.
