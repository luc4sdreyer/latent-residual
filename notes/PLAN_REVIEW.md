# Review of HANDOFF.md (Douane): claims checked against sources, risks, alternatives

Date: 2026-12-09. Reviewer: Claude Code session. Scope: everything in HANDOFF.md. Sources are listed at the end.
Status legend: **OK** = confirmed in primary source; **WRONG** = contradicted by primary source; **UNVERIFIED** = not found in a primary source (some only appeared in a model-written page summary); **PARTLY** = partly right.

---

## 0. Bottom line

1. **Neither benchmark can show what Theta adds, because both are already solved by trivial weight statistics.**
   - TDC22 detection track: the winner (Exness) used per-layer summary statistics with simple regressors and scored **99.98 AUROC** on the test set. Second and third places scored 99.96 and 99.5.
   - TrojAI Round 2: Fields' data-free, zoo-free final-layer outlier test reports **98% TPR at <4% FPR**. That is very likely the same R2 data.
   - Under the current M1 gate ("A0 competitive with Fields on some tasks"), A0 can pass just because everything is at ceiling. The gate tells us nothing.
2. **The plan lacks the key ablation.** Every Theta feature (residual max/p99, pooled latents, latent deltas) needs a twin computed on **raw weights** with the same pooling and normalization. If Theta doesn't beat its raw-weight twin, it adds nothing, even when its AUC looks good.
3. **TDC22 has a training-procedure confound the plan doesn't mention.** Trojaned networks were *fine-tuned from clean networks* with similarity losses. Clean networks were not. A detector can score well by spotting "had an extra fine-tuning phase" instead of "has a backdoor". A clean-fine-tuned control is needed.
4. **Theta-200M and 1B are much weaker than the handoff suggests.** The ResNet-50 60.4%→67.4% figure is for **Theta-3B**. With 1B it is 35.8%→52.7%. ViT-S reconstructs to **0.1% (200M) / 0.6% (1B)** top-1; only 3B gets it to 30.6% after refinement. GTSRB in TDC22 is a ViT. The 1B residual will mostly measure reconstruction failure, not anomalies.
   - Use 3B from day one. Its bf16 weights (~6 GB) fit on the 3060 for A0, and refinement probably fits too, because only activation gradients are needed.
5. **The median R² figures (0.87/0.80/0.70) and "682 negative R²" could not be confirmed** from the verbatim blog, README or model cards. The primary sources report functional accuracy.
6. **Several dataset facts are wrong:**
   - TDC22 CIFAR models are **WRN-40-2**, not ResNet-18.
   - TDC22 trojans are **not** "trained from random init".
   - The "evasive trojans" zip contains **clean** MNIST networks plus attack specs, not evasive trojans.
   - Huster et al. **did not evaluate TrojAI R2**, and their "alignment" is plain **tensor sorting**.
7. **The kill criterion is the wrong measurement.** R² says how well Theta reconstructs, not whether residuals carry backdoor signal. Replace it with a cheap positive control: a dose-response curve on synthetic weight edits and paired ±poison models.
8. **Recommended reframing:** the hypothesis worth testing is not "Theta detects backdoors". It is: *Theta features detect backdoors on architectures held out entirely (no labelled zoo), better than raw-weight statistics and Fields/CLP-style data-free tests do.* Primary endpoint: leave-one-architecture-out (LOAO) AUC and TPR@low-FPR, Theta minus raw-twin, with bootstrap CIs.

---

## 1. Fact check

| # | Handoff claim | Status | Evidence / correction | Consequence |
|---|---|---|---|---|
| T1 | Theta released Dec 8 2026 by Weight Space Labs; 200M/1B/3B | **OK** | Blog: "Release · December 8, 2026". HF IDs `weightspacelabs/theta-200M`, `-1B`, `-3B`. Code: github.com/weightspacelabs/theta. PyPI `wsl-theta`. Authors include Knyazev and Borth (St. Gallen, the SANE group). | Pin a commit hash and HF revision; the repo is one day old. |
| T2 | License: check | **OK (MIT)** | README: code under MIT. HF cards: "The checkpoint is released under the MIT License" (all three). LICENSE file itself not read. | No blocker, even for a product. |
| T3 | 50k curated HF models, ~170B tokens, mostly ≤3B; 7B–70B, quantized and duplicates excluded | **OK** | Blog: 50,000 models, 170B tokens (also "168B" elsewhere; minor). Up to about 3B params. Duplicates, quantized checkpoints, unreadable libraries and >200 GB excluded. 2,345 architecture classes. | — |
| T4 | 256-weight tokens, row by row, zero-padded, `[row,col]` position | **OK** | Blog §2.1. 1-D params are "treated like a single row"; biases and norm scales are "packed, a few tokens each". **Conv kernels and BN buffers: not stated.** | Read the tokenizer code. Conv rows of e.g. 64·3·3 = 576 pad to 768 (25% padding), so padded positions must be masked out of residual statistics. |
| T5 | Transformer AE from SANE; 2,048-token windows; 128-d latent per token; VAE | **OK** | Blog §2.3. Windows are cut in **state_dict order**. | Window boundaries depend on key order. Keep tokenization identical across models of the same architecture, or residuals aren't comparable. |
| T6 | LAPE embeds tensor name and shape with a text encoder | **PARTLY** | Confirmed in concept. The README says custom architectures need a `lape` dict covering "every floating-point, non-empty state-dict key", generated with "Theta's LAPE prompt". The encoder model isn't named. The description example uses **Qwen3-Embedding-8B** (4096-d, truncated to 512). | An 8B embedder won't fit in 12 GB at bf16. Run it once per unique (key, shape) on CPU or quantized and cache the result. "Floating-point keys" means **BN running_mean/var are tokenized**; `num_batches_tracked` (int) is not. |
| T7 | Text-description AdaLN conditioning, dropped 10% | **OK** | Blog. | Decide: unconditional, or a fixed template per architecture. Hold it constant. |
| T8 | No built-in permutation symmetry | **OK** | "we therefore let Theta learn the symmetries implicitly". | Add a permutation-invariance sanity test (§3). |
| T9 | Median R² 0.87 / 0.80 / 0.70; 682 negative with 3B | **UNVERIFIED** | Appeared only in a model-written summary of the page tail. The verbatim text, README and cards report top-1 accuracy. | Don't quote these numbers. Measure R² on our own models. |
| T10 | ResNet-50 60.4% → 67.4% after 10 steps (orig 76.3%) | **OK, but for 3B only** | 1B: 35.8→52.7. 200M: 16.2→19.9. ViT-S: 0.1/0.6/0.8→30.6 (orig 79.4). | Makes 1B a much weaker workhorse than the handoff implies. **Use 3B for A0.** |
| T11 | Latent step cost ≈4–6× / 10–15× / ~40× an Adam step | **OK** | Blog §5.4. Refinement uses Adam with lr 0.05 constant and minimizes squared weight error. | No `refine()` API exists; it lives in `refine.ipynb`. Lift it into the wrapper. |
| T12 | KL smoother, noise-tolerant | **UNVERIFIED** (numbers) | The claim exists; the figures came only from the summary. | Not load-bearing. |
| T13 | 3B training precision | (new) | 3B was trained in **fp8**. The released checkpoint precision isn't stated. | Compute residuals in fp32 after decode. Check that bf16 rounding (~0.4% relative) doesn't swamp small deltas. |
| D1 | TDC22 = MNIST/5-layer CNN, CIFAR-10/100 ResNet-18, GTSRB ViT | **WRONG (CIFAR)** | The TDC report says CIFAR uses Wide Residual Networks. The starter kit uses `WideResNet(40, n, widen_factor=2)`, i.e. **WRN-40-2, ~2.2M params**. GTSRB uses `vit_pytorch.SimpleViT` (dim 128, depth 6). Huster's paper calls these "ResNet", which is loose naming. | Compute is ~5× cheaper than budgeted. Don't import ResNet-18 assumptions. |
| D2 | 250 labelled train models per task, 50% poisoned | **OK** | Report: 3,000 detection networks split evenly across train/val/test, 4 sources and 2 attack types (patch, blended); half trojaned. That gives 250 per task per split. | **Val annotations were also released** (starter-kit README; Drive link not fetched), so up to 2,000 labelled models. Use val as a **locked test set**. |
| D3 | TDC22 all trained from random init; B not applicable | **WRONG / misleading** | Report: "Instead of training trojaned networks from scratch, we fine-tune them from the starting parameters of clean networks and regularize them with various similarity losses". Starter kit: `loss + 0.1·logit_sim + 0.05·param_sim`, applied to "All networks in the Trojan Detection and Trojan Analysis tracks". | (a) Clean and trojaned models went through **different training procedures**: a confound (§2.3). (b) If the parents are among the released clean nets, CV needs **group splits**, and B becomes possible on TDC22. Check with nearest-neighbour weight similarity. (c) The trojans are deliberately weight-space-evasive, and simple statistics still reach 99.98. |
| D4 | TDC22 detection zip 23.7 GB (zenodo 7213750) | **OK** | `detection.zip`, 23.7 GB, includes the test networks. 6894041 is 32.3 GB (train+val, all tracks). | Over the 5 GB ask-threshold: **needs Lucas's OK.** |
| D5 | Evasive trojans track, 231 MB, "Trojans designed to evade detectors" | **WRONG** | The track gave participants **clean MNIST networks** plus attack specs; participants trained the trojans. The submitted trojans don't appear to be released. | The proper free robustness set is the **Final Round**: 1,000 MNIST nets, half trojaned with the NJUST evasive method (Zenodo 7269120; label availability **unverified**). Note that winners still scored **100% AUROC** there with weight-based methods. |
| D6 | TrojAI R2: 1,104 models, 22 architectures, 50% poisoned, labels included | **OK, mostly** | 1,104 models, 50% poisoned, ground truth included. `MODEL_NAMES` lists 22 names, but the design list has **23** (adds vgg19_bn). Also 5–25 classes, 224×224 input, polygon (3–12 sides) or Instagram-filter triggers, 1, 2 or all attacked classes, trigger fraction 1–50%. Test set: 144 models (mds2-2321). Holdout: mds2-2322. | Count architectures from the data itself. The variable class count means a variable final-layer shape. Test/holdout labels: **unverified**; if released, use them as the locked test. |
| D7 | R2 fine-tuned from torchvision ImageNet weights | **UNVERIFIED** | Huster says TrojAI CV models "were initialized from standard pre-trained models (e.g., from torchvision…)", but about the rounds they used (10, 11, 13), not R2. The R2 page is silent. | Check from data: per-model `config.json` (plain JSON, safe on host), or cosine similarity of `conv1` to torchvision weights after sandboxed conversion. Both take minutes. |
| D8 | R2 format = pickled `torch.save(model)` | **UNVERIFIED for R2; OK for TDC22** | TDC starter kit: "we directly load models instead of their state dicts". R2 page only says "PyTorch format". R2 env file pins torch 1.5 / torchvision 0.6 (Python 3.7), and conflicts with itself. TDC pins torch 1.11. | Treat both as pickles. Each needs its **own pinned-old-version container** (§7). |
| D9 | R2 download size unknown | **Still unknown** | The record didn't render. Each model folder also holds example images and foreground images. | Check whether `model.pt` + `config.json` + `ground_truth.csv` can be fetched without the images. |
| P1 | Fields et al.: final-layer target-class weights are outliers | **OK** | Mean weight per class row of the final layer, then Dixon's Q test. Data-free, **no reference models**. TrojAI (174 trojaned / 502 benign; links the R2 page): **98% TPR at <4% FPR**. Instagram triggers are harder (FNR 2% at FPR 9%). GTSRB fully separable. A simple adaptive regularizer evades it at small accuracy cost. arXiv preprint only. | A **near-ceiling, zoo-free, architecture-agnostic baseline** on R2 already exists. Theta has to beat it where it fails. |
| P2 | Huster et al.: linear classifier with feature selection, standardization, reference subtraction, **alignment**; strong on TrojAI and TDC22 | **PARTLY** | Alignment is **tensor sorting**; they tried real alignment and "none of these methods reliably outperformed simple sorting". Per-architecture classifiers, needing ~50 training models each. TDC22 AUC with sorting: 0.87 MNIST / 1.0 / 1.0 / 0.90 ViT. TrojAI R10/11/14/15/16 strong; **R13 0.52**; R9 average 0.77. **No R2, no cross-architecture results.** | The Huster baseline is hours of work, not 1–2 days. R2 has ~50 models per architecture, right at Huster's minimum. |
| P3 | MLDS: simple weight analysis detects backdoors given enough examples | **PARTLY** | Toy GRU/LSTM state machines (4k–137k params), 800 models per class, accuracy 48–100% depending on the machine. No CNNs. | Weak evidence for CNN/ViT; cite it carefully. |
| C1 | Compute estimates | **Too low for TrojAI A1** | See §6. | Budget ≈2–3× higher for A1 on R2, or subsample. |

---

## 2. Critical methodological issues (ranked)

### 2.1 Ceiling effects: the chosen benchmarks can't show Theta's added value
- TDC22 detection: Exness used **per-layer summary statistics + simple regressors → 99.98 AUROC**. The report adds: "inserting trojans without leaving a large mark on network parameters may be challenging".
- TDC22 Final Round (evasive NJUST trojans): **100% AUROC**, including a deep classifier on raw parameters.
- TrojAI R2: Fields scores ~98% TPR at <4% FPR with no zoo at all.

So "A0 works on TDC22/R2" would say almost nothing about Theta. What *can* show value:
- **(a) LOAO.** Train and calibrate on some architectures, test on an unseen one, with no labelled models of the test architecture. Exness and Huster are per-architecture; Fields is zoo-free but only reads the final layer.
- **(b) The hard subset.** Models that Fields plus raw stats miss, e.g. Instagram-filter triggers in R2, or Fields' own adaptive regularizer.
- **(c) Matched-procedure controls (§2.3)**, where the shortcut features disappear.

**Change the M1 gate** to: Theta features improve on their raw-weight twin by ≥0.05 AUC (or a meaningful TPR@5%FPR gain) in LOAO, with the bootstrap CI excluding zero, on at least one dataset. Competitive with Fields is not enough.

### 2.2 Missing ablation: raw-weight twins for every Theta feature
| Theta feature | Raw-weight twin |
|---|---|
| A0/A1: per-layer max/p99 of per-token \|residual\| | Per-layer max/p99 of per-token \|w − layer-type mean token\|, or of standardized weights; Exness-style moments (mean, std, skew, kurtosis, max, quantiles, norms) |
| C: pooled 128-d latents | Pooled 256-d raw tokens, or tokens projected to 128-d by PCA fitted on the clean training fold |
| B: latent(child) − latent(parent) | Raw Δw = child − parent. Fine-tuning keeps neuron order, so **alignment is free**. Add per-layer ‖Δw‖, σ₁(ΔW), kurtosis (the LoRA-detection feature set). |

Two things make this especially important here:
- The bottleneck is only 2× (256→128 per token). The latents may be close to a smooth reparametrization of the raw tokens, in which case C ≈ raw PCA.
- With R² well below 1, most of the residual is generic reconstruction error, not anomaly.

### 2.3 TDC22 confound: training procedure, not trojan
Trojaned networks were initialized from trained clean networks, then fine-tuned with logit-similarity, parameter-similarity and specificity losses. The clean ones (as far as the sources say) were trained once from scratch. A detector can separate the classes by detecting the extra fine-tuning phase: shifted norms, a changed BN running-stats regime, or a different weight-decay equilibrium.

Mitigations:
- **Clean fine-tuned control.** Take some clean TDC-style nets (train your own MNIST/WRN-40-2; cheap on the 3060). Fine-tune them with the same losses and schedule but **no poison**. If a detector flags these as trojaned, it is detecting procedure. Do this for both raw-stat and Theta features.
- **Parent check.** For each trojaned net, find the nearest clean net by per-layer cosine similarity. Independent random inits give ≈0 similarity because of permutation, so parent-child pairs show up immediately.
  - If pairs exist: use **GroupKFold** with pairs kept together (otherwise CV leaks), and B becomes applicable on TDC22.

The same question applies to TrojAI: were poisoned models trained with different epochs or early stopping than clean ones? Run a **metadata-only leakage probe**: a classifier on `config.json` / `model_stats.json` fields such as epochs, final loss, class count and architecture. It only diagnoses leakage; it is not a detector. If metadata predicts the label, weight features can pick up the same shortcut.

### 2.4 Theta size and reconstruction quality
- The 1B reconstructs ResNet-50 to 35.8% (vs 76.3%) and ViT-S to 0.6%. The residual will mostly measure "Theta can't do this architecture", which varies a lot by architecture and drowns small, sparse backdoor deltas. That hits GTSRB-ViT and LOAO especially hard.
- 3B A0 is affordable locally: weights ~6 GB in bf16, and TDC models are 1–6 windows each (§6).
- 3B refinement is probably feasible on 12 GB too. Refinement needs gradients w.r.t. latents only (no parameter grads, no optimizer state for 3B params), and the reconstruction loss separates per window, so it runs one window at a time with activation checkpointing. **Measure it in M0** instead of assuming cloud.
- Unknown: how Theta handles tiny, from-scratch CIFAR/MNIST nets. The blog's only small-model results are optimization speed-ups for a ~15k-weight CNN, not reconstruction fidelity. Training data is HF uploads, which are mostly pretrained/fine-tuned and much larger.

### 2.5 The kill criterion measures the wrong thing
"Median R² < 0.5 → stop" is neither necessary nor sufficient. High R² with smooth reconstructions can still erase sparse anomalies. Low R² with an architecture-consistent error pattern can still leave a usable residual signal. Replace or extend it with **positive controls that need no datasets**:
1. **Synthetic-edit dose response.** Take ~20 clean models per architecture and implant known edits: scale one neuron's row by α, add a rank-1 perturbation ε·uvᵀ to one layer, or bump one class row of the final layer.
   - Sweep the magnitude and plot detection AUC vs edit size for the Theta residual **and** the raw-weight twin.
   - If Theta's curve isn't left of raw's (it needs a bigger edit to detect), stop.
   - Cost: minutes.
2. **Paired ±poison training.** Same init, same data order, same hyperparameters, with and without a BadNets patch. 20–50 pairs of the TDC MNIST net or a small CIFAR CNN on the 3060.
   - Compare residual(poisoned) − residual(clean twin) against residual differences between two clean seeds.
   - This is the backdoor signal-to-noise ratio. If it is ≲1 for the best k, A won't work on real data.
   - This is the zoo design the H-GMN paper used (clean twins).
3. **Permutation sanity check.** Apply a random function-preserving neuron permutation to a clean model. If the per-layer residual stats move by more than the clean-vs-poison gap, the residual is dominated by an arbitrary basis choice. From-scratch models have arbitrary permutations, so they would be noise.

Keep R² as a cheap diagnostic and a cost estimate, not as the gate.

### 2.6 LOAO protocol details that can leak labels or bias scores
- **Normalization leakage.** "z-score per layer type against clean models" uses labels of the held-out architecture in LOAO. Options:
  - (i) Normalize with **unlabelled robust stats** (median/MAD over all models of the held-out architecture). This is transductive, but realistic for a hub, which has many unlabelled uploads per architecture. With 50% prevalence in the benchmark, robust stats are mandatory.
  - (ii) Normalize by Theta's expected residual for that layer type, estimated from clean public models. Watch the contamination issue in §8.
  - State which one is used; never use held-out labels.
- **Max over layers grows with layer count** (extreme-value effect). ResNet-152 will look more anomalous than SqueezeNet with no backdoor in either. Use top-k mean, or calibrate the max per architecture using unlabelled models.
- **Per-arch confound in pooled AUC.** Report per-architecture AUC and macro-average; pooled AUC mixes calibration across architectures.
- **"Unsupervised" A uses clean labels** for its reference set. It is one-class, not unsupervised. Fine, but say so.

### 2.7 Statistical power and analysis flexibility
- **TPR@1%FPR on 125 clean models per task means ~1 false positive.** It is meaningless at that n. Per R2 architecture (~25 clean), even TPR@5%FPR is noise. Report TPR@5% and @10% with **bootstrap CIs**. Pool TPR@1% only across architectures after per-architecture calibration.
- **Forking paths.** Pooling (max/p99/top-k), k ∈ {0,5,10,20,50}, 200M/1B/3B, conditioning on/off, BN buffers in/out: that is 100+ configurations. **Lock a test set** (TDC22 val split; R2 test/holdout if labelled; or 20% of R2 stratified by architecture, never touched). Pre-register the primary metric (LOAO macro-AUC, Theta minus raw twin) in `notes/DECISIONS.md` **before** running M1.

---

## 3. Theta-specific technical notes for M0

- **API (from README):** `WeightSpacePipeline.from_pretrained("weightspacelabs/theta-3B")`, then `.encode(nn.Module, lape=...)` and `.decode(encoded, lape=..., description=...)`; `ThetaModel` is the core model. Input is an **`nn.Module`**, not safetensors.
  - That is fine. On the host we instantiate the architecture from source we trust (torchvision, the TDC `wrn.py`, `vit_pytorch.SimpleViT`, the TDC `MNIST_Network`) and `load_state_dict` from safetensors. No pickles involved.
  - Check whether `encode` also accepts a raw state_dict, which would be simpler.
- **Encode deterministically:** use the posterior **mean**, not a sample. Check what `encode` returns.
- **Weight standardization:** the training loss standardizes "by the batch's own statistics". Find out exactly what is standardized at inference (per tensor? per window?) and compute residuals **in that standardized space**. Otherwise layers with large-magnitude weights dominate.
- **Padding mask:** exclude zero-padded positions (row tails, packed 1-D tensors) from residual statistics.
- **BN buffers:** `running_mean/var` get tokenized (floating-point keys). Backdoors in BN nets can show up in these stats, but they also vary with data. Report with and without them, and keep window layout fixed by masking rather than dropping keys.
- **Window layout:** state_dict order sets window boundaries. TrojAI checkpoints from torchvision 0.6 may have **legacy key names**; old DenseNet checkpoints in particular differ (`norm.1` vs `norm1`). Normalize keys to the modern torchvision names in the converter, or LAPE embeddings and windows will differ.
- **Name sensitivity (keep the planned test), with a twist:** timm ResNets on HF use torchvision-style names, so torchvision naming is probably in-distribution. TDC's `WideResNet` (`block1.layer.0.conv1.weight`) and SimpleViT names are not. Test renaming to the closest HF-common convention.
- **Supply chain:** the package and repo are one day old.
  - Install from the GitHub repo at a pinned commit, or verify the PyPI `wsl-theta` project links back to `weightspacelabs/theta` before `pip install`.
  - Confirm the HF checkpoints are safetensors and need no `trust_remote_code`.
  - Pin `revision=` hashes.
- **Refinement code:** only in `refine.ipynb`. Port it into `src/douane/theta/refine.py`, log the per-token residual at every step, and test that the wrapper reproduces the notebook's number on their example.

---

## 4. Detector-by-detector critique

**A: residual anomaly.**
- The intuition ("off-manifold edits are what Theta can't reproduce") fits *edits* best. It fits TDC22 trojans (fine-tuned from clean nets) only partly. It fits TrojAI R2 least: poisoned and clean children are both fine-tunes of the same parent, and the poison is part of the fine-tuning data, not a separate edit.
- With R² ~0.7–0.85, the residual noise floor is large compared with a sparse backdoor delta. §2.5 tests this directly.
- **Refinement cuts both ways.** It lowers the clean noise floor, but with 262k latent numbers per 524k-weight window it can also absorb the anomaly. The informative quantity may be the **convergence rate per token** (tokens that resist refinement), not the residual at fixed k. Log both; per-step logging already gives this.
- Add the VAE's own **per-token KL / posterior-variance** as a free anomaly feature, i.e. ELBO-style scoring rather than residual only.

**B: delta from parent.**
- On R2 (if it is fine-tuned), raw Δw needs no alignment and is the natural strong baseline. Huster: "In most of the TrojAI rounds, all models of a particular architecture are fine tuned from a common reference model."
- The new final layer (5–25 classes vs ImageNet's 1000) has no parent counterpart, and Fields covers that layer anyway.
- Theta-latent deltas ≈ J·Δw for small fine-tunes. Theta adds value only if its Jacobian down-weights benign fine-tune directions; test against the raw-Δw twin.
- On a real hub the claimed parent can be wrong or adversarial. An attacker can claim a parent that makes the delta look benign. Note this in the threat model.

**C: supervised probe on latents.**
- With ~1–2k labelled models and 22 architectures, only very low-capacity probes are viable. Fine; the plan says so.
- Mean pooling of latents per layer will dilute a few-neuron signal, the same problem as A. Use max and top-k pooling over per-token latent *deviations from the layer-type median*, not raw latents.
- The prior "A > C on latents alone" is reasonable.

**Extra option, one-class learning on Theta latents** (Deep-SVDD / Mahalanobis on clean models only, OCGEC-style). It matches the hub reality of many clean models and almost no labelled backdoors, and it is the cleanest test of the "learned normal-weights manifold" claim.

---

## 5. Missing baselines and related work

Add all of these to M1/M2. Each takes hours, not days.

| Baseline | Data-free? | Needs labelled zoo? | Cross-arch? | Why include |
|---|---|---|---|---|
| **Fields Q-test** (final layer) | yes | no | yes | Already planned; near-ceiling on R2. |
| **Exness-style per-layer moments** + logistic/GBM | yes | yes (or one-class) | with layer-type normalization | **99.98 AUROC TDC22 winner.** The most important baseline. |
| **CLP / UCLC** (Zheng et al., ECCV 2022): per-channel upper-bound Lipschitz constant computed from weights alone | yes | no | conv nets | A data-free, zoo-free channel-level outlier score; a direct competitor to "A". |
| **Huster** (tensor sorting + L2 logistic, per architecture) | yes | yes, ~50/arch | no | Upper bound for within-architecture; can't do LOAO. |
| **Raw Δw spectral stats** (σ₁, Frobenius, kurtosis, entropy; cf. LoRA backdoor detection, arXiv 2602.15195, AUC 1.0 per family with 400+100 calibration adapters) | yes | yes | no | Twin for B. |
| **Metadata-only probe** | — | — | — | Leakage diagnostic (§2.3). |

Learned weight-space detectors (context and competitors, not needed in M1):
- **Hierarchical Graph Metanetworks** (arXiv 2611.34726, Nov 2026). Permutation-equivariant. Reports ~1.0 AUROC on a ResNet-18 BadNets/Blended zoo with clean twins. That number came via the summary, not verified. Single architecture.
- **OCGEC** (arXiv 2312.01585). One-class graph autoencoder + Deep SVDD on benign zoos. AUC ~86–100 per setting; includes an adaptive-attack eval (AUC ~75–96). Per architecture, tiny models.
- Query-based detectors (MNTD, ULP, Neural Cleanse, ABS, K-Arm) need queries and sometimes data, so they fall outside the "weights only" scope. Worth one sentence in the write-up: the TDC winners combined trigger inversion and weight statistics.

**None of the above shows backdoor detection that transfers across architectures with no zoo**, except Fields (final layer only) and CLP (conv only). That gap is Douane's real niche. Frame the project around it.

---

## 6. Compute and budget re-estimate

Assumptions (order of magnitude; replace with M0 measurements):
- Encode + decode ≈ 2 × params × tokens FLOPs.
- Refinement step ≈ decoder forward + activation-only backward ≈ the same cost.
- Effective throughput ~15 TFLOPS on the 3060 (bf16) and ~300 TFLOPS on an H100.
- Per 2,048-token window: ≈4e12 FLOPs (1B), ≈1.2e13 (3B).

Model sizes:
- **TDC22:** WRN-40-2 ≈ 2.2M params (≈5 windows); MNIST net ≈ 0.23M (1 window); SimpleViT ≈ 1–4M (1–8 windows, depending on `dim_head`).
- **TrojAI R2:** mean ≈ 38M params per model across the 22 named architectures (heads removed). VGG and WRN-101 alone are ~60% of all weights. ≈ 100k windows in total, including padding.

| Job | Handoff | Re-estimate |
|---|---|---|
| A0 TDC22, all 3,000 labelled+test models | 1k models, 1B, ~2 h | **1B ≈ 1 h; 3B ≈ 3 h** on the 3060 |
| A0 R2 (1,104) | 1B ~6 h | **1B ≈ 7–8 h; 3B ≈ 20–25 h** on the 3060 (2 nights) |
| A1, 50 steps, 1B, both datasets | ~8 H100-h | **~20 H100-h (~$60)**; R2 dominates |
| A1, 50 steps, 3B | ~25 H100-h | **~60 H100-h (~$180)** |

Cheap levers:
- Run A1 on a stratified subset (e.g. 10 models per architecture ≈ 220 models; ~5× cheaper).
- Drop VGG/WRN-101 from A1.
- Refine only the last N layers plus the top-residual windows.
- Run 3B A1 locally overnight on TDC22 if the M0 memory check passes. TDC models are small: ≈ 5 s/step × 50 steps ≈ 4 min per model, so a 500-model subset is ≈ 35 h.

Disk: TDC22 detection 23.7 GB zipped, plus safetensors copies (small). R2 is unknown; budget 100+ GB until verified.

---

## 7. Security review of the sandbox

The plan is sound in principle; add the following.
- **Container flags:** `--network none --read-only --cap-drop ALL --security-opt no-new-privileges --pids-limit 256 --memory 8g`, `--user` non-root, `tmpfs /tmp`, dataset mounted `:ro`, a single output mount, **no GPU** (not needed for conversion).
- **Two images with pinned old stacks:**
  - TDC22: torch 1.11 + the starter kit's `wrn.py` + a 2022 `vit_pytorch` version whose `SimpleViT` attribute names match the pickles.
  - R2: Python 3.7, torch 1.5–1.7, torchvision 0.6. The env file conflicts with itself; try torch 1.5/tv 0.6 first.
  - Build the images with network access, then run them **without** it.
- **Converter output is untrusted data too.**
  - Write safetensors with `safetensors.torch.save_file` inside the container.
  - On the host, validate the sidecar JSON against a strict schema and size limits.
  - Check that tensor names and shapes match the expected architecture, so a malicious pickle can't smuggle an unexpected structure into the pipeline.
- **Defense in depth:** run `picklescan`/`fickling` and log the results, but never treat them as a gate. They can be bypassed.
- **torchvision ImageNet parents** (`.pth` from download.pytorch.org) are zip-pickles too. Prefer safetensors copies from the HF hub (e.g. timm, verified to match torchvision weights). Otherwise load with `torch.load(weights_only=True)` in the sandbox.
- **Theta itself:** see the supply-chain notes in §3.
- **Plain files:** R2 `config.json`, `ground_truth.csv` and the CSVs are safe to read on the host. The PNG examples aren't needed.

---

## 8. Threat model, external validity, adaptive attacker

- **Base rates.** On a hub with prevalence ~1e-4, 90% TPR at 1% FPR gives ≈1% precision. The product-relevant operating point is ≤0.1% FPR, which needs **thousands of clean models** to estimate.
  - Idea: estimate FPR on public HF fine-tunes of the same architectures.
  - Catch: anything in Theta's 50k training set will reconstruct *too well* and understate FPR. Use only models uploaded **after Theta's data snapshot** (date not stated; ask Weight Space Labs or use post-Dec-2026 uploads), or check membership against the `theta-embeddings` dataset if it lists model IDs.
- **Distribution gap.** TDC/R2 are small vision classifiers with patch/filter triggers. The hub threat is fine-tuned HF models, increasingly LLMs.
  - **Better middle ground** for Theta specifically: an **own controlled HF-parent zoo**. Fine-tune a small HF vision model (e.g. timm ResNet-18/50 or a small ViT) on a small dataset, clean vs BadNets/blended, matched hyperparameters, paired seeds.
  - This is in Theta's naming and size distribution, has a known parent for B, has no procedure confound by design, and costs ~10–20 min per model on the 3060.
  - Later: the TrojAI NLP rounds (R9/R15, HF transformers with published Huster numbers) are the realistic step up.
- **Adaptive attacker.**
  - Fields is evaded by a one-line regularizer, and the TDC "parameter-similarity" evasion was still beaten by statistics. Both suggest weight-space evasion is easy to *target* at one detector and hard against *all* of them.
  - Evaluate the Theta-penalized attack against Theta-3B (attacker used 200M), raw-stat detectors and Fields **together**. The defensible claim is "Theta raises attack cost as part of an ensemble", not "Theta catches adaptive attacks".
  - Measure the attacker's accuracy and ASR cost, as Fields did.

---

## 9. Revised milestones

**M0: setup and positive controls (≈4–5 days).** Must be done before downloading datasets.
1. Theta env (pinned), wrapper, `refine.py` ported, LAPE cache. Reproduce one README/notebook number.
2. Benchmark 200M/1B/3B: s/window for encode+decode and refine, peak memory; does 3B refine fit on 12 GB?
3. **Positive controls on self-trained models** (no downloads):
   - TDC-architecture MNIST net and WRN-40-2: ~20 clean seeds plus synthetic-edit dose response.
   - 20 ±poison pairs.
   - Permutation test.
   - Each with a raw-weight twin.
4. R² per architecture as a diagnostic.
5. **Gate:** Theta's dose-response curve or paired SNR beats the raw twin for at least one model size → continue. Otherwise write up the negative result (still a useful finding) and stop.

**M1: TDC22 (≈3 days; needs OK for the 23.7 GB download).**
- Convert in the sandbox.
- Parent-pair check → group splits.
- Clean fine-tuned controls.
- Baselines: Exness moments, Fields, CLP, Huster-sort.
- A0 (3B) and raw twins.
- Primary analysis: **LOAO across the 4 tasks**, plus within-task CV. Locked test = val split.
- Gate: as in §2.1.

**M2: TrojAI R2 (≈1 week).**
- Size check, then download (needs OK).
- Pretrained check, metadata leakage probe.
- A0/B/C plus all twins, LOAO and leave-one-family-out (macro-averaged), Fields as the zoo-free reference.
- Report the Instagram-trigger and Fields-miss subsets separately.

**M3: A1 (subset first, local if it fits, cloud only with OK).**

**M4: robustness.** TDC Final Round set (if labelled), Fields-adaptive regularizer, Theta-penalized attack, all evaluated against the ensemble.

**Optional M2b:** own HF-parent zoo (§8). Arguably more informative for the product question than R2.

---

## 10. Open questions after this review

1. Exact inference-time weight standardization in Theta; conv-kernel flattening; does `encode` return the posterior mean? (Read code.)
2. LAPE text encoder identity and prompt; built-in LAPE for torchvision architectures?
3. Theta training-data snapshot date and whether `theta-embeddings` lists model IDs (contamination control).
4. TDC22: are trojaned nets' clean parents in the released set? Are val (and test) labels downloadable? Final Round labels?
5. R2: pretrained or not (config.json); vgg19_bn present?; download size; test/holdout labels released?
6. Does 3B refinement fit in 12 GB with checkpointing?

## Decisions for Lucas
- Approve the 23.7 GB TDC22 download (M1), and later the R2 download once its size is known.
- Agree to the reframed primary endpoint (LOAO, Theta minus raw twin) and the M0 positive-control gate, which replaces the R² kill check.
- Whether to add the self-built HF-parent zoo (M2b).

---

## Sources
- Theta blog: https://weightspacelabs.ai/theta/ · code: https://github.com/weightspacelabs/theta · weights: https://huggingface.co/weightspacelabs/theta-3B (also -1B, -200M)
- TDC report (Mazeika et al., PMLR 220, 2022): https://proceedings.mlr.press/v220/mazeika23a.html · starter kit: https://github.com/mmazeika/tdc-starter-kit
- Zenodo: https://zenodo.org/record/7213750 · https://zenodo.org/record/6894041 · https://zenodo.org/record/7213753
- TrojAI R2: https://pages.nist.gov/trojai/docs/image-classification-aug2020.html · https://data.nist.gov/od/id/mds2-2285 · test https://data.nist.gov/od/id/mds2-2321 · holdout https://data.nist.gov/od/id/mds2-2322
- Fields et al.: https://arxiv.org/abs/2109.02836 · Huster et al.: https://arxiv.org/abs/2411.03445 · MLDS: https://arxiv.org/abs/2104.10555
- CLP: https://arxiv.org/abs/2208.03111 · LoRA backdoor detection: https://arxiv.org/abs/2602.15195 · H-GMN: https://arxiv.org/abs/2611.34726 · OCGEC: https://arxiv.org/abs/2312.01585
