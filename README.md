# Do Image-Generated Symptom Descriptions Improve Coffee Leaf Damage Detection?

Audited code snapshot, leakage-repaired dataset split manifest, standalone held-out test evaluation suite, and verified numerical summaries accompanying the manuscript:

> **Do Image-Generated Symptom Descriptions Improve Coffee Leaf Damage Detection? Paired Training, Inference-Time Attribution, and Geometric Error Diagnosis with DEIM**  
> *Manuscript prepared for Smart Agricultural Technology (Elsevier)*

![Graphical Abstract](figures_en/Graphical_Abstract.png)

---

## Scope & Reproducibility Notice

This repository provides two cleanly separated layers:

1. **Directly Executable Standalone Evaluation (`src/test356_eval/`):** `analyze_test356_stratified_roya.py` + `eval_helpers.py` are completely self-contained and reproduce all 12-model source- and size-stratified held-out test-356 metrics (Table 6 in the manuscript) directly from the archived test prediction ZIP and `manifests/coffee_grouped_repair_v1_20261103_split_manifest.json`.
2. **Audited Training, Attribution & Gradient Source Snapshot (`src/rcma_full100/`, `src/attribution/`, `src/posctrl_and_grad/`):** Preserves the exact scripts executed on RTX 3090 (sanitized to remove local host paths). Re-running full 100-epoch training from scratch requires supplying the external upstream dependencies listed under *External Assets for Full Retraining* below (not bundled here due to size and third-party licensing).

---

## Key Empirical Findings

1. **Leakage-Repaired Benchmark (`coffee_grouped_repair_v1_20261103`)**: Audited CoffeeLeaf-CO (DECAFIA v2.0.0, 2,315 images, 12,794 boxes) across 151 original groups, merging 148 near-duplicate/crop-parent links (including 13 verified cross-split leakage pairs) into **135 disjoint source groups** (108 train / 11 val / 16 held-out test; minimum cross-split pHash Hamming distance = 8).
2. **Controlled 4-Arm x 3-Seed 100-Epoch Evaluation**: On 356 held-out test images (zero-VLM deployment feeding $\bar{t}_{\text{train}}$), pure visual `rgb` achieves **76.069 ± 0.445%** mAP50-95 vs **76.003 ± 0.191%** for `paired` (mean `-0.066 pp`; per-seed `-0.171`, `-0.633`, `+0.606 pp`; conditional 16-group bootstrap 95% CI `[-0.310, +0.265] pp`) and **75.855 ± 0.081%** for cross-group `shuffled`.
3. **Four-Layer Forward Attribution & Positive Control**: Fixed-weight four-attribute contradictory validation captions (cosine `0.5218`) shift P3 features by only **`6.16e-8` to `7.11e-8`** and flip **`0 / 2,182`** GT boxes on every seed, whereas controlled amplification (`alpha = 0.50`, `500x` query gain) induces `9.54e-3` P3 shift and `3 / 2,182` box flips (max IoU shift `0.8188`).
4. **Exact Training-Loss Backward Gradient Audit**: `rcma.query.weight` and `rcma.key.weight` gradient RMS values are **`2.61e6` to `1.45e7` times smaller** than decoder parameter-mean RMS (`1,372` to `3,039` times smaller than `rcma.delta.weight`).
5. **Domain- and Scale-Stratified Field Rust Diagnosis**: Cross-class confusion is `0.25%–0.54%` across all 12 test models; Colombian field rust (`own_field`, 269 imgs) is **71.0% small boxes** (`55.99 ± 0.58%` AP) vs Brazilian imagery (`rust_and_leaf_miner`, 87 imgs) with **58.8% large boxes** (`60.01 ± 0.75%` AP).

---

## Standalone Reproduction of Table 6 (Held-Out Test-356 Stratified Rust Analysis)

```bash
pip install numpy pycocotools
python src/test356_eval/analyze_test356_stratified_roya.py \
  --test356-zip /path/to/coffee_final_test356_results_20261126_134313.zip \
  --manifest-json manifests/coffee_grouped_repair_v1_20261103_split_manifest.json \
  --out-json results/test356/recomputed_stratified_roya.json
```

Compare `results/test356/recomputed_stratified_roya.json` against the audited reference summary in `results/test356/test356_stratified_roya_analysis.json`.

---

## External Assets Required for End-to-End 100-Epoch Retraining

To re-run the full 100-epoch training, attribution, and gradient-audit scripts under `src/rcma_full100/`, `src/attribution/`, and `src/posctrl_and_grad/`, assemble the following upstream components (not redistributed in this repository):

1. **Public CC BY 4.0 Imagery**:
   - **CoffeeLeaf-CO (DECAFIA v2.0.0)**: [https://doi.org/10.5281/zenodo.22756170](https://doi.org/10.5281/zenodo.22756170) (`source_archive_sha256 = 8d0652baeab1f1731c5ecc5dfe99387125aa84f76df92fe2175cd80f7d0225a5`)
   - **Brazilian Coffee Rust & Leaf Miner (Mendeley Data V5)**: [https://doi.org/10.17632/vfxf4trtcg.5](https://doi.org/10.17632/vfxf4trtcg.5)
   - Apply `manifests/coffee_grouped_repair_v1_20261103_split_manifest.json` (`SHA-256: dccb3f8c00dc438c6974e0cca51ad4545de8578893a91c340795d0a96e9127d6`) to reconstruct the exact 1,592 / 367 / 356 split across 135 disjoint source groups.
2. **Upstream Detector & Weights**:
   - Clone [DEIM (CVPR 2025)](https://github.com/ShihuaHuang95/DEIM) (`DEIM-D-FINE-M`) and download official MS COCO pretrained weights (`official_deim_hgnetv2_m_coco.pth`, SHA-256 prefix `2b6cd058`).
3. **Offline Caption & Embedding Caches**:
   - Generate per-image captions using `Qwen/Qwen3-VL-4B-Instruct` (pinned revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`) with the prompt documented in Supplementary Material Section S1, and encode with frozen OpenAI CLIP `ViT-B/32` into `text_bank.pt`.

---

## Licensing Scope

- **Original audit, evaluation, and orchestration code:** MIT License (`LICENSE`).
- **`src/rcma_full100/coffee_rcma20_block.py`:** Retains upstream **Ultralytics AGPL-3.0** license header; see `THIRD_PARTY_LICENSES.md`.
- **Dataset split manifest:** Derived from CC BY 4.0 source datasets; no raw imagery redistributed.
