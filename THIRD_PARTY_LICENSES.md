# Third-Party Licenses and Attribution

This repository contains original audit/evaluation code alongside one adapted architectural module and references to external open-source codebases and CC BY 4.0 datasets. Each component retains its respective license:

1. **Author-Original Code (`src/attribution/`, `src/posctrl_and_grad/`, `src/test356_eval/`, and training/audit orchestration scripts in `src/rcma_full100/` except `coffee_rcma20_block.py`)**:
   - Licensed under the **MIT License** (see `LICENSE`).

2. **Adapted RCMA Module (`src/rcma_full100/coffee_rcma20_block.py`)**:
   - Retains the header `# Ultralytics AGPL-3.0 License - https://ultralytics.com/license` inherited from the Ultralytics-style module convention used in the TRP-Net (Zeng et al., *Plants* 2026) adaptation, together with an explicit modification notice dated 2026-11.
   - **License Scope & Full Text:** `src/rcma_full100/coffee_rcma20_block.py` is governed by **GNU AGPL-3.0** (not the root MIT license). The complete verbatim text of GNU AGPL-3.0 is bundled in [`LICENSES/AGPL-3.0.txt`](LICENSES/AGPL-3.0.txt). Any downstream redistribution or network service incorporating this file must comply with GNU AGPL-3.0 obligations.

3. **Dataset Manifest (`manifests/coffee_grouped_repair_v1_20261103_split_manifest.json`) and Source Imagery**:
   - Derived from **DECAFIA CoffeeLeaf-CO v2.0.0** ([https://doi.org/10.5281/zenodo.22756170](https://doi.org/10.5281/zenodo.22756170)) and **Brito Silva et al. Brazilian Coffee Rust & Leaf Miner V5** ([https://doi.org/10.17632/vfxf4trtcg.5](https://doi.org/10.17632/vfxf4trtcg.5)), both published under **CC BY 4.0**. No raw images are redistributed in this repository.

4. **Upstream External Models / Codebases (Not Bundled Here)**:
   - **DEIM** (Huang et al., CVPR 2025): [https://github.com/ShihuaHuang95/DEIM](https://github.com/ShihuaHuang95/DEIM) — Apache-2.0.
   - **OpenAI CLIP ViT-B/32** (Radford et al., ICML 2021) — MIT.
   - **Qwen3-VL-4B-Instruct** (Bai et al., 2025) — Apache-2.0.
