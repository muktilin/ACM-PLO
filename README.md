# PLO: Compositional Zero-Shot Learning via Progressive Language-Based Observations (ACM MM 2025)

Official PyTorch implementation of **Compositional Zero-Shot Learning via Progressive Language-Based Observations** (ACM MM 2025).

> **Paper:** [Compositional Zero-Shot Learning via Progressive Language-Based Observations](https://dl.acm.org/doi/abs/10.1145/3746027.3755208) ([arXiv:2311.14749](https://arxiv.org/abs/2311.14749))

---

## Overview

PLO formulates Compositional Zero-Shot Learning (CZSL) as a progressive language-guided visual observation process on top of CLIP (`ViT-L/14`) with lightweight visual adapters:

- **`PLO-VLM` (`SOConditionAdapter`)**: Adaptively predicts the more salient primitive (state or object) first and injects its language representation into visual patch tokens via cross-modal residual attention before predicting the state–object composition.
- **`PLO-LLM` (`LLMSOSPAdapter`)**: Guides visual features through multi-step coarse-to-fine LLM-generated descriptive observations (`level=4`) with progressive label smoothing and probability aggregation.

---

## Repository Structure

```text
ACM-PLO/
├── clip/                     # Self-contained CLIP backbone with AdaCLIP visual adapters & custom attn mask
├── clip_modules/             # CLIP / AdaCLIP model loader
├── configs/                  # Dataset YAML configs (mit-states, ut-zappos, cgqa)
├── models/
│   ├── blocks.py             # CrossResidualAttentionBlock, Adapter, CustomTextEncoder
│   ├── plo_vlm.py            # PLO-VLM (SOConditionAdapter)
│   ├── plo_llm.py            # PLO-LLM (LLMSOSPAdapter)
│   └── ablations.py          # Observation-order ablations (State-first / Object-first)
├── assets/
│   └── prompts/              # Multi-step LLM observation prompts (Closed-World & UT-Zappos Open-World)
├── tools/                    # Dataset download, UT-Zappos organizer, feasibility & LLM feature builder
├── scripts/                  # Ready-to-run training and evaluation scripts
├── dataset.py                # CompositionDataset (MIT-States, UT-Zappos, C-GQA)
├── losses.py                 # PLO-VLM & PLO-LLM losses
├── evaluator.py              # Closed-World & Open-World CZSL evaluator (S / U / HM / AUC)
├── options.py                # Unified CLI & YAML config parser
├── train.py                  # Single-GPU and multi-GPU DDP training entry
└── eval.py                   # Closed-World and Open-World evaluation entry
```

---

## Installation

```bash
conda create -n plo python=3.9 -y
conda activate plo
pip install -r requirements.txt
```

> **Note:** The modified CLIP backbone (`AdaCLIP` and custom attention masking) is bundled directly under `./clip/`.

---

## Data Preparation

1. Download MIT-States, UT-Zappos, and C-GQA under `./data/`:
   ```bash
   bash tools/download_data.sh data
   python tools/reorganize_utzap.py --data_root data/ut-zappos
   ```
   Expected layout:
   ```text
   data/
   ├── mit-states/
   │   ├── images/
   │   ├── compositional-split-natural/
   │   └── metadata_compositional-split-natural.t7
   ├── ut-zappos/
   ├── cgqa/
   ├── feasibility_mit-states.pt
   ├── feasibility_ut-zappos.pt
   └── feasibility_cgqa.pt
   ```
2. *(Optional, for Open-World evaluation)* Generate feasibility tensors from GloVe (`data/glove.6B.300d.txt`):
   ```bash
   python tools/compute_feasibility.py --dataset mit-states --glove_path data/glove.6B.300d.txt
   python tools/compute_feasibility.py --dataset ut-zappos  --glove_path data/glove.6B.300d.txt
   python tools/compute_feasibility.py --dataset cgqa       --glove_path data/glove.6B.300d.txt
   ```
3. *(Optional, for `PLO-LLM`)* Closed-world LLM prompt files are included under `assets/prompts/`. Precomputed CLIP text features (`*-llm_prompts_ft.npy`) are extracted and cached automatically on first run, or can be pre-built with:
   ```bash
   python tools/build_llm_features.py --prompt_file assets/prompts/mit-states-llm_prompts.npy
   python tools/build_llm_features.py --prompt_file assets/prompts/ut-zappos-llm_prompts.npy
   python tools/build_llm_features.py --prompt_file assets/prompts/cgqa-llm_prompts.npy
   ```

---

## Training

### PLO-VLM
```bash
bash scripts/train_plo_vlm.sh mit-states 0
bash scripts/train_plo_vlm.sh ut-zappos  0
bash scripts/train_plo_vlm.sh cgqa       0
```

### PLO-LLM
```bash
bash scripts/train_plo_llm.sh mit-states 0
bash scripts/train_plo_llm.sh ut-zappos  0
bash scripts/train_plo_llm.sh cgqa       0
```

### Multi-GPU DDP Training
```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 train.py \
  --dataset mit-states --model PLO-VLM --use_adapter --save_path outputs/plo_vlm_mit-states
```

> **Memory Note:** On GPUs with limited VRAM (e.g., 11 GB), reduce `--train_batch_size` and increase `--gradient_accumulation_steps` proportionally to keep the same effective batch size.

---

## Checkpoints

Checkpoints for `PLO-VLM` and `PLO-LLM` on MIT-States, UT-Zappos, and C-GQA are available on [Google Drive](https://drive.google.com/drive/folders/1Rvups9hv_51Mqg1qK_GdYvUkZb1xydH4). Download and place them under `./checkpoints/`:

| Model | Dataset | Filename |
| :--- | :--- | :--- |
| `PLO-VLM` | MIT-States | `mit-states_PLO_VLM.pt` |
| `PLO-VLM` | UT-Zappos | `ut-zappos_PLO_VLM.pt` |
| `PLO-VLM` | C-GQA | `cgqa_PLO_VLM.pt` |
| `PLO-LLM` | MIT-States | `mit-states_PLO_LLM.pt` |
| `PLO-LLM` | UT-Zappos | `ut-zappos_PLO_LLM.pt` |
| `PLO-LLM` | C-GQA | `cgqa_PLO_LLM.pt` |

---

## Evaluation

### Closed-World Evaluation
```bash
bash scripts/eval.sh mit-states PLO-VLM checkpoints/mit-states_PLO_VLM.pt 0 closed
bash scripts/eval.sh ut-zappos  PLO-LLM checkpoints/ut-zappos_PLO_LLM.pt  0 closed
```

### Open-World Evaluation
```bash
bash scripts/eval.sh mit-states PLO-VLM checkpoints/mit-states_PLO_VLM.pt 0 open
bash scripts/eval.sh ut-zappos  PLO-LLM checkpoints/ut-zappos_PLO_LLM.pt  0 open
```

---

## Citation

If you find this repository helpful, please cite our paper:

```bibtex
@inproceedings{li2025compositional,
  title={Compositional zero-shot learning via progressive language-based observations},
  author={Li, Lin and Chen, Guikun and Wang, Zhen and Xiao, Jun and Chen, Long},
  booktitle={Proceedings of the 33rd ACM International Conference on Multimedia},
  pages={3827--3836},
  year={2025}
}
```

## Acknowledgements

This codebase builds upon [OpenAI CLIP](https://github.com/openai/CLIP) and [DFSP](https://github.com/Forest-art/DFSP).
