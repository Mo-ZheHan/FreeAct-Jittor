<h1 align="center">FreeAct: Demonstration-Free Robot Adaptation<br>via Action-Grounded Generated Videos</h1>

<p align="center"><strong>NeurIPS 2026</strong> · Jittor implementation</p>

<p align="center">
  Zhe-Han Mo · Jia-Ning Li · Jiaxi Song · Meng-Hao Guo · Shi-Min Hu<sup>*</sup><br>
  BNRist, Department of Computer Science and Technology, Tsinghua University<br>
  <sub><sup>*</sup>Corresponding author</sub>
</p>

<p align="center">
  <a href="https://freeact.pages.dev/FreeAct.pdf"><b>Paper PDF</b></a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2611.40406"><b>arXiv</b></a> &nbsp;·&nbsp;
  <a href="https://freeact.pages.dev/"><b>Project Page</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/Mo-ZheHan/FreeAct"><b>PyTorch Code</b></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/Mo-ZheHan/FreeAct"><b>Models</b></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/Mo-ZheHan/FreeAct-Data"><b>Data</b></a>
</p>

## Overview

FreeAct adapts a pretrained vision-language-action (VLA) policy to a new environment without target-domain expert demonstrations: a physically grounded latent action model pseudo-labels generated videos of the target tasks, and the policy is trained on them together with source-domain demonstrations.

This repository implements FreeAct inference in [Jittor](https://github.com/Jittor/jittor). It loads the released PyTorch checkpoints directly and covers policy inference and the latent action analysis with the FreeAct, UniVLA and LAPA tokenizers. Training is provided in the [PyTorch implementation](https://github.com/Mo-ZheHan/FreeAct).

## Installation

Tested on Linux with Python 3.11 and NVIDIA RTX 4090 GPUs. Dependencies are pinned in `uv.lock` and installed with [uv](https://docs.astral.sh/uv/getting-started/installation/); Jittor also needs a C++ compiler.

```bash
git clone https://github.com/Mo-ZheHan/FreeAct-Jittor.git
cd FreeAct-Jittor
uv sync --frozen
source .venv/bin/activate
cp env.sh.example env.sh
source env.sh
```

`env.sh` points Jittor to the environment's `python3.11-config`; activate the environment and source it in every new shell or batch job. The first run compiles Jittor's operators, which takes about 10 minutes.

## Quick start

```bash
hf download Mo-ZheHan/FreeAct --include 'stage3/*' --local-dir checkpoints/FreeAct
```

```python
import jittor as jt
import numpy as np
from PIL import Image

from freeact.vla.inference import load_vla_model

jt.flags.use_cuda = 1
policy = load_vla_model("checkpoints/FreeAct/stage3")
image = np.asarray(Image.open("image.png").convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 255
action = policy.select_action({"observation.images.image": image[None], "task": ["<instruction>"]})
```

The policy takes an agent-view image, oriented as in the LIBERO demonstrations of [FreeAct-Data](https://huggingface.co/datasets/Mo-ZheHan/FreeAct-Data), and an instruction, and returns the first action of the predicted chunk with shape (1, 7), in the robot base frame: end-effector translation and rotation deltas and a gripper command (1 = open, 0 = closed). The other policies in the [model zoo](https://github.com/Mo-ZheHan/FreeAct#model-zoo) are loaded the same way.

## Latent action analysis

The analysis needs the calibrated DROID splits (about 100 GB) and the latent action model:

```bash
hf download Mo-ZheHan/droid --repo-type dataset --include '*_cam/*' --local-dir data/droid
hf download Mo-ZheHan/FreeAct --include 'lam/*' --local-dir checkpoints/FreeAct
python -m freeact.analysis.extract --lam checkpoints/FreeAct/lam/lam.ckpt --name freeact
python -m freeact.analysis.linear_probe --names freeact
python -m freeact.analysis.nldr --names freeact
python -m freeact.analysis.umap_plot --names freeact
```

Extraction samples 50k training and 20k held-out frame pairs; results are saved to `outputs/analysis`. To compare with UniVLA and LAPA, extract their tokenizers too and pass all names:

```bash
hf download qwbu/univla-latent-action-model lam-stage-2.ckpt --local-dir checkpoints/univla
hf download latent-action-pretraining/LAPA-7B-openx laq_openx.pt --local-dir checkpoints/lapa
python -m freeact.analysis.extract --lam checkpoints/univla/lam-stage-2.ckpt --name univla
python -m freeact.analysis.extract --lam checkpoints/lapa/laq_openx.pt --name lapa
python -m freeact.analysis.linear_probe --names freeact univla lapa
```

### Protocol

- **Data:** the calibrated DROID splits with the episode split of stage-1 training (`val_split` 0.002, seed 42). A sample is a frame pair 1 s apart with its camera-frame 7D action; 50,000 training and 20,000 held-out pairs are drawn with seed 42.
- **Latent:** the post-quantization codebook embeddings of the pair's tokens, concatenated. Images are 224 px for FreeAct and UniVLA and 256 px for LAPA.
- **Linear probe:** ridge regression on standardized latents and actions, with the regularization chosen from 20 values in [1e-4, 1e4] by 5-fold cross-validation on the training pairs.
- **NLDR:** 5,000 held-out samples, compared pairwise. The action distance sums the mean SmoothL1 distances of translation, rotation and gripper; the latent distance is L2.
- **UMAP:** the held-out latents with 15 neighbors, minimum distance 0.1 and spread 1.0.

Linear probing results reported in the paper (train / test; R² unless noted):

| | LAPA | UniVLA | FreeAct |
|---|---:|---:|---:|
| Total | 0.104 / 0.107 | 0.096 / 0.090 | 0.794 / 0.761 |
| Translation | 0.223 / 0.226 | 0.201 / 0.189 | 0.899 / 0.878 |
| Rotation | 0.013 / 0.014 | 0.016 / 0.013 | 0.711 / 0.660 |
| Gripper | 0.022 / 0.029 | 0.019 / 0.021 | 0.727 / 0.712 |
| Normalized MSE | 0.896 / 0.990 | 0.904 / 1.008 | 0.206 / 0.264 |

## Repository structure

```text
FreeAct-Jittor/
└── freeact/
    ├── vla/            # Qwen3-VL policy, LoRA, processor and continuous action head
    ├── lam/            # latent action model with the DINOv3 backbone
    ├── tokenizers/     # FreeAct, UniVLA and LAPA latent action tokenizers
    └── analysis/       # latent action analysis: feature extraction, linear probing, NLDR, UMAP
```

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{mo2026freeact,
  title     = {FreeAct: Demonstration-Free Robot Adaptation via Action-Grounded Generated Videos},
  author    = {Mo, Zhe-Han and Li, Jia-Ning and Song, Jiaxi and Guo, Meng-Hao and Hu, Shi-Min},
  booktitle = {The Fortieth Annual Conference on Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=wNWxVVntG2}
}
```

## Acknowledgements

This implementation is built on [Jittor](https://github.com/Jittor/jittor) and follows [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [UniVLA](https://github.com/OpenDriveLab/UniVLA), [LAPA](https://github.com/LatentActionPretraining/LAPA) and [DINOv3](https://github.com/facebookresearch/dinov3). It ports code from [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft), [timm](https://github.com/huggingface/pytorch-image-models), [DINOv2](https://github.com/facebookresearch/dinov2) and [LeRobot](https://github.com/huggingface/lerobot). We thank the authors of [DROID](https://droid-dataset.github.io/) for releasing their dataset, and [OpenVLA](https://github.com/openvla/openvla) and [IPEC-COMMUNITY](https://huggingface.co/IPEC-COMMUNITY) for the processed [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) demonstrations used to train the released checkpoints.

## License

This repository is released under the [Apache-2.0 License](LICENSE); the LAPA-derived code in `freeact/tokenizers/laq` keeps its [MIT License](freeact/tokenizers/laq/LICENSE). Ported code and third-party models and data are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md); in particular, `lam.ckpt` contains DINOv3 weights under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). Checkpoints and data are released under the licenses on their Hugging Face cards.
