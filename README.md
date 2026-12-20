<p align="center">
  <img src="docs/assets/logo.png" alt="SnapTTA logo" width="480">
</p>

<p align="center">
  <img alt="arXiv Paper" src="https://img.shields.io/badge/arXiv-Paper-red">
  <img alt="Documentation in progress" src="https://img.shields.io/badge/Documentation-In%20progress-blueviolet">
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-brightgreen"></a>
</p>

# SnapTTA: Building Vision-Language Test-time Adaptation Models Brick by Brick

**SnapTTA is a modular Python library for building, reproducing, and extending vision-language test-time adaptation (TTA) methods.**

## Overview

**SnapTTA** provides ready-to-use vision-language test-time adaptation methods and reusable APIs for building your own TTA method. Its `TTAPipeline` composes six composable and loosely coupled components: **Backbone, Predictor, Adapter, Inference, Protocol, and State**. Swap individual components for ablations or fast prototyping of a new TTA pipeline.

![SnapTTA pipeline architecture](docs/assets/snaptta-overview.png)

## Key Features

- **Decoupled TTA Components.** Each fundamental component is responsible for a distinct building block of VLM TTA and can be customized independently.
- **Composable and Reusable APIs.** Common TTA procedures are encapsulated in reusable APIs, enabling users to customize and stack different techniques brick by brick, including multi-stage adaptation.
- **Comprehensive Built-in TTA Techniques.** SnapTTA provides ready-to-use implementations spanning established TTA approaches and recent VLM-specific techniques, including OT-based methods.

## Installation

SnapTTA requires Python 3.10 or later and PyTorch 2.2 or later. Install the `SnapTTA` distribution from GitHub and import it as `snaptta` in Python.

```bash
git clone https://github.com/yq-leo/SnapTTA.git snaptta
cd snaptta
python -m pip install -e .
```

## Quick Start

Each built-in method is a class derived from `TTAPipeline`, exposing a common interface. For example, applying TENT to CLIP with ViT-B/16 requires only a few lines:

Save an image as `example.jpg` in your working directory, or replace that path below with the path to your own image. The first run downloads the pretrained CLIP weights and requires internet access.

```python
import torch
from PIL import Image
from snaptta.backbone import OpenCLIPBackbone
from snaptta.methods import TENT

device = "cuda" if torch.cuda.is_available() else "cpu"

backbone = OpenCLIPBackbone(arch="ViT-B-16", pretrained="openai")
tent = TENT(backbone=backbone, mode="online").to(device)

images = [Image.open("example.jpg").convert("RGB")]
class_names = ["dog", "cat"]

predictions = tent(images, class_names)
print([class_names[i] for i in predictions.tolist()])
```

The pipeline accepts a single raw PIL image or a batch of images and returns predicted class indices of shape `[batch_size]`. The OpenCLIP backbone handles image preprocessing and text tokenization internally.

For online adaptation, reuse the same pipeline over successive batches:

```python
for images in batches:
    predictions = tent(images, class_names)
```

Keep the class names and their order fixed within a stream. Online mode retains adaptation across batches; episodic mode resets adaptation between batches.

## Library Architecture

SnapTTA organizes the six fundamental components into computation and resource/control planes. The top-level `TTAPipeline` coordinates these components and executes the adaptation and prediction workflow.

| Component | Responsibility | Reusable APIs |
| :--- | :--- | :--- |
| **Predictor** | Generate features and predictive distributions for adaptation. | `VisualEncoding`, `Augmentation`, `TextualEncoding`, `Prompting`, `Alignment`, `Selection` |
| **Adapter** | Compute adaptation objectives and update selected parameters. | `Objective`, `Target`, optimizer configuration, update operations |
| **Inference** | Generate final predictions, reusing encoding and alignment APIs. | `VisualEncoding`, `TextualEncoding`, `Alignment`, `ViewReduction` |
| **Backbone** | Provide pretrained VLM encoders, preprocessing, tokenization, and logit scale. | `Backbone`, `OpenCLIPBackbone` |
| **State** | Manage shared adaptation resources, batch data, and snapshots. | `State` |
| **Protocol** | Control adaptation steps and retention across batches. | `Protocol` |

The first three components form the computation plane. Backbone, State, and Protocol provide the shared resources and execution control.

### Public imports

The package root exposes `TTAPipeline` and the six fundamental components. Import secondary APIs and concrete implementations from their corresponding subpackages.

| Import from | Public APIs |
| :--- | :--- |
| `snaptta` | `TTAPipeline`, `Backbone`, `Predictor`, `Adapter`, `Inference`, `Protocol`, `State` |
| `snaptta.backbone` | Concrete backbones such as `OpenCLIPBackbone` |
| `snaptta.predictor` | `VisualEncoding`, `Augmentation`, `TextualEncoding`, `Prompting`, `Alignment`, `Selection` |
| `snaptta.adapter` | `Objective`, `Target`, `SAM`, and SAM update functions |
| `snaptta.inference` | `ViewReduction` |
| `snaptta.methods` | Built-in methods and variants, including `TENT`, `WATTOtsu`, and `WATTUniEnt` |


## Build Your Own TTA Method

### Single-stage adaptation

Rather than reimplementing an entire TTA pipeline, define only the building blocks that are specific to your method and reuse the remaining APIs. For example, the following TENT-style pipeline minimizes prediction entropy by adapting the LayerNorm parameters in CLIP's visual encoder.

```python
import torch
from snaptta import Adapter, Inference, Predictor, Protocol, TTAPipeline
from snaptta.adapter import Objective, Target
from snaptta.backbone import OpenCLIPBackbone
from snaptta.predictor import Prompting, TextualEncoding

class EntropyObjective(Objective):
    def forward(self, vis_feat, text_feat, probs, state=None):
        p = probs.float()
        return -(p * p.clamp_min(1e-8).log()).sum(dim=2).mean()

textual_encoding = TextualEncoding(Prompting("a photo of a {}."))

pipeline = TTAPipeline(
    backbone=OpenCLIPBackbone(arch="ViT-B-16", pretrained="openai"),
    predictor=Predictor(textual_encoding=textual_encoding),
    adapter=Adapter(
        objective=EntropyObjective(),
        target=Target("visual_encoder", "layer_norm"),
        optimizer=torch.optim.AdamW,
        optimizer_kwargs={"lr": 1e-3},
    ),
    inference=Inference(textual_encoding=textual_encoding),
    protocol=Protocol(num_steps=1, mode="online"),
).to(device)

predictions = pipeline(images, class_names)
```

This example illustrates component-level composition, rather than reproducing the exact optimizer and prediction timing of the built-in `TENT` implementation.

### Multi-stage adaptation

Adaptation strategies often require multiple stages with different predictor or adapter configurations. SnapTTA supports multi-stage composition by accepting lists (including nested lists) of compatible components and applying NumPy-style broadcasting to resolve the stages.

![Sequential multi-stage adaptation](docs/assets/snaptta-multi-stage.png)

For example, two visual encoding configurations and two objectives can be paired to form two successive stages. Nested configurations also allow multiple predictors to be combined with multiple adaptation objectives through broadcasting.

![Broadcasting predictor and adapter configurations across stages](docs/assets/snaptta-broadcast.png)

Stages are executed sequentially in row-major order, sharing the backbone, state, and protocol. Each stage builds upon the adapted model and shared state from preceding stages, followed by the final inference step.


The following two-stage example reuses the imports, `EntropyObjective`, and inputs from the single-stage example. Stage 1 minimizes Shannon entropy with a standard prompt. Stage 2 uses a noise-aware prompt and hard pseudo-label cross-entropy. Final inference uses the standard prompt after both stages.

```python
def pseudo_label_cross_entropy(vis_feat, text_feat, probs, state=None):
    p = probs.float().movedim(2, 1)
    labels = p.detach().argmax(dim=1)
    return torch.nn.functional.nll_loss(p.clamp_min(1e-8).log(), labels)


multi_stage = TTAPipeline(
    backbone=OpenCLIPBackbone(arch="ViT-B-16", pretrained="openai"),
    predictor=Predictor(
        textual_encoding=[
            TextualEncoding(Prompting("a photo of a {}.")),
            TextualEncoding(Prompting("a noisy photo of a {}.")),
        ],
    ),
    adapter=Adapter(
        objective=[EntropyObjective(), pseudo_label_cross_entropy],
        target=Target("visual_encoder", "layer_norm"),
        optimizer=torch.optim.AdamW,
        optimizer_kwargs={"lr": 1e-3},
    ),
    inference=Inference(
        textual_encoding=TextualEncoding(Prompting("a photo of a {}.")),
    ),
    protocol=Protocol(num_steps=1, mode="online"),
).to(device)

predictions = multi_stage(images, class_names)
```

## Supported Methods

The current implementation exposes 22 primary method classes (including the source-only baseline) and two additional WATT variants. All are accessible through `snaptta.methods` and can be used through the same pipeline interface.

| Method | Implementation | Method | Implementation |
| :--- | :--- | :--- | :--- |
| Source (zero-shot CLIP) | [`Source`](snaptta/methods/source.py) | UniEnt | [`UniEnt`](snaptta/methods/unient.py) |
| TENT | [`TENT`](snaptta/methods/tent.py) | SoTTA | [`SoTTA`](snaptta/methods/sotta.py) |
| ETA | [`ETA`](snaptta/methods/eta.py) | STAMP | [`STAMP`](snaptta/methods/stamp.py) |
| SAR | [`SAR`](snaptta/methods/sar.py) | RoTTA | [`RoTTA`](snaptta/methods/rotta.py) |
| CALIP | [`CALIP`](snaptta/methods/calip.py) | AdaContrast | [`AdaContrast`](snaptta/methods/adacontrast.py) |
| LAME | [`LAME`](snaptta/methods/lame.py) | WATT | [`WATT`](snaptta/methods/watt.py) |
| ZERO | [`ZERO`](snaptta/methods/zero.py) | MINT | [`MINT`](snaptta/methods/mint.py) |
| TDA | [`TDA`](snaptta/methods/tda.py) | BATCLIP | [`BATCLIP`](snaptta/methods/batclip.py) |
| CLIPArTT | [`CLIPArTT`](snaptta/methods/clipartt.py) | SubTTA | [`SubTTA`](snaptta/methods/subtta.py) |
| CLIPTTA | [`CLIPTTA`](snaptta/methods/cliptta.py) | SAT | [`SAT`](snaptta/methods/sat.py) |
| OSTTA | [`OSTTA`](snaptta/methods/ostta.py) | ORIGIN | [`ORIGIN`](snaptta/methods/origin.py) |

Additional WATT variants: [`WATTOtsu` and `WATTUniEnt`](snaptta/methods/watt_extensions.py).

For `ETA`, `SAR`, `MINT`, and `SubTTA`, supply `num_classes=len(class_names)` when constructing the method. MINT and SubTTA infer the embedding dimension from the backbone or accept an explicit `embedding_dim`.

## Documentation

**In progress.**

## Citation

Citation details will be updated once available.

## Attribution

| Method | Citation |
| :--- | :--- |
| Source | [OpenAI CLIP](https://github.com/openai/CLIP) |
| TENT | [DequanWang/tent](https://github.com/DequanWang/tent) |
| ETA | [EATA](https://github.com/mr-eggplant/EATA) |
| SAR | [mr-eggplant/SAR](https://github.com/mr-eggplant/SAR) |
| CALIP | [ZiyuGuo99/CALIP](https://github.com/ZiyuGuo99/CALIP) |
| LAME | [fiveai/LAME](https://github.com/fiveai/LAME) |
| ZERO | [FarinaMatteo/zero](https://github.com/FarinaMatteo/zero) |
| TDA | [kdiAAA/TDA](https://github.com/kdiAAA/TDA) |
| CLIPArTT | [dosowiechi/CLIPArTT](https://github.com/dosowiechi/CLIPArTT) |
| CLIPTTA | [MarcLafon/cliptta](https://github.com/MarcLafon/cliptta) |
| UniEnt | [gaozhengqing/UniEnt](https://github.com/gaozhengqing/UniEnt) |
| SoTTA | [taeckyung/SoTTA](https://github.com/taeckyung/SoTTA) |
| STAMP | [yuyongcan/STAMP](https://github.com/yuyongcan/STAMP) |
| RoTTA | [BIT-DA/RoTTA](https://github.com/BIT-DA/RoTTA) |
| AdaContrast | [DianCh/AdaContrast](https://github.com/DianCh/AdaContrast) |
| WATT | [Mehrdad-Noori/WATT](https://github.com/Mehrdad-Noori/WATT) |
| WATTOtsu | [CLIPTTA](https://github.com/MarcLafon/cliptta) (original WATT-Otsu extension) |
| WATTUniEnt | [CLIPTTA](https://github.com/MarcLafon/cliptta) (original WATT-UniEnt extension) |
| MINT | [baowenxuan/Mint](https://github.com/baowenxuan/Mint) |
| BATCLIP | [sarthaxxxxx/BATCLIP](https://github.com/sarthaxxxxx/BATCLIP) |
| SubTTA | [zhichenz98/SubTTA_EMNLP26](https://github.com/zhichenz98/SubTTA_EMNLP26) |
| SAT | [shambhavicodes/Semantic-Anchor-Transport](https://github.com/shambhavicodes/Semantic-Anchor-Transport) |
