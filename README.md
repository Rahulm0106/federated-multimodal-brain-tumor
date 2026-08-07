# Federated Multimodal Brain Tumor Classification

**Privacy-preserving brain tumor detection across CT and MRI, trained with federated learning — no patient scan ever leaves its client.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![Flower](https://img.shields.io/badge/federated%20learning-Flower-1BC5A4.svg)](https://flower.ai/)
[![PyTorch](https://img.shields.io/badge/built%20with-PyTorch-EE4C2C.svg)](https://pytorch.org/)

## Overview

Medical imaging data is sensitive and siloed — a hospital can't ship its scans to a shared training server, and no single hospital has enough data to train a robust model alone. This project simulates a realistic version of that problem: many independent clients, each holding either **CT** or **MRI** brain scans, collaboratively training a shared tumor-classification model **without any client ever exposing its raw images**. Only model weight updates are exchanged, using the [Flower](https://flower.ai/) federated learning framework.

The project was built as a graduate systems/ML project (CS 595) to explore federated learning end-to-end: non-IID data simulation, a shared transfer-learning backbone with pluggable local classifier heads, a custom aggregation strategy for two distinct imaging modalities, and a scaffold for differential-privacy training.

## Why Federated Learning

As more AI moves onto edge devices and into regulated domains like healthcare, centralizing raw data is often not an option — legally, ethically, or practically. **Federated learning (FL)** flips the usual training loop: instead of moving data to the model, the model moves to the data.

1. A central server sends the current global model to a set of clients (hospitals, devices, sites).
2. Each client trains locally on its own private data — the data never leaves the device.
3. Clients send back only their updated model weights.
4. The server aggregates those weights (e.g., a weighted average) into an improved global model.
5. Repeat for many rounds.

The result is a model that has effectively learned from everyone's data, while every party's raw data stayed exactly where it was.

## Architecture

Every client — whether it holds CT or MRI scans — runs the same two-stage local model: a shared **MobileNetV3-Small** backbone (ImageNet-pretrained) for feature extraction, feeding into a **configurable local classifier head** (an end-to-end trainable torch MLP, or a frozen-backbone scikit-learn head: Random Forest, Decision Tree, or MLP).

Because CT and MRI images come from different distributions, this project does **not** force them into one global model. Instead, a custom Flower strategy (`MultimodalFedAvg`) maintains **two independent global models** — one aggregated only from CT clients, one only from MRI clients — while still running inside a single federated learning experiment.

```mermaid
flowchart LR
    subgraph CTSITE["CT Clients — data never leaves the client"]
        direction TB
        CT1["CT Client 1<br/>private CT scans"]
        CT2["CT Client 2<br/>private CT scans"]
        CTn["⋮ CT Client N"]
    end

    subgraph MRISITE["MRI Clients — data never leaves the client"]
        direction TB
        M1["MRI Client 1<br/>private MRI scans"]
        M2["MRI Client 2<br/>private MRI scans"]
        Mn["⋮ MRI Client N"]
    end

    subgraph LOCAL["Local model (identical shape on every client)"]
        direction TB
        BB["MobileNetV3-Small backbone<br/>(ImageNet-pretrained)"] --> HD["Local classifier head<br/>torch MLP / Random Forest / Decision Tree / sklearn MLP"]
    end

    CT1 & CT2 & CTn -.trains locally, E epochs.-> LOCAL
    M1 & M2 & Mn -.trains locally, E epochs.-> LOCAL

    subgraph SERVER["Flower Server — MultimodalFedAvg strategy"]
        direction TB
        AGGCT["Weighted FedAvg<br/>(CT updates only)"] --> GCT[("Global CT model")]
        AGGMRI["Weighted FedAvg<br/>(MRI updates only)"] --> GMRI[("Global MRI model")]
    end

    LOCAL -- "weights + n_samples<br/>(no raw images)" --> AGGCT
    LOCAL -- "weights + n_samples<br/>(no raw images)" --> AGGMRI

    GCT -. "broadcast next round" .-> CTSITE
    GMRI -. "broadcast next round" .-> MRISITE
```

### One federated round

```mermaid
sequenceDiagram
    participant S as Flower Server<br/>(MultimodalFedAvg)
    participant CT as CT Client i
    participant MRI as MRI Client j

    Note over S: Round r begins
    S->>CT: global_ct_weights
    S->>MRI: global_mri_weights

    Note over CT: Local training on private CT scans<br/>(backbone + local head, E local epochs)
    Note over MRI: Local training on private MRI scans<br/>(backbone + local head, E local epochs)

    CT-->>S: updated weights, n_samples
    MRI-->>S: updated weights, n_samples

    Note over S: Weighted FedAvg, computed separately<br/>for the CT stream and the MRI stream
    S->>S: global_ct_weights' = Σ(nᵢ·wᵢ) / Σnᵢ
    S->>S: global_mri_weights' = Σ(nⱼ·wⱼ) / Σnⱼ

    S->>CT: evaluate(global_ct_weights')
    S->>MRI: evaluate(global_mri_weights')
    CT-->>S: val_accuracy
    MRI-->>S: val_accuracy
    Note over S: log round metrics, update learning-curve plot
```

## Key Features

- **Non-IID client simulation** — clients are generated with Dirichlet label-distribution skew and log-normal size variation (`src/data/simulate_clients.py`), so no two clients look alike, mirroring real cross-hospital heterogeneity.
- **Pluggable local heads** — switch between an end-to-end trainable torch MLP and frozen-backbone scikit-learn heads (Random Forest, Decision Tree, MLP) with a single config line.
- **Modality-aware aggregation** — `MultimodalFedAvg` keeps CT and MRI as two separate federated streams instead of naively averaging incompatible modalities into one model.
- **Learning-curve tracking** — every run writes round-by-round JSON metrics and a matplotlib PNG to `outputs/learning_curves/`.
- **Config-driven experiments** — model, FL, and local-head hyperparameters all live in `configs/default.yaml`.
- **Differential privacy scaffold** — `configs/dp.yaml` defines the DP budget (noise multiplier, clipping norm, target ε) for a planned per-client DP-SGD integration (see [Roadmap](#roadmap--known-limitations)).

## Project Structure

```
federated-multimodal-brain-tumor/
├── configs/
│   ├── default.yaml         # model / FL / client / data hyperparameters
│   └── dp.yaml               # differential-privacy budget (scaffold, see Roadmap)
├── docs/
│   └── index.md
├── notebooks/                 # exploratory preprocessing notebooks (CT, MRI)
├── src/
│   ├── data/                  # download, preprocess, simulate non-IID clients, visualize
│   ├── models/
│   │   ├── backbone.py        # MobileNetV3 feature extractor
│   │   ├── local_heads.py     # RandomForest / DecisionTree / sklearn MLP / torch MLP heads
│   │   ├── multimodal.py      # backbone + head wrapper (the model each client trains)
│   │   └── client.py          # Flower NumPyClient — local fit/evaluate logic
│   ├── server/
│   │   └── strategy.py        # MultimodalFedAvg — two-stream aggregation strategy
│   └── fl/
│       ├── run_fl.py          # launches the Flower simulation
│       └── evaluate_final.py  # per-client train/val/test evaluation after training
├── tests/                     # pytest unit tests for local heads + strategy
├── main.py                    # CLI entry point: clients / fl / eval / all
├── requirements.txt
└── setup.py
```

## Getting Started

### Prerequisites

- Python 3.9+
- A [Kaggle](https://www.kaggle.com/) account with an API token at `~/.kaggle/kaggle.json` (for dataset download)

### Installation

```bash
git clone <this-repo-url>
cd federated-multimodal-brain-tumor
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 1. Download the dataset

Downloads the [Brain Tumor Multimodal CT & MRI](https://www.kaggle.com/datasets/murtozalikhon/brain-tumor-multimodal-image-ct-and-mri) dataset into `data/raw/`:

```bash
python src/data/download.py
```

### 2. Simulate federated clients

Partitions the raw CT and MRI images into non-IID clients using Dirichlet sampling:

```bash
python main.py clients
```

### 3. Run the federated learning simulation

```bash
python main.py fl
```

This runs a Flower in-process simulation for `fl.rounds` rounds over `fl.num_clients` clients (split evenly between CT and MRI), and writes learning curves to `outputs/learning_curves/`.

### 4. Run everything end-to-end

```bash
python main.py all
```

### Switching the local classifier head

Edit one line in `configs/default.yaml`:

```yaml
client:
  local_classifier: torch_mlp   # torch_mlp | random_forest | mlp | decision_tree
```

`torch_mlp` trains backbone + head end-to-end with backpropagation; the scikit-learn heads (`random_forest`, `mlp`, `decision_tree`) train on frozen backbone features extracted per round.

## Running the tests

```bash
pip install pytest
pytest tests/ -v
```

## Methodology

- **Backbone**: MobileNetV3-Small pretrained on ImageNet, shared architecture (not shared weights) across the CT and MRI streams.
- **Partitioning**: Dirichlet(α) label skew + log-normal client sizes, configurable via `configs/default.yaml` (`data.dirichlet_alpha`).
- **Split**: each client's local data is split 70% train / 15% validation / 15% test.
- **Aggregation**: sample-count-weighted FedAvg, computed independently for the CT and MRI client pools each round.
- **Metric**: classification accuracy (Healthy vs. Tumor), tracked per round and averaged across sampled clients.

This README intentionally omits specific accuracy numbers — reproduce a full run with `python main.py all` and inspect `outputs/learning_curves/` for your own results rather than relying on numbers baked into documentation.

## Roadmap / Known Limitations

- **Differential privacy is scaffolded, not wired in.** `configs/dp.yaml` defines a DP budget, but no DP-SGD/clipping mechanism is currently applied in the client training loop — this is the next planned integration (e.g., via [Opacus](https://opacus.ai/)).
- **`evaluate_final.py` assumes a single saved global model**, but the current strategy trains two independent global models (CT and MRI). Final-checkpoint saving and the corresponding two-stream evaluation path are not yet implemented — use the per-round validation metrics in `outputs/learning_curves/` in the meantime.
- **Simulation, not real distributed deployment.** Clients run in-process via Flower's simulation engine on a single machine, not across physically separate devices.

## Tech Stack

Python · [Flower](https://flower.ai/) · PyTorch · torchvision · scikit-learn · pandas · matplotlib

## License

MIT — see [LICENSE](LICENSE).
