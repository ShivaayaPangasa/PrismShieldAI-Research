# PrismShieldAI

### Contrastive Audio-Visual Representation Learning with Adaptive Evidence Fusion for Deepfake Detection

PrismShieldAI is a multimodal deepfake-detection research framework using EfficientNet-B0 and Wav2Vec2.

It combines bidirectional embedding-level interaction, symmetric contrastive representation learning, Adaptive Evidence Reasoning (AER), and an auxiliary prediction-correctness head.

![PrismShieldAI architecture](app/pipeline.png)

## Architecture

- Visual encoder: EfficientNet-B0
- Audio encoder: Wav2Vec2
- Modality embeddings: 256 dimensions
- Cross-modal interaction: bidirectional embedding-level conditioning
- Representation learning: symmetric contrastive objective
- Evidence fusion: Adaptive Evidence Reasoning
- Prediction: Fake/Real classification

The interaction operates on one global token per modality. It does not perform fine-grained temporal synchronization.

## Dataset

Evaluation used a processed subset of FakeAVCeleb v1.2.

| Partition | Pair instances |
|---|---:|
| Training | 5,497 |
| Validation | 923 |
| Test | 1,025 |
| Total | 7,445 |

The subset represents 1,012 source videos. Partition separation was audited using identity identifiers parsed from source paths and filenames. This is not independent biometric identity verification.

The original dataset and processed media are not included. Users must obtain the data under its applicable terms.

## Reported test results

| Metric | Result |
|---|---:|
| Accuracy | 98.05% |
| Balanced accuracy | 98.18% |
| Macro-F1 | 98.04% |
| ROC-AUC (Real-positive) | 98.56% |
| AP (Real-positive) | 94.67% |
| AP (Fake-positive) | 99.33% |
| MCC | 0.9616 |

These results apply to the reported processed FakeAVCeleb evaluation protocol. They do not establish generalisation to external datasets or unseen generators.

## Component comparison

The feature-level comparison uses frozen encoders from the selected multimodal checkpoint. It is not a set of six independently trained end-to-end models. The results do not demonstrate consistent incremental gains from every added component.

## Repository structure

- app: Streamlit research interface
- audio: audio processing utilities
- configs: project configuration
- datasets: dataset loading code
- inference: prediction and preprocessing
- losses: training objectives
- models: encoders, interaction, contrastive projection and AER
- training: dataset preparation and training
- utils: supporting utilities
- research_paper/scripts: evaluation and ablation scripts

## Installation

Python 3.11 is recommended.

Create and activate a virtual environment, then install dependencies from requirements.txt.

FFmpeg must also be installed and available on the system PATH for audio extraction.

## Running the interface

The application requires an authorised local checkpoint at the location configured in configs/settings.py. Model weights are intentionally excluded from this repository.

Run the interface with:

    streamlit run app/app.py

The default checkpoint is weights/fusion_best_identity_disjoint_v1.pth, as configured in configs/settings.py. The Streamlit entry point initializes the inference engine during startup. If this checkpoint is absent, startup raises FileNotFoundError and the interface does not launch. Model weights are intentionally excluded from this repository.

## Training and evaluation

After preparing the required local dataset and configuration, review and run:

    python -m training.train_fusion
    python -m research_paper.scripts.evaluate_paper_v3
    python -m research_paper.scripts.run_ablation_final

These scripts require the appropriate local dataset and, where applicable, trained checkpoint.

## Limitations

- Evaluation is restricted to the processed FakeAVCeleb v1.2 subset.
- Cross-modal interaction uses one global token per modality.
- Exact frame-to-audio timestamp alignment is not enforced.
- AER weights are learned internal fusion signals, not direct manipulation attribution.
- External-dataset and unseen-generator evaluation remain future work.
- Correctness estimates do not guarantee calibration under distribution shift.

## Data and model availability

Raw datasets, processed media, model checkpoints, prediction exports and failure-gallery images are intentionally excluded. Their use remains subject to applicable dataset and model terms.

This repository provides source code for research inspection and reproducibility. Results should be interpreted within the stated evaluation protocol.

