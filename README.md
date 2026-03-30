# Overview

This repository contains the official implementation of the TSPF model from our KDD 2025 paper "Two-Stage Pretraining-Finetuning Framework for Treatment Effect Estimation with Unmeasured Confounding".

## Structure

- `causally/model/`: Contains the TSPF model implementation (`TSPF.py`).
- `causally/trainer/`: Contains the PyTorch trainer for optimizing the model.
- `causally/data/`: Dataloaders for reading and parsing the datasets.
- `causally/start/`: Quick start script (`quick_start.py`) to run the pipeline.
- `causally/properties/`: Configurations for datasets and the TSPF model.

## Quick Start

You can run the model by executing the `main.py` script. By default, it will run the parameter searching of TSPF model on the IHDP dataset:

```bash
python main.py
```
## Methodology Overview

This approach proposes a two-stage pretraining methodology for causal inference:
1. **Pretraining Stage**: Representation learning from observational data using an autoencoder framework and representation balancing constraints.
2. **Finetuning Stage**: The model parameters are finetuned using Randomized Controlled Trial (RCT) data along with observational data, leveraging mutual information constraints to refine causal estimations.

## Training configuration
The general configuration parameters can be modified in `causally/properties/overall.yaml`, while model-specific hyperparameters are located in `causally/properties/model/TSPF.yaml`.

## Citation
If you use this code in your research, please cite our paper:
```
@inproceedings{10.1145/3690624.3709161,
author = {Zhou, Chuan and Li, Yaxuan and Zheng, Chunyuan and Zhang, Haiteng and Zhang, Min and Li, Haoxuan and Gong, Mingming},
title = {A Two-Stage Pretraining-Finetuning Framework for Treatment Effect Estimation with Unmeasured Confounding},
year = {2025},
isbn = {9798400712456},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
url = {https://doi.org/10.1145/3690624.3709161},
doi = {10.1145/3690624.3709161},
booktitle = {Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1},
pages = {2113–2123},
numpages = {11},
keywords = {causal effect estimation, data fusion, unmeasured confounding},
location = {Toronto ON, Canada},
series = {KDD '25}
}
```