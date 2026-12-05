# NOVA

Negative-Class Optimization with View Aggregation for Transferable Skeleton Adversarial Attacks.

The NOVA package contains Competitive Response Aggregation (`nova/cra.py`), Competitive Margin Optimization (`nova/cmo.py`), and Kinematic Motion Regularization (`nova/kmr.py`).

## Repository contents

- `nova/` contains CRA, CMO and KMR.
- `configs/` contains the NTU60 configurations for I-FGSM and I-FGSM + NOVA.
- `classifiers/` contains the ST-GCN (`stgcn/st_gcn.py`) and AGCN (`twosgcn/agcn.py`) network definitions and their graph utilities.
- `run.py` provides example generation and evaluation.

## Prerequisites

Use Python with CUDA-enabled PyTorch and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Dataset and checkpoint

- **Dataset** · NTU RGB+D 60, from the [BEAT](https://github.com/realcrane/Defending-Black-box-Skeleton-based-Human-Activity-Classifiers) data linked by [TASAR / RobustBenchHAR](https://github.com/yunfengdiao/Skeleton-Robustness-Benchmark#dataset-and-checkpoints).
- **Model weights** · [TASAR checkpoint archive](https://github.com/yunfengdiao/Skeleton-Robustness-Benchmark#dataset-and-checkpoints).

## Generate adversarial examples

Run from the repository root with float32 skeletons `[N, 3, 60, 25, 2]` and integer labels `[N]` in `[0, 59]`.

```bash
python run.py --config configs/ifgsm_nova.yaml --model-root . --model-factory classifiers.ntu60:load_agcn --weights /path/to/checkpoint.pth --data /path/to/data.npy --labels /path/to/label.npy --out outputs/ifgsm_nova
```

For ST-GCN, use `classifiers.ntu60:load_stgcn` and its checkpoint. For I-FGSM, use `configs/ifgsm.yaml`.

## Evaluate saved examples

Use the same model, checkpoint and inputs.

```bash
python run.py --config configs/ifgsm_nova.yaml --model-root . --model-factory classifiers.ntu60:load_agcn --weights /path/to/checkpoint.pth --data /path/to/data.npy --labels /path/to/label.npy --evaluate outputs/ifgsm_nova
```
