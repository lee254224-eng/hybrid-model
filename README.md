# Hybrid Model

Residual neural models for HDVIO2.0-style quadrotor force and torque correction on FLU body-frame CSV data.

The project currently contains two residual model pipelines:

- `thrust`: learns a body-frame residual thrust vector and supervises it through translational preintegration.
- `torque`: learns a body-frame residual torque vector and supervises it through rotational integration.

## Repository Layout

```text
hybrid-model/
+-- scripts/
|   +-- train_thrust_flu.py
|   +-- train_torque_flu.py
|   +-- eval_thrust.py
|   +-- eval_torque.py
+-- src/
|   +-- neurobem/
|       +-- csv_loader.py
|       +-- data_split_utils.py
|       +-- hdvio2_thrust_net_flu.py
|       +-- hdvio2_torque_net_flu.py
+-- .gitignore
+-- pyproject.toml
+-- requirements.txt
```

Generated artifacts and local datasets are intentionally ignored by Git:

- `datasets/`
- `results/`
- `__pycache__/`

## Setup

Create and activate a Python environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Training

Train the thrust residual model:

```powershell
python scripts/train_thrust_flu.py --data-glob "E:/processed_data/processed_data/merged_*.csv"
```

Train the torque residual model:

```powershell
python scripts/train_torque_flu.py --data-glob "E:/processed_data/processed_data/merged_*.csv"
```

Both scripts save checkpoints, ONNX exports, summaries, and plots under `results/train/`.

## Evaluation

Evaluate thrust:

```powershell
python scripts/eval_thrust.py --data-glob "./datasets/test/*.csv" --pt ./results/train/thrust/thrust_net_flu.pt
```

Evaluate torque:

```powershell
python scripts/eval_torque.py --data-glob "./datasets/test/*.csv" --pt ./results/train/torque/torque_net_flu.pt
```

Evaluation outputs are written under `results/eval/`.

## Notes

- CSV data is expected to contain angular velocity, quaternion, velocity, position, and motor speed columns used by the loaders.
- The current model classes are TCN-based residual networks and will be replaced with Transformer-based networks in the next code change.
- Large local data and generated results should stay outside Git. Add small sample data only if it is safe to publish.
