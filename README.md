# Bi-LSTM-Autoencoder-Anomaly-Detection


To perform a train launch:

```bash
./main.py --model lstm --dataset azure --window_size 6
```

A test:

```bash
./main.py --model lstm --dataset azure --window_size 6 --test-only
```

Transfer learning:

```bash
./main.py --model lstm --dataset alibaba --window_size 6 --transfer
```

## Project structure

- `dataset/`: contains the datasets used for training and testing.
- `figures/`: contains the generated figures and plots.
- `models/`: contains the saved models after training.
- `results/`: contains the results of the experiments.
- `venv/`: contains the virtual environment for the project.
- `main.py`: the main script to run training and testing.
- `README.md`: this file, providing an overview of the project.

## Install Dependencies
To install the required dependencies, run:

```bash
pip install -r requirements.txt
```