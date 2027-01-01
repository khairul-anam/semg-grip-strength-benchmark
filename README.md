# sEMG grip-strength benchmark

Code for the paper *A Comparative Benchmark of Classical Machine Learning and Deep Learning for Cross-Subject sEMG-Based Grip Strength Prediction*.

Nine regressors (RF, DT, kNN, kNN-PCA, SVR, LSTM, TCN, VGG-style 1D CNN, VGG-style 1D CNN-LSTM) are compared on RMS, MAV and raw sEMG inputs. All splits are made at the level of recordings or subjects, and scalers are fitted on the training data only.

## Files

| File | Purpose |
| --- | --- |
| `emg_pipeline.py` | Loading, filtering, windowing, splits, models, Optuna tuning, metrics |
| `mindrove.py` | Loader for the MindRove armband recordings |
| `stroke.py` | Loader for the post-stroke participant |
| `run_experiments.py` | Runs the experiments and writes `results/<exp>/metrics.csv` |
| `stats_analysis.py` | Subject-level statistics: bootstrap CI, Friedman, Nemenyi, effect sizes |
| `figures.ipynb` | Result figures of the paper |

## Installation

```bash
pip install -r requirements.txt
```

A GPU is strongly recommended for the deep models.

## Data

The recordings are not included in this repository. They are available from the corresponding author on reasonable request. The scripts expect:

| Path | Content |
| --- | --- |
| `data/myo/S1.csv` ... `S6.csv` | 6 recordings x 48 s at 200 Hz, concatenated (57,600 rows): 8 EMG columns, then force (kg) |
| `data/mindrove/RN-1/*.csv`, ... | 500 Hz; columns `CH1`-`CH8` and `Target` (force, kg) |
| `data/stroke/stroke.csv` | 6 recordings x 70 s at 200 Hz, concatenated (84,000 rows): 8 EMG columns, then force (kg) |

`S1`-`S6` are participants Rn-1 to Rn-6 in the paper.

## Evaluation protocols

| `--exp` | Protocol |
| --- | --- |
| `sd` | Subject-dependent: train on recordings 1-5, test on recording 6 |
| `loso` | Leave-one-subject-out (primary cross-subject protocol) |
| `pair` | Train on one subject, test on another (6x6 matrix, classical models) |
| `ablation` | Variants of the VGG-style CNN-LSTM on raw input |
| `loro` | Leave-one-recording-out (post-stroke participant) |

## Running the experiments

```bash
# Subject-dependent: classical models, then deep models
python run_experiments.py --exp sd --models RF DT kNN SVR kNN-PCA
python run_experiments.py --exp sd --models VGG-CNN LSTM VGG-CNN-LSTM TCN --seeds 5

# LOSO. Deep models reuse the subject-dependent hyperparameters of the training subjects,
# so run "sd" first.
python run_experiments.py --exp loso --models RF DT kNN SVR kNN-PCA --trials 20
python run_experiments.py --exp loso --models VGG-CNN LSTM VGG-CNN-LSTM TCN --seeds 5

# 6x6 matrix and ablation (both need the "sd" results)
python run_experiments.py --exp pair --models RF DT kNN SVR kNN-PCA
python run_experiments.py --exp ablation --inputs raw --seeds 3

# Second armband and post-stroke participant
python run_experiments.py --dataset mindrove --exp sd --data-dir data/mindrove --inputs rms mav
python run_experiments.py --dataset stroke --exp loro --data-dir data/stroke --seeds 3

# Statistics
python stats_analysis.py --exp sd
python stats_analysis.py --exp loso
```

For raw input under LOSO, classical models were tuned with 10 trials, and the SVR study was limited to 90 minutes (`--tune-timeout 90`). Finished rows are skipped when a command is run again.

Tuning uses the Optuna TPE sampler with seed 42. Small numerical differences between runs are expected for the deep models because GPU training is not fully deterministic, and for studies that stop at the time limit.

## License

MIT, see `LICENSE`.
