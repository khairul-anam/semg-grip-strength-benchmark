"""
emg_pipeline.py - one shared pipeline for all models and all evaluation protocols
(grip-force prediction from Myo armband sEMG).

Principles
- Each subject file holds 6 recordings x 48 s (9,600 samples at 200 Hz), concatenated.
  Filtering and windowing are applied PER RECORDING, so no window spans two recordings.
- Split unit = recording (subject-dependent) or subject (LOSO / 6x6 matrix).
  Windows from one recording are never shared between training and test data.
- Scalers are always fitted on the training data only.
- Preprocessing is identical for all models.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import signal

# ---------------------------------------------------------------------------
# Constants (as in the paper)
# ---------------------------------------------------------------------------
FS = 200            # Hz, Myo armband
REC_LEN = 9600      # samples per recording (48 s)
N_REC = 6           # recordings per subject
WIN = 40            # 200 ms
STEP = 5            # 25 ms
N_CH = 8
NOTCH_F, NOTCH_Q = 50.0, 70.0
BP_LOW, BP_HIGH, BP_ORDER = 10.0, 90.0, 5

# Subjects in the order used in the paper (S1..S6 = Rn-1..Rn-6) and their file names
SUBJECT_FILES = {
    "S1": "S1.csv",
    "S2": "S2.csv",
    "S3": "S3.csv",
    "S4": "S4.csv",
    "S5": "S5.csv",
    "S6": "S6.csv",
}
SUBJECTS = list(SUBJECT_FILES)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
_NOTCH = signal.iirnotch(NOTCH_F, NOTCH_Q, FS)
_BP_SOS = signal.butter(BP_ORDER, [BP_LOW, BP_HIGH], btype="bandpass", fs=FS, output="sos")


def filter_recording(emg: np.ndarray) -> np.ndarray:
    """Notch 50 Hz (zero-phase), then 5th-order Butterworth band-pass, 10-90 Hz (causal).
    Called per recording, for ALL models and ALL training and test data."""
    b, a = _NOTCH
    x = signal.filtfilt(b, a, emg.astype(float), axis=0)
    return signal.sosfilt(_BP_SOS, x, axis=0)


def window_recording(emg_f: np.ndarray, force: np.ndarray):
    """Windows of 40 samples, step 5. Label = mean force within the window."""
    starts = np.arange(0, len(emg_f) - WIN + 1, STEP)
    raw = np.stack([emg_f[s:s + WIN] for s in starts])          # (n, 40, 8)
    y = np.array([force[s:s + WIN].mean() for s in starts])     # (n,)
    rms = np.sqrt(np.mean(raw ** 2, axis=1))                    # (n, 8)
    mav = np.mean(np.abs(raw), axis=1)                          # (n, 8)
    return raw.astype(np.float32), rms.astype(np.float32), mav.astype(np.float32), y.astype(np.float32)


@dataclass
class SubjectData:
    subject: str
    raw: np.ndarray
    rms: np.ndarray
    mav: np.ndarray
    y: np.ndarray
    rec: np.ndarray                      # recording index 0..5 per window
    feats: dict = field(init=False)

    def __post_init__(self):
        self.feats = {"raw": self.raw, "rms": self.rms, "mav": self.mav}


def load_subject(data_dir: str, subject: str) -> SubjectData:
    df = pd.read_csv(os.path.join(data_dir, SUBJECT_FILES[subject]))
    arr = df.to_numpy(dtype=float)
    if arr.shape[0] != REC_LEN * N_REC or arr.shape[1] != N_CH + 1:
        raise ValueError(f"{subject}: shape {arr.shape}, expected ({REC_LEN*N_REC}, {N_CH+1})")
    parts = {k: [] for k in ("raw", "rms", "mav", "y", "rec")}
    for r in range(N_REC):
        seg = arr[r * REC_LEN:(r + 1) * REC_LEN]
        emg_f = filter_recording(seg[:, :N_CH])
        raw, rms, mav, y = window_recording(emg_f, seg[:, N_CH])
        for k, v in zip(("raw", "rms", "mav", "y"), (raw, rms, mav, y)):
            parts[k].append(v)
        parts["rec"].append(np.full(len(y), r))
    return SubjectData(subject, *(np.concatenate(parts[k]) for k in ("raw", "rms", "mav", "y", "rec")))


def load_all(data_dir: str, subjects=SUBJECTS) -> dict[str, SubjectData]:
    return {s: load_subject(data_dir, s) for s in subjects}


# ---------------------------------------------------------------------------
# Data splits
# ---------------------------------------------------------------------------
@dataclass
class Split:
    name: str            # e.g. "SD_S1", "LOSO_S3", "X_S1->S2"
    train_subject: str
    test_subject: str
    Xtr: np.ndarray
    ytr: np.ndarray
    gtr: np.ndarray      # groups for inner CV (recording or subject)
    Xte: np.ndarray
    yte: np.ndarray


def split_subject_dependent(data, subject, inp, test_rec=N_REC - 1):
    """Train on recordings 1-5, test on recording 6. Inner CV: leave-one-recording-out."""
    d = data[subject]
    X = d.feats[inp]
    tr, te = d.rec != test_rec, d.rec == test_rec
    return Split(f"SD_{subject}", subject, subject, X[tr], d.y[tr], d.rec[tr], X[te], d.y[te])


def split_loso(data, test_subject, inp):
    """Train on the other 5 subjects (all recordings), test on the held-out subject (all recordings).
    Inner CV: leave-one-subject-out among the 5 training subjects."""
    others = [s for s in data if s != test_subject]
    Xtr = np.concatenate([data[s].feats[inp] for s in others])
    ytr = np.concatenate([data[s].y for s in others])
    gtr = np.concatenate([np.full(len(data[s].y), i) for i, s in enumerate(others)])
    d = data[test_subject]
    return Split(f"LOSO_{test_subject}", "+".join(others), test_subject, Xtr, ytr, gtr, d.feats[inp], d.y)


def split_pair(data, train_subject, test_subject, inp):
    """6x6 matrix (supplement): train on one subject (all recordings), test on another (all recordings)."""
    a, b = data[train_subject], data[test_subject]
    return Split(f"X_{train_subject}->{test_subject}", train_subject, test_subject,
                 a.feats[inp], a.y, a.rec, b.feats[inp], b.y)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def metrics(y, p):
    from sklearn.metrics import mean_squared_error, r2_score
    p = np.ravel(p)
    return {
        "r2": float(r2_score(y, p)),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "cc": float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 else float("nan"),
    }


def bland_altman(y, p):
    d = np.ravel(p) - np.ravel(y)
    bias, sd = float(d.mean()), float(d.std(ddof=1))
    return {"bias": bias, "loa_low": bias - 1.96 * sd, "loa_high": bias + 1.96 * sd}


# ---------------------------------------------------------------------------
# Classical models (scikit-learn)
# ---------------------------------------------------------------------------
CLASSICAL = ["RF", "DT", "kNN", "SVR", "kNN-PCA"]


def _flat(X):
    return X.reshape(len(X), -1)


def classical_space(trial, model):
    if model == "RF":
        return dict(n_estimators=trial.suggest_int("n_estimators", 50, 500, log=True),
                    max_depth=trial.suggest_int("max_depth", 2, 32, log=True),
                    min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
                    max_features=trial.suggest_categorical("max_features", ["sqrt", 0.5, 1.0]))
    if model == "DT":
        return dict(max_depth=trial.suggest_int("max_depth", 2, 32, log=True),
                    min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 50, log=True),
                    max_features=trial.suggest_categorical("max_features", ["sqrt", None]))
    if model in ("kNN", "kNN-PCA"):
        return dict(n_neighbors=trial.suggest_int("n_neighbors", 1, 50, log=True),
                    weights=trial.suggest_categorical("weights", ["uniform", "distance"]),
                    p=trial.suggest_categorical("p", [1, 2]))
    if model == "SVR":
        return dict(C=trial.suggest_float("C", 0.1, 1000, log=True),
                    gamma=trial.suggest_float("gamma", 1e-4, 1, log=True),
                    epsilon=trial.suggest_float("epsilon", 0.01, 1.0, log=True))
    raise ValueError(model)


def make_classical(model, params, seed=0):
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR
    from sklearn.tree import DecisionTreeRegressor
    if model == "RF":
        est = RandomForestRegressor(random_state=seed, n_jobs=-1, **params)
    elif model == "DT":
        est = DecisionTreeRegressor(random_state=seed, **params)
    elif model == "kNN":
        est = KNeighborsRegressor(**params)
    elif model == "kNN-PCA":
        return make_pipeline(StandardScaler(), PCA(n_components=0.95, random_state=seed),
                             KNeighborsRegressor(**params))
    elif model == "SVR":
        est = SVR(kernel="rbf", **params)
    else:
        raise ValueError(model)
    return make_pipeline(StandardScaler(), est)   # scaler is fitted inside the pipeline (training data only)


def _subsample(X, y, g, max_n, seed):
    if max_n is None or len(y) <= max_n:
        return X, y, g
    idx = np.sort(np.random.default_rng(seed).choice(len(y), max_n, replace=False))
    return X[idx], y[idx], g[idx]


# Cap on training windows for models that are expensive on large data (LOSO); reported in the paper.
MAX_TRAIN = {"SVR": 15000, "kNN": None, "kNN-PCA": None, "RF": None, "DT": None}


def tune_classical(model, sp: Split, n_trials, seed=42, stride=1, timeout_s=None):
    """stride > 1: during TUNING only, use every `stride`-th window (windows overlap by 87.5%,
    so stride 4 still leaves 50% overlap). The final model is always trained on all windows.
    timeout_s: time limit of one Optuna study; the number of completed trials is recorded."""
    import optuna
    from sklearn.model_selection import LeaveOneGroupOut
    Xtr, ytr, gtr = _flat(sp.Xtr), sp.ytr, sp.gtr
    folds = list(LeaveOneGroupOut().split(Xtr, ytr, gtr))
    folds = [(tr[::stride], va) for tr, va in folds]

    def objective(trial):
        params = classical_space(trial, model)
        errs = []
        for tr, va in folds:
            Xa, ya, _ = _subsample(Xtr[tr], ytr[tr], gtr[tr], MAX_TRAIN[model], seed)
            m = make_classical(model, params, seed).fit(Xa, ya)
            errs.append(metrics(ytr[va], m.predict(Xtr[va]))["rmse"])
        return float(np.mean(errs))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials, timeout=timeout_s)
    return study.best_params, study.best_value, len(study.trials)


def fit_eval_classical(model, params, sp: Split, seed=0):
    Xtr, Xte = _flat(sp.Xtr), _flat(sp.Xte)
    Xa, ya, _ = _subsample(Xtr, sp.ytr, sp.gtr, MAX_TRAIN[model], seed)
    m = make_classical(model, params, seed)
    t0 = time.perf_counter(); m.fit(Xa, ya); train_s = time.perf_counter() - t0
    pred = m.predict(Xte)
    if hasattr(m[-1], "n_jobs"):
        m[-1].n_jobs = 1          # single-window latency is measured on one core, without parallel overhead
    lat = latency_ms(lambda x: m.predict(x), Xte[:1])
    extra = {}
    if model == "kNN-PCA":
        extra["pca_components"] = int(m.named_steps["pca"].n_components_)
    return pred, {"train_time_s": train_s, "latency_ms": lat, "n_params": None, **extra}


def latency_ms(predict_fn, x1, n=200):
    predict_fn(x1)  # warm-up
    t0 = time.perf_counter()
    for _ in range(n):
        predict_fn(x1)
    return (time.perf_counter() - t0) / n * 1000


# ---------------------------------------------------------------------------
# Deep models (TensorFlow/Keras)
# ---------------------------------------------------------------------------
DEEP = ["VGG-CNN", "LSTM", "VGG-CNN-LSTM", "TCN"]
TCN_DILATIONS = (1, 2, 4, 8)   # receptive field 1 + 2*(k-1)*15 >= 40 samples for k >= 3
VGG_BLOCKS = [(64, 2), (128, 2), (256, 3), (512, 3), (512, 3)]   # VGG16 pattern (13 conv layers)


def _as_seq(X):
    """RMS/MAV (n, 8) -> (n, 1, 8); raw stays (n, 40, 8)."""
    return X[:, None, :] if X.ndim == 2 else X


class SeqScaler:
    """Per-channel standardisation, fitted on the training data only."""
    def fit(self, X):
        X = _as_seq(X)
        self.mu = X.reshape(-1, X.shape[-1]).mean(0)
        self.sd = X.reshape(-1, X.shape[-1]).std(0) + 1e-8
        return self

    def transform(self, X):
        return ((_as_seq(X) - self.mu) / self.sd).astype(np.float32)


def build_deep(model, input_shape, hp, kernel_size=1, use_lstm=True, dense_units=4096):
    """VGG-CNN: 13 VGG16-style Conv1D layers (kernel_size=1 as in the paper) + 2 Dense layers.
    LSTM: 1-3 layers. VGG-CNN-LSTM: VGG front end + LSTM 32/64 + 2 Dense layers.
    Linear output (force labels can be negative because of sensor offset)."""
    import tensorflow as tf
    L = tf.keras.layers
    inp = L.Input(shape=input_shape)
    x = inp
    if model in ("VGG-CNN", "VGG-CNN-LSTM"):
        for filters, n_conv in VGG_BLOCKS:
            for _ in range(n_conv):
                x = L.Conv1D(filters, kernel_size, padding="same", activation="relu")(x)
            if x.shape[1] >= 2 and hp.get("pool", 1) > 1:
                x = L.MaxPooling1D(hp["pool"])(x)
    if model == "TCN":
        # TCN (Bai et al., 2018): residual blocks of dilated causal Conv1D, 2 conv layers per block
        for d in TCN_DILATIONS:
            res = x
            for _ in range(2):
                x = L.Conv1D(hp["tcn_filters"], hp["tcn_kernel"], padding="causal",
                             dilation_rate=d, activation="relu")(x)
                x = L.Dropout(hp["dropout"])(x)
            if res.shape[-1] != hp["tcn_filters"]:
                res = L.Conv1D(hp["tcn_filters"], 1, padding="same")(res)
            x = L.Activation("relu")(L.Add()([x, res]))
        x = L.Lambda(lambda t: t[:, -1, :])(x)   # output of the last time step (causal)
    if model == "LSTM":
        units = [hp["lstm_units"]] * hp["lstm_layers"]
        for i, u in enumerate(units):
            x = L.LSTM(u, return_sequences=i < len(units) - 1)(x)
    elif model == "VGG-CNN-LSTM" and use_lstm:
        x = L.LSTM(32, return_sequences=True)(x)
        x = L.LSTM(64, return_sequences=True)(x)
    if model not in ("LSTM", "TCN"):
        x = L.Flatten()(x)
        for _ in range(2):
            x = L.Dense(dense_units, activation="relu")(x)
            x = L.Dropout(hp["dropout"])(x)
    out = L.Dense(1)(x)
    m = tf.keras.Model(inp, out)
    opt = {"adam": tf.keras.optimizers.Adam, "sgd": tf.keras.optimizers.SGD,
           "adagrad": tf.keras.optimizers.Adagrad}[hp["optimizer"]](learning_rate=hp["lr"])
    m.compile(optimizer=opt, loss="mse")
    return m


def deep_space(trial, model):
    hp = dict(optimizer=trial.suggest_categorical("optimizer", ["adam", "sgd", "adagrad"]),
              lr=trial.suggest_float("lr", 1e-4, 1e-2, log=True),
              batch_size=trial.suggest_categorical("batch_size", [32, 64, 128]))
    if model == "LSTM":
        hp.update(lstm_units=trial.suggest_categorical("lstm_units", [32, 64, 128]),
                  lstm_layers=trial.suggest_int("lstm_layers", 1, 3))
    elif model == "TCN":
        hp.update(tcn_filters=trial.suggest_categorical("tcn_filters", [32, 64, 128]),
                  tcn_kernel=trial.suggest_categorical("tcn_kernel", [2, 3, 5]),
                  dropout=trial.suggest_categorical("dropout", [0.1, 0.3, 0.5]))
    else:
        hp.update(dropout=trial.suggest_categorical("dropout", [0.1, 0.3, 0.5]))
    return hp


MAX_EPOCHS, PATIENCE = 100, 10


_GPU_READY = False


def _free_gpu():
    """Release the memory of the previous model. Without this, training many models with up to
    ~10^8 parameters in a row exhausts GPU memory."""
    global _GPU_READY
    import gc
    import tensorflow as tf
    if not _GPU_READY:
        for g in tf.config.list_physical_devices("GPU"):
            try:
                tf.config.experimental.set_memory_growth(g, True)
            except RuntimeError:
                pass
        _GPU_READY = True
    tf.keras.backend.clear_session()
    gc.collect()


def _train_deep(model, hp, Xa, ya, Xv, yv, seed, max_epochs=MAX_EPOCHS, **build_kw):
    import tensorflow as tf
    _free_gpu()
    tf.keras.utils.set_random_seed(seed)
    sc = SeqScaler().fit(Xa)
    m = build_deep(model, _as_seq(Xa).shape[1:], hp, **build_kw)
    cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                           restore_best_weights=True)]
    t0 = time.perf_counter()
    h = m.fit(sc.transform(Xa), ya, validation_data=(sc.transform(Xv), yv), epochs=max_epochs,
              batch_size=hp["batch_size"], callbacks=cb, verbose=0, shuffle=True)
    return m, sc, time.perf_counter() - t0, int(np.argmin(h.history["val_loss"]) + 1)


def _val_group_split(sp: Split):
    """Validation set for early stopping = last training group (recording 5 or the 5th training subject)."""
    last = np.unique(sp.gtr)[-1]
    return sp.gtr != last, sp.gtr == last


def tune_deep(model, sp: Split, n_trials, seed=42, max_epochs=MAX_EPOCHS):
    import optuna
    tr, va = _val_group_split(sp)

    def objective(trial):
        hp = deep_space(trial, model)
        m, sc, _, _ = _train_deep(model, hp, sp.Xtr[tr], sp.ytr[tr], sp.Xtr[va], sp.ytr[va],
                                  seed, max_epochs)
        return metrics(sp.ytr[va], m.predict(sc.transform(sp.Xtr[va]), verbose=0))["rmse"]

    import tensorflow as tf
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    # Trials that run out of GPU memory are marked as failed and tuning continues
    study.optimize(objective, n_trials=n_trials, catch=(tf.errors.ResourceExhaustedError,))
    return study.best_params, study.best_value


def select_deep(model, sp: Split, candidates, seed=42, max_epochs=MAX_EPOCHS):
    """LOSO without re-tuning: choose among the hyperparameters tuned subject-dependently for the
    TRAINING subjects (never the test subject), by RMSE on the validation subject."""
    tr, va = _val_group_split(sp)
    best, best_rmse = None, np.inf
    for hp in candidates:
        m, sc, _, _ = _train_deep(model, hp, sp.Xtr[tr], sp.ytr[tr], sp.Xtr[va], sp.ytr[va],
                                  seed, max_epochs)
        r = metrics(sp.ytr[va], m.predict(sc.transform(sp.Xtr[va]), verbose=0))["rmse"]
        if r < best_rmse:
            best, best_rmse = hp, r
    return best, best_rmse


def fit_eval_deep(model, hp, sp: Split, seed, max_epochs=MAX_EPOCHS, **build_kw):
    import tensorflow as tf
    tr, va = _val_group_split(sp)
    for attempt in range(2):          # retry once if the GPU runs out of memory
        try:
            m, sc, train_s, best_ep = _train_deep(model, hp, sp.Xtr[tr], sp.ytr[tr], sp.Xtr[va],
                                                  sp.ytr[va], seed, max_epochs, **build_kw)
            break
        except tf.errors.ResourceExhaustedError:
            if attempt == 1:
                raise
            print(f"Out of memory at seed {seed}; memory cleared, trying once more", flush=True)
            _free_gpu()
    Xte = sc.transform(sp.Xte)
    pred = m.predict(Xte, verbose=0).ravel()
    lat = latency_ms(lambda x: m(x, training=False), Xte[:1])
    return pred, {"train_time_s": train_s, "latency_ms": lat, "n_params": int(m.count_params()),
                  "best_epoch": best_ep}


# ---------------------------------------------------------------------------
# Saving results
# ---------------------------------------------------------------------------
def append_row(path, row: dict):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    row = {k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in row.items()}
    new = pd.DataFrame([row])
    if os.path.exists(path):
        old = pd.read_csv(path)
        if set(new.columns) - set(old.columns):       # new column (e.g. pca_components): rewrite the file
            pd.concat([old, new], ignore_index=True).to_csv(path, index=False)
            return
        new = new.reindex(columns=old.columns)
    new.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
