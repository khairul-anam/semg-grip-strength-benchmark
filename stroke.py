"""
stroke.py - loader for the post-stroke participant (single case).

Used by run_experiments.py with --dataset stroke.
Data: one CSV file (name contains 'stroke'), Myo armband at 200 Hz, 8 EMG columns
followed by 1 force column (kg). The file holds 6 recordings x 70 s (14,000 samples),
concatenated; each recording contains 5 grips. The stored EMG had already been filtered
at acquisition; the pipeline filters (50 Hz notch + 10-90 Hz band-pass) are still
applied per recording so that processing matches the healthy subjects.

Protocol: leave-one-recording-out (6 folds), --exp loro. The fold that tests on
recording 6 corresponds to the subject-dependent split of the healthy subjects.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

import emg_pipeline as P

REC_LEN = 14000   # 70 s @ 200 Hz
N_REC = 6
SUBJECT = "STROKE"
SUBJECTS = [SUBJECT]


def find_file(data_dir):
    hits = sorted(glob.glob(os.path.join(data_dir, "**", "*stroke*.csv"), recursive=True))
    hits = [h for h in hits if os.sep + "dataStroke" + os.sep not in h]
    if not hits:
        raise FileNotFoundError(f"no *stroke*.csv file in {data_dir}")
    return hits[0]


def load_all(data_dir, subjects=None):
    arr = pd.read_csv(find_file(data_dir), encoding="utf-8-sig").to_numpy(dtype=float)
    if arr.shape != (REC_LEN * N_REC, P.N_CH + 1):
        raise ValueError(f"shape {arr.shape}, expected ({REC_LEN * N_REC}, {P.N_CH + 1})")
    parts = {k: [] for k in ("raw", "rms", "mav", "y", "rec")}
    for r in range(N_REC):
        seg = arr[r * REC_LEN:(r + 1) * REC_LEN]
        raw, rms, mav, y = P.window_recording(P.filter_recording(seg[:, :P.N_CH]), seg[:, P.N_CH])
        for k, v in zip(("raw", "rms", "mav", "y"), (raw, rms, mav, y)):
            parts[k].append(v)
        parts["rec"].append(np.full(len(y), r))
    sd = P.SubjectData(SUBJECT, *(np.concatenate(parts[k]) for k in ("raw", "rms", "mav", "y", "rec")))
    sd.n_cycles = 5 * N_REC
    return {SUBJECT: sd}
