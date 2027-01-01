"""
mindrove.py - loader for the MindRove recordings (second device).

Used by run_experiments.py with --dataset mindrove. Models, tuning, splits and
metrics come from emg_pipeline.py; only the data loading differs.

Expected layout: one folder per participant (RN-1, RN-2, ...) with 1-3 CSV files.
  columns: [index,] CH1..CH8, Target (force, kg); sampling rate 500 Hz.
  Each file holds repeated grip cycles (about 6 s grip, 8 s rest).

Principles (equivalent to the Myo data)
- Filtering per file: 50 Hz notch (Q 70, zero-phase) + 5th-order Butterworth band-pass,
  10-90 Hz (causal), as for the Myo data.
- Windows of 200 ms (100 samples), step 24 ms (12 samples); RMS, MAV and raw inputs.
- Grip cycles are detected from the Target signal and cut in the middle of each rest
  phase. All cycles of a participant (in time order, across files) are divided into 6
  consecutive blocks that play the role of the 6 Myo recordings: blocks 1-5 for training
  (inner CV: leave-one-block-out), block 6 for testing. No window spans two blocks or files.
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd
from scipy import signal

import emg_pipeline as P

FS = 500
WIN = 100           # 200 ms
STEP = 12           # 24 ms
N_BLOCKS = 6
MIN_ACTIVE_S = 1.0  # shorter grip/rest segments are treated as noise

_NOTCH = signal.iirnotch(P.NOTCH_F, P.NOTCH_Q, FS)
_BP_SOS = signal.butter(P.BP_ORDER, [P.BP_LOW, P.BP_HIGH], btype="bandpass", fs=FS, output="sos")

# participants also recorded with the Myo armband (paired comparison)
MYO_ID = {"RN-1": "S1", "RN-2": "S2", "RN-4": "S4", "RN-5": "S5"}


def _natural(path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", os.path.basename(path))]


def subject_files(data_dir):
    """{participant code: [sorted CSV files]} from the subfolders of data_dir. Code = 'M_' + folder name (upper case)."""
    out = {}
    for d in sorted(glob.glob(os.path.join(data_dir, "*"))):
        files = sorted(glob.glob(os.path.join(d, "*.csv")), key=_natural)
        if os.path.isdir(d) and files:
            out["M_" + os.path.basename(d).upper()] = files
    return out


def filter_file(emg):
    b, a = _NOTCH
    x = signal.filtfilt(b, a, emg.astype(float), axis=0)
    return signal.sosfilt(_BP_SOS, x, axis=0)


def cycle_cuts(force):
    """Cut indices in the middle of the rest phase between two consecutive grips.
    Returns segment bounds [0, c1, ..., n]; each segment = one grip cycle."""
    lo, hi = np.percentile(force, [10, 90])
    active = force > lo + 0.5 * (hi - lo)
    edges = np.flatnonzero(np.diff(active.astype(int)) != 0) + 1
    bounds = np.r_[0, edges, len(force)]
    segs = [(a, b, active[a]) for a, b in zip(bounds[:-1], bounds[1:]) if (b - a) / FS >= MIN_ACTIVE_S]
    # keep the active segments and cut in the rest phase between two of them
    act = [(a, b) for a, b, is_act in segs if is_act]
    cuts = [0]
    for (a1, b1), (a2, b2) in zip(act[:-1], act[1:]):
        cuts.append((b1 + a2) // 2)
    cuts.append(len(force))
    return np.array(cuts), len(act)


def window(emg_f, force):
    starts = np.arange(0, len(emg_f) - WIN + 1, STEP)
    raw = np.stack([emg_f[s:s + WIN] for s in starts])
    y = np.array([force[s:s + WIN].mean() for s in starts])
    rms = np.sqrt(np.mean(raw ** 2, axis=1))
    mav = np.mean(np.abs(raw), axis=1)
    return raw.astype(np.float32), rms.astype(np.float32), mav.astype(np.float32), y.astype(np.float32)


def load_subject(files, subject):
    # 1) cut each file into cycles (filtering is done per file)
    cycles = []  # (filtered EMG segment, force segment)
    for f in files:
        df = pd.read_csv(f, encoding="utf-8-sig")          # some files have no index column or start with a BOM
        emg = df[[f"CH{i}" for i in range(1, P.N_CH + 1)]].to_numpy(dtype=float)
        force = df["Target"].to_numpy(dtype=float)
        emg_f = filter_file(emg)
        cuts, _ = cycle_cuts(force)
        for a, b in zip(cuts[:-1], cuts[1:]):
            cycles.append((emg_f[a:b], force[a:b]))
    if len(cycles) < N_BLOCKS:
        raise ValueError(f"{subject}: only {len(cycles)} cycles, at least {N_BLOCKS}")
    # 2) divide the cycles (in time order) into 6 consecutive blocks; windows per cycle
    parts = {k: [] for k in ("raw", "rms", "mav", "y", "rec")}
    for blk, idx in enumerate(np.array_split(np.arange(len(cycles)), N_BLOCKS)):
        for i in idx:
            e, fz = cycles[i]
            if len(e) < WIN:
                continue
            raw, rms, mav, y = window(e, fz)
            for k, v in zip(("raw", "rms", "mav", "y"), (raw, rms, mav, y)):
                parts[k].append(v)
            parts["rec"].append(np.full(len(y), blk))
    sd = P.SubjectData(subject, *(np.concatenate(parts[k]) for k in ("raw", "rms", "mav", "y", "rec")))
    sd.n_cycles = len(cycles)
    return sd


def load_all(data_dir, subjects=None):
    files = subject_files(data_dir)
    subjects = subjects or list(files)
    return {s: load_subject(files[s], s) for s in subjects}
