"""
Run the experiments. Examples:

  # subject-dependent, all inputs, classical models
  python run_experiments.py --exp sd --models RF DT kNN SVR kNN-PCA --inputs rms mav raw

  # subject-dependent, deep models, 5 seeds
  python run_experiments.py --exp sd --models VGG-CNN LSTM VGG-CNN-LSTM TCN --seeds 5

  # LOSO (primary cross-subject protocol)
  python run_experiments.py --exp loso

  # 6x6 matrix (supplement), using the subject-dependent hyperparameters
  python run_experiments.py --exp pair --models RF DT kNN SVR kNN-PCA

  # ablation of the VGG-CNN-LSTM on raw input, subject-dependent
  python run_experiments.py --exp ablation --inputs raw --seeds 3

Rows are appended to results/<exp>/metrics.csv and predictions to results/<exp>/pred/.
Finished rows are skipped, so the script can safely be re-run after an interruption.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import emg_pipeline as P

ABLATIONS = {  # name: (model, build_deep arguments); asli_k1 = original, tanpa_lstm = without LSTM
    "asli_k1":        ("VGG-CNN-LSTM", dict(kernel_size=1)),
    "kernel3":        ("VGG-CNN-LSTM", dict(kernel_size=3)),
    "kernel5":        ("VGG-CNN-LSTM", dict(kernel_size=5)),
    "tanpa_lstm":     ("VGG-CNN-LSTM", dict(kernel_size=1, use_lstm=False)),
    "dense256":       ("VGG-CNN-LSTM", dict(kernel_size=1, dense_units=256)),
}


def done_keys(path):
    if not os.path.exists(path):
        return set()
    d = pd.read_csv(path)
    return set(zip(d["input"], d["model"], d["split"], d["seed"]))


def previous_params(mfile, inp, model, split):
    """Hyperparameters already used for this (input, model, split), if any."""
    if not os.path.exists(mfile):
        return None
    d = pd.read_csv(mfile)
    d = d[(d.input == inp) & (d.model == model) & (d.split == split)]
    if d.empty:
        return None
    return json.loads(d.best_params.iloc[0]), d.cv_rmse.iloc[0]


def tuned_params(out_dir, inp, model, subject, sd_dir="sd"):
    """Load subject-dependent hyperparameters (for the 6x6 matrix and the ablation)."""
    p = os.path.join(out_dir, sd_dir, "metrics.csv")
    d = pd.read_csv(p)
    row = d[(d.input == inp) & (d.model == model) & (d.split == f"SD_{subject}")].iloc[0]
    return json.loads(row.best_params)


def run(args):
    if args.dataset == "mindrove":
        import mindrove as MD
        all_subj = list(MD.subject_files(args.data_dir))
        subjects = args.subjects or all_subj
        if args.exp in ("loso", "pair") and subjects != all_subj:
            raise SystemExit("--subjects is only for --exp sd/ablation.")
        data = MD.load_all(args.data_dir, subjects if args.exp in ("sd", "ablation") else all_subj)
        for s, d in data.items():
            print(f"{s}: {d.n_cycles} cycles, {len(d.y)} windows, per block {np.bincount(d.rec).tolist()}", flush=True)
        suffix = "_mindrove"
    elif args.dataset == "stroke":
        import stroke as ST
        all_subj = subjects = ST.SUBJECTS
        data = ST.load_all(args.data_dir)
        print(f"STROKE: {len(data['STROKE'].y)} windows, per recording {np.bincount(data['STROKE'].rec).tolist()}", flush=True)
        suffix = "_stroke"
    else:
        all_subj = P.SUBJECTS
        subjects = args.subjects or all_subj
        if args.exp in ("loso", "pair") and subjects != all_subj:
            raise SystemExit("--subjects is only for --exp sd/ablation; LOSO and pair need all six subjects.")
        data = P.load_all(args.data_dir, subjects if args.exp in ("sd", "ablation") else all_subj)
        suffix = ""
    sd_dir = "sd" + suffix
    out = os.path.join(args.out_dir, args.exp + suffix)
    mfile = os.path.join(out, "metrics.csv")
    os.makedirs(os.path.join(out, "pred"), exist_ok=True)
    done = done_keys(mfile)

    for inp in args.inputs:
        if args.exp == "sd":
            splits = [P.split_subject_dependent(data, s, inp) for s in subjects]
        elif args.exp == "loso":
            splits = [P.split_loso(data, s, inp) for s in all_subj]
        elif args.exp == "pair":
            splits = [P.split_pair(data, a, b, inp) for a in all_subj for b in all_subj if a != b]
        elif args.exp == "ablation":
            splits = [P.split_subject_dependent(data, s, inp) for s in subjects]
        elif args.exp == "loro":
            # leave-one-recording-out: each recording is the test set once (re-tuned per fold)
            splits = []
            for s in subjects:
                for r in range(int(data[s].rec.max()) + 1):
                    sp = P.split_subject_dependent(data, s, inp, test_rec=r)
                    sp.name = f"LORO_{s}_R{r + 1}"
                    splits.append(sp)
        else:
            raise ValueError(args.exp)

        models = list(ABLATIONS) if args.exp == "ablation" else args.models
        for model in models:
            deep = model in P.DEEP or args.exp == "ablation"
            seeds = range(args.seeds) if deep else [0]
            for sp in splits:
                if all((inp, model, sp.name, s) in done for s in seeds):
                    continue
                # 1) hyperparameter
                n_done = None
                prev = previous_params(mfile, inp, model, sp.name)
                if prev is not None:
                    # some seeds are already done: reuse the same hyperparameters without re-tuning
                    params, cv = prev
                elif args.exp == "pair":
                    params, cv = tuned_params(args.out_dir, inp, model, sp.train_subject, sd_dir), None
                elif args.exp == "ablation":
                    params, cv = tuned_params(args.out_dir, inp, "VGG-CNN-LSTM", sp.train_subject, sd_dir), None
                elif deep and args.exp == "loso":
                    # no re-tuning: candidates = SD hyperparameters of the training subjects
                    cands = []
                    for s in sp.train_subject.split("+"):
                        hp = tuned_params(args.out_dir, inp, model, s, sd_dir)
                        if hp not in cands:
                            cands.append(hp)
                    params, cv = P.select_deep(model, sp, cands, max_epochs=args.max_epochs)
                elif deep:
                    params, cv = P.tune_deep(model, sp, args.dl_trials, max_epochs=args.max_epochs)
                else:
                    stride = args.raw_tune_stride if inp == "raw" else 1
                    params, cv, n_done = P.tune_classical(model, sp, args.trials, stride=stride,
                                                          timeout_s=args.tune_timeout * 60 or None)
                # 2) final training + test (deep models: several seeds)
                for seed in seeds:
                    if (inp, model, sp.name, seed) in done:
                        continue
                    if args.exp == "ablation":
                        base, kw = ABLATIONS[model]
                        pred, info = P.fit_eval_deep(base, params, sp, seed, args.max_epochs, **kw)
                    elif deep:
                        pred, info = P.fit_eval_deep(model, params, sp, seed, args.max_epochs)
                    else:
                        pred, info = P.fit_eval_classical(model, params, sp, seed)
                    row = dict(exp=args.exp, input=inp, model=model, split=sp.name,
                               train_subject=sp.train_subject, test_subject=sp.test_subject,
                               seed=seed, n_train=len(sp.ytr), n_test=len(sp.yte),
                               **P.metrics(sp.yte, pred), **P.bland_altman(sp.yte, pred),
                               cv_rmse=cv, n_trials_done=n_done, best_params=params, **info)
                    P.append_row(mfile, row)
                    np.savez_compressed(os.path.join(out, "pred", f"{inp}_{model}_{sp.name}_s{seed}.npz"
                                                     .replace(">", "").replace("+", "_")),
                                        y=sp.yte, pred=pred)
                    print(f"[{args.exp}] {inp:4s} {model:13s} {sp.name:14s} seed {seed}: "
                          f"R2={row['r2']:.3f} RMSE={row['rmse']:.3f} CC={row['cc']:.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=["sd", "loso", "pair", "ablation", "loro"], required=True)
    ap.add_argument("--data-dir", default="data/myo")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--inputs", nargs="+", default=["rms", "mav", "raw"])
    ap.add_argument("--models", nargs="+", default=P.CLASSICAL + P.DEEP)
    ap.add_argument("--trials", type=int, default=50, help="Optuna trials, classical models")
    ap.add_argument("--dl-trials", type=int, default=10, help="Optuna trials, deep models")
    ap.add_argument("--seeds", type=int, default=5, help="number of seeds, deep models")
    ap.add_argument("--max-epochs", type=int, default=P.MAX_EPOCHS)
    ap.add_argument("--tune-timeout", type=float, default=30,
                    help="time limit in minutes per Optuna study, classical models (0 = none)")
    ap.add_argument("--raw-tune-stride", type=int, default=4,
                    help="raw input: use every n-th window when tuning classical models")
    ap.add_argument("--dataset", choices=["myo", "mindrove", "stroke"], default="myo",
                    help="myo (main), mindrove (second device) or stroke (single case); results go to results/<exp>_<dataset>")
    ap.add_argument("--subjects", nargs="+", default=None,
                    help="subset of subjects (sd/ablation only)")
    run(ap.parse_args())
