"""Fit and evaluate DevEstimate on SiP. Run python -m devestimate.train after
preparing the data and embeddings. Use --sip-only for a separate reference fit.
"""

import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import DATA_DIR, MODEL_PATH, RESULTS_DIR
from .embeddings import embed, fingerprint
from .model import forecast, minutes_inputs, overrun_inputs

# This label identifies the SiP-only reference. main() gives the augmented model
# its own version so the app can match personal history to the fit that produced it.
MODEL_VERSION = "sip-text-1"
PENALTIES = np.logspace(0, 4, 9)   # the penalty strengths the minutes model chooses between
SYNTHETIC_PATH = DATA_DIR / "synthetic_tasks.csv"

# The augmented run also includes REAL_ONLY to measure the effect of synthetic tasks.
OVERALL = "Baseline: overall rate"
BASELINE = "Baseline: estimate only"
NO_TEXT = "Two steps, no description"
FULL = "Two steps, with description"
REAL_ONLY = "SiP only, with description"


def load_tasks():
    """Return the real SiP task table and its aligned description matrix.

    Stop training if the number of vectors or the saved fingerprint disagrees
    with the CSV. A row count alone would miss reordered or edited descriptions.
    """
    df = pd.read_csv(DATA_DIR / "sip_tasks.csv", parse_dates=["start_time", "known_time"])
    vectors = np.load(DATA_DIR / "sip_embeddings.npy")
    saved = DATA_DIR / "sip_embeddings.txt"
    if len(df) != len(vectors) or not saved.exists() or saved.read_text() != fingerprint(df):
        raise SystemExit(
            "data/sip_embeddings.npy does not match data/sip_tasks.csv. Run python -m devestimate.embeddings again."
        )
    return df, vectors


def load_synthetic(path, real_tasks):
    """Validate simulated duration examples and return their rows and vectors.

    Check provenance, unique IDs, normalized descriptions and duration labels
    before encoding. Only Ridge uses these rows. All evaluation tasks and all
    labels for the overrun classifier come from SiP.
    """
    tasks = pd.read_csv(path, dtype={"task_id": str})
    required = {"task_id", "description", "estimate_min", "actual_min", "overrun", "source", "split"}
    if required - set(tasks) or tasks.empty or tasks[list(required)].isna().any().any():
        raise ValueError("Incomplete synthetic task file")
    if not (tasks.source.eq("llm_synthetic").all() and tasks.split.eq("train_only").all()):
        raise ValueError("Synthetic provenance and training-only labels are required")
    if not tasks.task_id.is_unique or set(tasks.task_id) & set(real_tasks.task_id.astype(str)):
        raise ValueError("Synthetic task IDs must be unique and separate from SiP")
    texts = tasks.description.str.strip().str.casefold()
    if (
        texts.eq("").any()
        or texts.duplicated().any()
        or texts.isin(real_tasks.description.str.strip().str.casefold()).any()
    ):
        raise ValueError("Empty or duplicate synthetic descriptions")
    # Simulated durations must be positive for the log transform. An exact tie has label zero.
    times = tasks[["estimate_min", "actual_min"]].to_numpy(dtype=float)
    if (
        not np.isfinite(times).all()
        or (times <= 0).any()
        or not tasks.overrun.eq(times[:, 1] > times[:, 0]).all()
    ):
        raise ValueError("Invalid synthetic times or overrun label")
    return tasks, embed(tasks.description)


def new_minutes_model():
    """Build a Ridge pipeline that selects its penalty by cross-validation.

    Standardization puts the text features and log estimate on comparable
    scales so the same penalty can apply to all their coefficients.
    """
    return make_pipeline(StandardScaler(), RidgeCV(alphas=PENALTIES))


def new_logreg():
    """Create an unfitted binary classifier for the overrun step or its baseline."""
    return LogisticRegression(max_iter=2000)


def fit_minutes(X, y, extra=None):
    """Fit a duration model to feature rows X and log actual minutes y.

    Select the penalty on this fold's real tasks. If extra contains synthetic
    (features, log minutes), reuse that penalty when fitting the combined data.
    """
    real_model = new_minutes_model().fit(X, y)
    if extra is None:
        return real_model
    extra_X, extra_y = extra
    # Refit the scaler and Ridge weights on the combined real and simulated durations.
    augmented = make_pipeline(StandardScaler(), Ridge(alpha=real_model[-1].alpha_))
    return augmented.fit(np.vstack((X, extra_X)), np.concatenate((y, extra_y)))


def unseen_log_minutes(X, y, people, extra=None):
    """Return out-of-fold log duration predictions in the original row order.

    The inner folds group real rows by assignee and require at least two
    assignees. Each prediction comes from a model trained without that
    assignee's rows. Optional synthetic examples enter each training fold.
    """
    predicted = np.empty(len(y))
    folds = GroupKFold(n_splits=min(5, len(np.unique(people))))
    for fit_rows, held_rows in folds.split(X, groups=people):
        predicted[held_rows] = fit_minutes(X[fit_rows], y[fit_rows], extra).predict(X[held_rows])
    return predicted


def fit_two_steps(df, vectors, use_text=True, synthetic=None):
    """Return a fitted duration pipeline and overrun classifier for one split.

    The real training table df and its description vectors must align by row.
    The classifier learns from held-out predictions on these real tasks so
    it sees the kinds of errors Ridge makes when predicting new work.
    """
    X = minutes_inputs(vectors, df["estimate_min"], use_text)
    # On the log scale, doubling and halving a duration have equal magnitudes.
    y = np.log(df["actual_min"].values)
    extra = None
    if synthetic is not None:
        tasks, synthetic_vectors = synthetic
        extra = (
            minutes_inputs(synthetic_vectors, tasks.estimate_min, use_text),
            np.log(tasks.actual_min.to_numpy()),
        )
    unseen = unseen_log_minutes(X, y, df["person_id"].values, extra)
    overrun_step = new_logreg().fit(overrun_inputs(unseen, df["estimate_min"]), df["overrun"])
    # Fit one duration model on all rows available in this training split for use on new tasks.
    return fit_minutes(X, y, extra), overrun_step


def evaluate(df, vectors, train, test, synthetic=None):
    """Fit each method on train and predict the real rows at test positions.

    Both index arrays refer to positions in df and vectors. Return dictionaries
    of overrun probabilities and predicted minutes keyed by method. The overall
    rate baseline has no duration forecast. Each array follows test order.
    """
    tr, te = df.iloc[train], df.iloc[test]

    def log_estimate(rows):
        """Keep a two-dimensional feature matrix for the estimate-only classifier."""
        return np.log(rows[["estimate_min"]].values)

    full_minutes, full_chance = forecast(
        *fit_two_steps(tr, vectors[train], synthetic=synthetic),
        vectors[test],
        te["estimate_min"],
    )
    plain_minutes, plain_chance = forecast(
        *fit_two_steps(tr, vectors[train], use_text=False, synthetic=synthetic),
        vectors[test],
        te["estimate_min"],
        use_text=False,
    )
    chances = {
        OVERALL: np.full(len(te), tr["overrun"].mean()),
        BASELINE: new_logreg().fit(log_estimate(tr), tr["overrun"]).predict_proba(log_estimate(te))[:, 1],
        NO_TEXT: plain_chance,
        FULL: full_chance,
    }
    # The estimate-only probability comes from logistic regression. Its duration benchmark
    # is the number the developer originally entered.
    minutes = {BASELINE: te["estimate_min"].values, NO_TEXT: plain_minutes, FULL: full_minutes}
    if synthetic is not None:
        minutes[REAL_ONLY], chances[REAL_ONLY] = forecast(
            *fit_two_steps(tr, vectors[train]), vectors[test], te["estimate_min"]
        )
    return chances, minutes


def score_table(df, test, chances, minutes):
    """Return one row of metrics per method for the supplied test predictions.

    Higher ROC AUC means better ranking of overruns. The Brier score averages
    squared differences between probabilities and binary outcomes, so lower
    is better. Duration forecasts also receive a median absolute error in minutes.
    """
    y, actual = df["overrun"].values[test], df["actual_min"].values[test]
    rows = []
    for name, p in chances.items():
        row = {
            "method": name,
            "auc": roc_auc_score(y, p) if len(np.unique(p)) > 1 else 0.5,
            "brier": brier_score_loss(y, p),
        }
        if name in minutes:
            row["median_error_min"] = float(np.median(np.abs(minutes[name] - actual)))
        rows.append(row)
    return pd.DataFrame(rows)


def passed(table):
    """Check whether text strictly lowers Brier score versus both controls on one split."""
    brier = table.set_index("method")["brier"]
    return bool(brier[FULL] < brier[BASELINE] and brier[FULL] < brier[NO_TEXT])


def gain_over_estimate_only(df, test, chances):
    """Return a Brier gain summary and a table of gains by assignee.

    Positive gain favors the model with text. Resample whole assignees with
    replacement to keep each person's errors together. The percentile interval
    describes variation across these samples of fixed test predictions.
    """
    y, people = df["overrun"].values[test], df["person_id"].values[test]
    gain = (chances[BASELINE] - y) ** 2 - (chances[FULL] - y) ** 2
    by_person = (
        pd.DataFrame({"person_id": people, "gain": gain})
        .groupby("person_id")["gain"]
        .agg(tasks="size", brier_gain_vs_estimate_only="mean")
    )
    rows_of = [np.flatnonzero(people == person) for person in by_person.index]
    # Average over tasks, giving more weight to assignees with more observations.
    rng = np.random.default_rng(42)
    draws = [
        gain[np.concatenate([rows_of[j] for j in rng.integers(len(rows_of), size=len(rows_of))])].mean()
        for _ in range(1000)
    ]
    low, high = np.quantile(draws, [0.025, 0.975])
    summary = {
        "brier_gain_vs_estimate_only": float(gain.mean()),
        "low_95": float(low),
        "high_95": float(high),
        "assignees_better": int((by_person["brier_gain_vs_estimate_only"] > 0).sum()),
        "assignees": len(by_person),
    }
    return summary, by_person


def show(title, table, gain):
    """Print the scores and assignee bootstrap interval for one evaluation."""
    print(title)
    print(table.to_string(index=False, na_rep="", formatters={
        "auc": "{:.4f}".format, "brier": "{:.4f}".format, "median_error_min": "{:.0f} min".format}))
    print(f"  Brier gain of the description over the estimate alone: {gain['brier_gain_vs_estimate_only']:+.4f}  "
          f"(95% interval {gain['low_95']:+.4f} to {gain['high_95']:+.4f}; "
          f"better for {gain['assignees_better']} of {gain['assignees']} assignees)\n")


def main(synthetic_path=SYNTHETIC_PATH):
    """Evaluate on held-out assignees and later tasks, then save a final fit.

    The default run writes evaluation CSVs to results/text_model and replaces
    the app's fitted bundle. Passing None writes a separate SiP-only reference
    and its evaluation to results/sip_only_reference.
    """
    df, vectors = load_tasks()
    synthetic = load_synthetic(synthetic_path, df) if synthetic_path is not None else None
    results_dir = RESULTS_DIR / ("text_model" if synthetic is not None else "sip_only_reference")
    model_file = MODEL_PATH if synthetic is not None else results_dir / "text_model.joblib"
    version = MODEL_VERSION
    synthetic_hash = None
    if synthetic is not None:
        synthetic_hash = hashlib.sha256(synthetic_path.read_bytes()).hexdigest()
        print(f"Adding {len(synthetic[0])} simulated tasks to Ridge training only.")
    print(f"Tasks: {len(df):,}   Assignees: {df.person_id.nunique()}   Overrun rate: {df.overrun.mean():.1%}\n")

    # Each assignee belongs to exactly one test fold. A contributor to a shared
    # task may still appear in training under another assignee. Pool the held-out
    # predictions so each real task contributes once to the final scores.
    cv_chances, cv_minutes = {}, {}
    for train, test in GroupKFold(n_splits=5).split(df, groups=df["person_id"]):
        chances, minutes = evaluate(df, vectors, train, test, synthetic)
        for store, results in [(cv_chances, chances), (cv_minutes, minutes)]:
            for name, values in results.items():
                store.setdefault(name, np.full(len(df), np.nan))[test] = values
    everyone = np.arange(len(df))
    cv_scores = score_table(df, everyone, cv_chances, cv_minutes)
    cv_gain, by_person = gain_over_estimate_only(df, everyone, cv_chances)
    show("MAIN RESULT: 5-fold cross-validation, held-out assignees", cv_scores, cv_gain)

    # Put all estimates on the cutoff date in the test set, even if ties change
    # its size. Exclude earlier estimates whose outcomes were still unknown.
    cutoff = df["start_time"].quantile(0.8)
    test = np.flatnonzero(df["start_time"] >= cutoff)
    train = np.flatnonzero((df["start_time"] < cutoff) & (df["known_time"] < cutoff))
    time_chances, time_minutes = evaluate(df, vectors, train, test, synthetic)
    time_scores = score_table(df, test, time_chances, time_minutes)
    time_gain, _ = gain_over_estimate_only(df, test, time_chances)
    show(f"SECOND VIEW: results known before {cutoff:%Y-%m-%d} -> newest 20%  (train {len(train):,}, "
         f"test {len(test):,}, {len(df) - len(train) - len(test)} left out: result not yet known)",
         time_scores, time_gain)

    # Check calibration by comparing mean predicted and observed overrun rates
    # within each group. Tied probabilities can reduce the number of groups.
    predicted = pd.Series(cv_chances[FULL])
    groups = df.groupby(pd.qcut(predicted, 10, duplicates="drop"), observed=True)
    calibration = pd.DataFrame({
        "tasks": groups.size().values,
        "predicted": [predicted[rows.index].mean() for _, rows in groups],
        "actually_ran_over": groups["overrun"].mean().values,
    })
    print("CALIBRATION (two steps with description, cross-validation predictions)")
    print(calibration.to_string(index=False, formatters={"predicted": "{:.1%}".format,
                                                         "actually_ran_over": "{:.1%}".format}))

    # The app uses this comparison to choose the risk model. The rule uses point
    # estimates only, so passing does not establish statistical significance.
    passes = passed(cv_scores) and passed(time_scores)
    print(f"\nPASS RULE: held-out assignees {'passed' if passed(cv_scores) else 'failed'}, "
          f"time split {'passed' if passed(time_scores) else 'failed'} -> "
          f"description {'HELPS' if passes else 'does NOT pass'}")

    scores = pd.concat([cv_scores.assign(test="held-out assignees"), time_scores.assign(test="time split")])
    gains = pd.DataFrame([dict(test="held-out assignees", **cv_gain), dict(test="time split", **time_gain)])
    results_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(results_dir / "scores.csv", index=False, float_format="%.6f")
    gains.to_csv(results_dir / "gain.csv", index=False, float_format="%.6f")
    by_person.to_csv(results_dir / "gain_by_assignee.csv", float_format="%.6f")
    calibration.to_csv(results_dir / "calibration.csv", index=False, float_format="%.6f")
    if synthetic is not None:
        # Define "short" using the developer's estimate, which was available before
        # work began. Keep the count alongside the error because this sample is small.
        short_scores = []
        for split, idx, predictions in (
            ("held-out assignees", everyone, cv_minutes),
            ("time split", test, time_minutes),
        ):
            real = df.iloc[idx]
            short = real.estimate_min.to_numpy() < 15
            for method in (BASELINE, REAL_ONLY, FULL):
                errors = np.abs(predictions[method][short] - real.actual_min.to_numpy()[short])
                short_scores.append(dict(
                    test=split,
                    method=method,
                    tasks=len(errors),
                    median_error_min=np.median(errors) if len(errors) else np.nan,
                ))
        pd.DataFrame(short_scores).to_csv(results_dir / "under_15_minutes.csv", index=False, float_format="%.6f")
    print(f"Saved evaluation on real SiP tasks under {results_dir}/")

    # Refit after evaluation. Ridge can use synthetic times. The logistic
    # models use all real SiP outcomes. Save the measured held-out errors with the fit.
    minutes_model, overrun_step = fit_two_steps(df, vectors, synthetic=synthetic)
    baseline = new_logreg().fit(np.log(df[["estimate_min"]].values), df["overrun"])
    if synthetic is not None:
        # This version identifies the fits, the pass decision, the synthetic file and the ordered real tickets.
        fit_id = joblib.hash((minutes_model, overrun_step, baseline, passes, synthetic_hash, fingerprint(df)))
        version = f"sip-text-aug1-{fit_id[:12]}"
    typical_miss = cv_scores.set_index("method")["median_error_min"]
    penalty = minutes_model[-1].alpha_ if synthetic is None else minutes_model[-1].alpha
    print(f"Penalty chosen by the minutes model: {penalty:g}")
    model_file.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "minutes_model": minutes_model,
        "overrun_step": overrun_step,
        "baseline": baseline,
        "passes": passes,
        "version": version,
        "scores": scores.to_dict("records"),
        "gain": gains.to_dict("records"),
        # Both errors are relative to the actual minutes of held-out assignees.
        "minutes_miss": {"model": float(typical_miss[FULL]), "estimate": float(typical_miss[BASELINE])},
        "tasks": len(df),
        "data_fingerprint": fingerprint(df),
        "synthetic_training_tasks": 0 if synthetic is None else len(synthetic[0]),
        "duration_training_tasks": int(minutes_model[0].n_samples_seen_),
        "synthetic_csv_sha256": synthetic_hash,
    }
    # Write beside the target so replacement is atomic. A failed save leaves the
    # previous bundle available to the app.
    with NamedTemporaryFile(dir=model_file.parent, delete=False) as output:
        temporary_model = Path(output.name)
    try:
        joblib.dump(bundle, temporary_model)
        temporary_model.replace(model_file)
    finally:
        temporary_model.unlink(missing_ok=True)
    print(f"Saved {model_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    data_choice = parser.add_mutually_exclusive_group()
    data_choice.add_argument(
        "--synthetic", type=Path, default=SYNTHETIC_PATH,
        help="Training-only synthetic CSV (default: data/synthetic_tasks.csv).",
    )
    data_choice.add_argument(
        "--sip-only", action="store_true",
        help="Fit a real-only reference outside the live model path.",
    )
    args = parser.parse_args()
    main(None if args.sip_only else args.synthetic)
