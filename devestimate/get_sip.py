"""Build data/sip_tasks.csv from SiP with python -m devestimate.get_sip.

SiP is licensed CC BY-NC-ND 4.0. Keep the raw and cleaned files local.
Jones & Cullum, "A conversation around the analysis of the SiP effort
estimation dataset", arXiv:1901.01621.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
import urllib.request

import pandas as pd

from . import DATA_DIR

SOURCE = "https://raw.githubusercontent.com/Derek-Jones/SiP_dataset/master/"
TASK_FILE = "Sip-task-info.csv"
DATE_FILE = "est-act-dates.csv"
FINISHED = ["FINISHED", "COMPLETED", "RELEASED"]
DATE_FORMAT = "%d-%b-%y"


def download(raw_dir: Path) -> None:
    """Download missing SiP CSVs into raw_dir and reuse existing copies.

    Stage each file beside its destination so an interrupted download cannot
    be mistaken for a complete file on the next run.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in (TASK_FILE, DATE_FILE):
        target = raw_dir / name
        if target.exists():
            continue
        print("Downloading", name)
        with TemporaryDirectory(dir=raw_dir) as staging:
            temporary = Path(staging) / name
            urllib.request.urlretrieve(SOURCE + name, temporary)
            temporary.replace(target)


def prepare_tasks(raw_dir: Path) -> pd.DataFrame:
    """Return one row per usable finished task from the two cached SiP files.

    Durations are active minutes. The assignee identifies the group used for
    evaluation, even when multiple developers contributed to the recorded time.
    Rows are ordered by estimate date, assignee and task ID for embedding.
    """
    # Read as cp1252 to preserve curly quotes and dashes in task descriptions.
    rows = pd.read_csv(raw_dir / TASK_FILE, encoding="cp1252")
    dates = pd.read_csv(raw_dir / DATE_FILE, encoding="cp1252").drop_duplicates("TaskNumber")

    # HoursActual covers the whole task, which can have several developer rows.
    # A solo task has one recorded developer and that developer is the assignee.
    developers = rows.groupby("TaskNumber")["DeveloperID"].agg(["nunique", "first"])
    tasks = rows.drop_duplicates("TaskNumber").merge(dates, on="TaskNumber", how="left")
    tasks["solo"] = (
        (tasks["TaskNumber"].map(developers["nunique"]) == 1)
        & (tasks["TaskNumber"].map(developers["first"]) == tasks["AssignedToID"])
    )
    for column in ["EstimateOn", "CompletedOn"]:
        tasks[column] = pd.to_datetime(tasks[column], format=DATE_FORMAT, errors="coerce")

    # Count each exclusion once. Positive durations are required for log features
    # and targets, and both dates are needed for the chronological evaluation.
    print(f"raw rows: {len(rows):,}   unique tasks: {len(tasks):,}")
    filters = {
        "unfinished or cancelled": tasks["StatusCode"].isin(FINISHED),
        "missing a date": tasks["EstimateOn"].notna() & tasks["CompletedOn"].notna(),
        "missing or nonpositive hours": (tasks["HoursEstimate"] > 0) & (tasks["HoursActual"] > 0),
        "missing description": tasks["Summary"].fillna("").astype(str).str.strip().ne(""),
    }
    keep = pd.Series(True, index=tasks.index)
    for reason, valid in filters.items():
        print(f"  removed, {reason}: {(keep & ~valid).sum():,}")
        keep &= valid
    tasks = tasks.loc[keep]

    # The time split uses the estimate date for inputs and the completion date
    # for outcomes. Ties count as within the estimate.
    clean = pd.DataFrame({
        "task_id": tasks["TaskNumber"],
        "person_id": tasks["AssignedToID"],
        "project_id": tasks["ProjectCode"],
        "start_time": tasks["EstimateOn"],
        "known_time": tasks["CompletedOn"],
        "estimate_min": (tasks["HoursEstimate"] * 60).round(4),
        "actual_min": (tasks["HoursActual"] * 60).round(4),
        "description": tasks["Summary"].astype(str).str.strip(),
        "category": tasks["Category"],
        "subcategory": tasks["SubCategory"],
        "solo": tasks["solo"].astype(int),
        "overrun": (tasks["HoursActual"] > tasks["HoursEstimate"]).astype(int),
    })
    return clean.sort_values(["start_time", "person_id", "task_id"], ignore_index=True)


def main() -> None:
    """Write the training CSV and report filtering counts and time ranges."""
    raw_dir = DATA_DIR / "raw" / "SiP"
    download(raw_dir)
    clean = prepare_tasks(raw_dir)
    clean.to_csv(DATA_DIR / "sip_tasks.csv", index=False)

    ties = (clean.actual_min == clean.estimate_min).sum()
    solo_dev = clean[(clean.category == "Development") & (clean.solo == 1)]
    print(f"tasks kept: {len(clean):,}  people: {clean.person_id.nunique()}  projects: {clean.project_id.nunique()}")
    print(f"overrun rate (actual > estimate): {clean.overrun.mean():.1%}   exact ties: {ties:,}")
    print(f"solo development tasks: {len(solo_dev):,}  ({solo_dev.overrun.mean():.1%} overrun)")
    print(f"date range: {clean.start_time.min():%Y-%m-%d} to {clean.start_time.max():%Y-%m-%d}")
    print(f"median estimate: {clean.estimate_min.median():g} min   "
          f"estimates of 10 min or less: {(clean.estimate_min <= 10).sum()}")


if __name__ == "__main__":
    main()
