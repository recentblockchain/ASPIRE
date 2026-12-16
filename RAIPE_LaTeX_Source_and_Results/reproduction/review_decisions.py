"""Compare module alerts under two label sources and three prevalence thresholds.

From the reproduction directory, run: python review_decisions.py
Inputs: the accompanying RAIPE.ipynb, reproduce.py and results/module_runs.csv.
Outputs: matched module and run CSVs in results/, vector PDF and PNG in ../figures/.
Each fresh population forms one replication. Seed 42 is kept separate in summaries.
"""
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from reproduce import generate, model_from_notebook


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE.parent / "figures"
NOTEBOOK = HERE / "RAIPE.ipynb"
EXPECTED_SHA = "49377c8a18444c40ea8a469f93d924a230b5e65319e157f02a60a2fdf8106d8a"
REFERENCE_SEED = 42
REPEAT_SEEDS = [271828 + 1000 * index for index in range(200)]
RULES = {
    "reference_17_5": ("reference_positives", .175),
    "reference_20": ("reference_positives", .20),
    "reference_22_5": ("reference_positives", .225),
    "detector_20": ("detector_positives", .20),
}


def module_counts(model, seed):
    """Reconstruct the published simulation's actual label, accuracy and detector draws."""
    data = generate(model, seed)
    settings = model["SYSTEMS"]["Proposed RAIPE"]
    draws = np.random.default_rng(seed + 100).random((6, len(data)), dtype=np.float32)
    labels = data.misconception.to_numpy(dtype=bool)
    prediction_threshold = np.where(labels, settings["recall"], settings["false_positive"])
    predicted = draws[5] < prediction_threshold
    mismatch = np.maximum(data.difficulty.to_numpy() - data.proficiency.to_numpy(), 0)
    probability = settings["accuracy"] - .10 * mismatch + settings["adaptivity"] * mismatch
    correct = draws[0] < np.clip(probability, .01, .999)
    counts = data.assign(predicted=predicted, correct=correct).groupby("module").agg(
        n=("module", "size"),
        reference_positives=("misconception", "sum"),
        detector_positives=("predicted", "sum"),
        correct=("correct", "sum"),
    )
    counts.insert(0, "seed", seed)
    counts["accuracy"] = counts.correct / counts.n
    for source in ("reference", "detector"):
        counts[source + "_prevalence"] = counts[source + "_positives"] / counts.n
    for key, (count_field, threshold) in RULES.items():
        counts[key] = (counts.n >= 30) & ((counts.accuracy < .90) | (counts[count_field] / counts.n > threshold))
    return counts.reset_index()


def check_against_published(data):
    """Compare independently reconstructed draws with each original 200-run module output."""
    base = pd.read_csv(RESULTS / "module_runs.csv")
    merged = data.merge(base, on=["seed","module"], how="outer", validate="one_to_one",
                        indicator=True, suffixes=("", "_original"))
    assert len(merged) == 2000 and merged["_merge"].eq("both").all()
    assert merged.reference_20.eq(merged.review_flag).all()
    np.testing.assert_allclose(merged.reference_prevalence, merged.misconception_rate, atol=1e-14, rtol=0)
    np.testing.assert_allclose(merged.accuracy, merged.accuracy_original, atol=1e-14, rtol=0)
    # The true reference flags and the detector outputs follow separate code paths.
    assert not merged.reference_20.equals(merged.detector_20)


def summarize(data):
    runs = data.loc[data.seed.ne(REFERENCE_SEED)].copy()
    check_against_published(runs)
    groups = runs.groupby("module", sort=True)
    module = groups[list(RULES)].sum()
    module.insert(0, "populations", groups.size())
    assert module.populations.eq(len(REPEAT_SEEDS)).all()

    ref, det = runs.reference_20, runs.detector_20
    runs["neither"] = ~ref & ~det
    runs["reference_only"] = ref & ~det
    runs["detector_only"] = ~ref & det
    runs["both"] = ref & det
    categories = ["neither", "reference_only", "detector_only", "both"]
    paired = runs.groupby("module", sort=True)[categories].sum()
    paired.insert(0, "module_populations", groups.size())
    paired.loc["All"] = paired.sum()
    assert paired[categories].sum(axis=1).eq(paired.module_populations).all()

    by_run = runs.groupby("seed", sort=True)[list(RULES)+categories].sum()
    by_run["difference_detector_minus_reference"] = by_run.detector_20 - by_run.reference_20
    occupancy_rows = []
    expected_occupancy = {
        "reference_17_5": [0, 25, 160, 15],
        "reference_20": [39, 147, 14, 0],
        "detector_20": [0, 92, 107, 1],
        "reference_22_5": [190, 10, 0, 0],
    }
    for rule, fixed_counts in expected_occupancy.items():
        number_flagged = by_run[rule]
        occupancy = number_flagged.value_counts().reindex(range(4), fill_value=0)
        assert number_flagged.le(3).all() and occupancy.tolist() == fixed_counts
        assert occupancy.sum() == len(REPEAT_SEEDS)
        assert number_flagged.sum() == module[rule].sum()
        weighted_mean = np.dot(occupancy.index.to_numpy(), occupancy.to_numpy()) / len(REPEAT_SEEDS)
        assert np.isclose(weighted_mean, number_flagged.mean())
        row = {"rule": rule, "populations": len(REPEAT_SEEDS)}
        row.update({f"populations_with_{n}_modules": int(occupancy[n]) for n in range(4)})
        row["total_alerts"] = int(number_flagged.sum())
        row["mean_alerts_per_population"] = number_flagged.mean()
        occupancy_rows.append(row)
    pd.DataFrame(occupancy_rows).to_csv(RESULTS / "review_count_distribution.csv", index=False)
    data.to_csv(RESULTS / "review_module_by_run.csv", index=False)
    data.loc[data.seed.eq(REFERENCE_SEED)].to_csv(RESULTS / "review_seed42.csv", index=False)
    module.to_csv(RESULTS / "review_frequency_counts.csv")
    paired.to_csv(RESULTS / "review_paired_counts.csv", index_label="module")
    by_run.to_csv(RESULTS / "review_run_counts.csv")

    # Integration checks against hand-inspected reference cells and the referee rerun.
    single = data.loc[data.seed.eq(REFERENCE_SEED)].set_index("module")
    assert (single.loc[10, ["n","reference_positives","detector_positives","correct"]].tolist()
            == [1971, 385, 426, 1881])
    assert paired.loc["All", categories].tolist() == [1691, 0, 134, 175]
    assert module[list(RULES)].sum().tolist() == [390, 175, 10, 309]
    return module


def draw_counts(ax, values, labels, cmap, title, show_module_labels=True):
    """Each colored cell displays its raw count and its percentage of 200 populations."""
    population_count = len(REPEAT_SEEDS)
    ax.imshow(values, vmin=0, vmax=population_count, cmap=cmap, aspect="auto", interpolation="nearest")
    ax.set_title(title, fontsize=11, fontweight="semibold", loc="left", pad=13, color="#172f3a")
    ax.set_xticks(range(len(labels)), labels=labels, fontsize=10)
    ax.xaxis.tick_top()
    ax.set_yticks(range(3), labels=["Module 8","Module 9","Module 10"] if show_module_labels else [""]*3,
                  fontsize=10)
    ax.tick_params(length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for col in np.arange(.5,len(labels)-.5,1):
        ax.axvline(col, color="white", linewidth=3)
    for row in (.5, 1.5):
        ax.axhline(row, color="white", linewidth=3)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            n = int(values[row, column])
            foreground = "white" if n >= 105 else "#122f40"
            ax.text(column, row-.105, str(n), ha="center", va="center", color=foreground, fontsize=13,
                    fontweight="bold")
            ax.text(column, row+.175, f"{100*n/population_count:g}%", ha="center", va="center",
                    color=foreground, fontsize=9)


def make_figure(counts):
    mpl_settings = {"font.family":"DejaVu Sans", "pdf.fonttype":42, "svg.fonttype":"none"}
    cmap = LinearSegmentedColormap.from_list("review_count",["#f0f4f5", "#a2c5ce", "#42788b", "#133d52"])
    with plt.rc_context(mpl_settings):
        fig, (left, right) = plt.subplots(1,2,figsize=(8.7,2.7), gridspec_kw={"width_ratios":[2.15,3]})
        fig.subplots_adjust(left=.095, right=.995, bottom=.025, top=.75, wspace=.135)
        selection = counts.loc[[8,9,10]]
        draw_counts(left, selection[["reference_20", "detector_20"]].to_numpy(), ["Generator", "Detector"],
                    cmap, "(a) Label source at 20%")
        draw_counts(right, selection[["reference_17_5", "reference_20", "reference_22_5"]].to_numpy(),
                    ["17.5%","20%","22.5%"], cmap, "(b) Threshold with generator labels", False)
        for kind in ("pdf","png"):
            fig.savefig(FIGURES / ("review_decisions."+kind), dpi=300, bbox_inches="tight", pad_inches=.06)
        plt.close(fig)


def main():
    if hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest() != EXPECTED_SHA:
        raise ValueError("Use the RAIPE notebook distributed with this article.")
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    model = model_from_notebook(NOTEBOOK)
    frames = [module_counts(model, seed) for seed in [REFERENCE_SEED]+REPEAT_SEEDS]
    counts = summarize(pd.concat(frames, ignore_index=True))
    make_figure(counts)
    print(counts.to_string())
    print("Verified the matched label-source and threshold results for seed 42 and 200 further populations.")


if __name__ == "__main__":
    main()
