"""Compare replay_probe runs against a reference run and report sensitivity.

Steps, in order::

    python compare.py pairs OUT REF OTHER [OTHER ...]
    # pass 2: replay_probe.py ... --label REF   --only OUT/pairs/REF.json   --save-full
    #         replay_probe.py ... --label OTHER --only OUT/pairs/OTHER.json --save-full
    python compare.py analyse OUT REF OTHER [OTHER ...] --report DIR
        [--example OTHER:RECIPE:ITEM ...]
    python compare.py figures DIR
    python compare.py examples OUT REF --report DIR --example OTHER:RECIPE:ITEM

``pairs`` compares pass-1 digests on the items both runs hold. It writes
``OUT/pairs/OTHER.json`` and their union ``OUT/pairs/REF.json``, so one pass-2
run of REF serves every comparison.

``analyse`` reads the pass-2 arrays and writes to ``DIR``: ``summary.csv``
(per recipe and axis), ``values.csv`` (per item), ``params.csv`` (per differing
parameter field), ``errors.csv``, ``environments.md``, ``sensitivity.md`` and
the figures ``sensitivity_heatmap.png``, ``parameter_drift.png`` and
``example_OTHER_RECIPE.png``. ``figures DIR`` redraws the first two from the CSVs; ``examples`` redraws example figures.

Needs pandas, matplotlib, scikit-image and tabulate; not the probe's packages.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from analysis import plots, reports, summary, values

ENVIRONMENT_FIELDS = [
    "machine",
    "cpu_model",
    "cv2_version",
    "cv2_cpu_features_line",
    "cv2_threads",
    "cv2_use_optimized",
]


def cmd_pairs(out: Path, ref_label: str, others: list[str]) -> None:
    """Write differing pairs per other run and their union for the reference.

    Parameters
    ----------
    out : Path
        Probe output directory.
    ref_label : str
        Reference run label.
    others : list of str
        Labels to compare against the reference.
    """
    ref = reports.load_report(out, ref_label)
    (out / "pairs").mkdir(exist_ok=True)
    union: set[tuple[str, str]] = set()
    for label in others:
        pairs = reports.differing_pairs(
            reports.compare_digests(ref, reports.load_report(out, label))
        )
        union.update(map(tuple, pairs))
        (out / "pairs" / f"{label}.json").write_text(json.dumps(pairs))
        print(f"{ref_label} vs {label}: {len(pairs)} differing pairs")
    (out / "pairs" / f"{ref_label}.json").write_text(json.dumps(sorted(union)))


def environment_table(out: Path, labels: list[str]) -> pd.DataFrame:
    """Tabulate the software and hardware facts each run recorded.

    Parameters
    ----------
    out : Path
        Probe output directory.
    labels : list of str
        Run labels, reference first.

    Returns
    -------
    pandas.DataFrame
        One row per run.
    """
    rows = {}
    for label in labels:
        env = reports.load_report(out, label)["environment"]
        rows[label] = {
            **{field: env[field] for field in ENVIRONMENT_FIELDS},
            "numpy": env["packages"]["numpy"],
            "numpy_cpu_features": len(env["numpy_cpu_features"]),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def cmd_analyse(
    out: Path, ref_label: str, others: list[str], report: Path, examples: list[str]
) -> None:
    """Measure every axis, then write tables and figures.

    Parameters
    ----------
    out : Path
        Probe output directory with pass-1 and pass-2 results.
    ref_label : str
        Reference run label.
    others : list of str
        Labels of the axes to compare, in display order.
    report : Path
        Directory for tables and figures.
    examples : list of str
        ``OTHER:RECIPE:ITEM`` pairs to draw as example difference figures.
    """
    report.mkdir(parents=True, exist_ok=True)
    ref = reports.load_report(out, ref_label)
    per_axis, value_frames, param_frames = {}, [], []
    for label in others:
        comparison = reports.compare_digests(ref, reports.load_report(out, label))
        pairs = reports.differing_pairs(comparison)
        measured, fields = values.measure(out, ref_label, label, pairs)
        per_axis[label] = summary.recipe_summary(comparison, measured)
        value_frames.append(measured.assign(axis=label))
        param_frames.append(fields.assign(axis=label))

    long = summary.combine(per_axis)
    ranked = summary.rank_recipes(long)
    changing = [r for r in ranked if long.loc[long["recipe"] == r, "differing"].any()]
    stable = sorted(set(ranked) - set(changing))
    long.to_csv(report / "summary.csv", index=False)
    pd.concat(value_frames).to_csv(report / "values.csv", index=False)
    fields = pd.concat(param_frames)
    fields.to_csv(report / "params.csv", index=False)
    errors = reports.digest_table(ref).dropna(subset=["error"])
    errors.to_csv(report / "errors.csv", index=False)
    environment_table(out, [ref_label, *others]).to_markdown(report / "environments.md")
    (report / "sensitivity.md").write_text(
        summary.markdown_table(long, changing)
        + f"\n\nIdentical on every axis ({len(stable)}): "
        + ", ".join(stable)
        + "\n"
    )

    draw_figures(report, long, fields)
    draw_examples(out, ref_label, report, examples)
    print(f"wrote {report}")


def draw_figures(report: Path, long: pd.DataFrame, fields: pd.DataFrame) -> None:
    """Draw the heatmap and parameter-drift figures from summary tables.

    Parameters
    ----------
    report : Path
        Directory for the PNG files.
    long : pandas.DataFrame
        Output of :func:`analysis.summary.combine`.
    fields : pandas.DataFrame
        Differing parameter fields over all axes.
    """
    ranked = summary.rank_recipes(long)
    changing = [r for r in ranked if long.loc[long["recipe"] == r, "differing"].any()]
    plots.sensitivity_heatmaps(long, changing, report / "sensitivity_heatmap.png")
    numeric = fields.dropna(subset=["max_rel"]) if "max_rel" in fields else fields
    if not numeric.empty:
        plots.parameter_drift(numeric, report / "parameter_drift.png")


def draw_examples(out: Path, ref_label: str, report: Path, examples: list[str]) -> None:
    """Draw one reference-versus-other difference figure per example.

    Parameters
    ----------
    out : Path
        Probe output directory with pass-2 replays.
    ref_label : str
        Reference run label.
    report : Path
        Directory for ``example_OTHER_RECIPE.png`` files.
    examples : list of str
        ``OTHER:RECIPE:ITEM`` specifications.
    """
    for spec in examples:
        label, recipe, item = spec.split(":")
        plots.example_difference(
            values.load_replay(out / ref_label, recipe, item),
            values.load_replay(out / label, recipe, item),
            f"{recipe}, {item}: {ref_label} vs {label}",
            report / f"example_{label}_{recipe}.png",
        )


def cmd_figures(report: Path) -> None:
    """Redraw figures from the CSV files an earlier ``analyse`` wrote.

    Parameters
    ----------
    report : Path
        Directory holding ``summary.csv`` and ``params.csv``.
    """
    long = pd.read_csv(report / "summary.csv")
    long["axis"] = pd.Categorical(
        long["axis"], categories=long["axis"].unique(), ordered=True
    )
    draw_figures(report, long, pd.read_csv(report / "params.csv"))
    print(f"redrew figures in {report}")


def main() -> None:
    """Parse arguments and run one step."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = parser.add_subparsers(dest="command", required=True)
    for name in ("pairs", "analyse"):
        step = steps.add_parser(name)
        step.add_argument("out", type=Path)
        step.add_argument("ref")
        step.add_argument("others", nargs="+")
    analyse = steps.choices["analyse"]
    analyse.add_argument("--report", type=Path, required=True)
    analyse.add_argument(
        "--example", action="append", default=[], metavar="OTHER:RECIPE:ITEM"
    )
    steps.add_parser("figures").add_argument("report", type=Path)
    examples = steps.add_parser("examples")
    examples.add_argument("out", type=Path)
    examples.add_argument("ref")
    examples.add_argument("--report", type=Path, required=True)
    examples.add_argument(
        "--example", action="append", required=True, metavar="OTHER:RECIPE:ITEM"
    )
    args = parser.parse_args()
    if args.command == "pairs":
        cmd_pairs(args.out, args.ref, args.others)
    elif args.command == "analyse":
        cmd_analyse(args.out, args.ref, args.others, args.report, args.example)
    elif args.command == "figures":
        cmd_figures(args.report)
    else:
        draw_examples(args.out, args.ref, args.report, args.example)


if __name__ == "__main__":
    main()
