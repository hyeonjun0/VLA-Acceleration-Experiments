"""Summarize paired time, success, and realized speed choices for the carry comparison."""

from statistics import mean

from .drawer_carry_intervention_report import paired_summary
from .drawer_mark_carry_comparison import GRIDS, OUT, TICK_RATES, dest
from .drawer_report import read, write_table


def contrast(split, records, ref, arm):
    rows = [r["arms"] for r in records]
    common = [
        r[ref]["seconds"] - r[arm]["seconds"]
        for r in rows
        if r[ref]["mark_success"] and r[arm]["mark_success"]
    ]
    stats = paired_summary(
        [
            dict(
                layout=r["case"]["layout"],
                style=r["case"]["style"],
                **{name + "_ok": int(r["arms"][name]["mark_success"]) for name in {ref, arm}},
            )
            for r in records
        ],
        arm,
        ref,
    )
    return dict(
        split=split,
        n=len(records),
        **stats,
        common_success=len(common),
        common_mean_saved_s=mean(common) if common else None,
    )


def summarize():
    design = read(OUT / "design.json")
    rows, paired, contrasts, groups = [], [], [], []
    for split, cases in design["cohorts"].items():
        records = [read(dest(split, case)) for case in cases]
        for case, record in zip(cases, records, strict=True):
            if record["case"] != case or set(record["arms"]) != set(GRIDS):
                raise ValueError(f"Invalid case {split}/{case}")
            for name in GRIDS:
                arm = record["arms"][name]
                ticks = arm["carry_ticks_by_rate"]
                if not {r for r, t in zip(TICK_RATES, ticks, strict=True) if t} <= set(
                    GRIDS[name]
                ) or arm["mark_success"] != (arm["official_success"] and arm["distance_m"] <= 0.05):
                    raise ValueError("Invalid logged action or outcome")
                paired.append(
                    dict(
                        split=split,
                        episode=case["episode"],
                        layout=case["layout"],
                        style=case["style"],
                        seed=case["seed"],
                        policy=name,
                        success=int(arm["mark_success"]),
                        placed=int(arm["official_success"]),
                        seconds=arm["seconds"],
                        error_m=arm["distance_m"],
                        **{f"carry_ticks_{r}": t for r, t in zip(TICK_RATES, ticks, strict=True)},
                    )
                )
        for name in GRIDS:
            arms = [r["arms"][name] for r in records]
            ok = [r for r in arms if r["mark_success"]]
            delta = contrast(split, records, "fixed_100", name)
            totals = list(map(sum, zip(*(r["carry_ticks_by_rate"] for r in arms), strict=True)))
            rows.append(
                dict(
                    split=split,
                    policy=name,
                    n=len(cases),
                    success=len(ok),
                    success_pct=100 * len(ok) / len(cases),
                    success_mean_s=mean(a["seconds"] for a in ok),
                    common_success=delta["common_success"],
                    saved_vs_100_s=delta["common_mean_saved_s"],
                    gains_vs_100=delta["gains"],
                    losses_vs_100=delta["losses"],
                    carry_reached=sum(bool(sum(r["carry_ticks_by_rate"])) for r in arms),
                    mean_fast_ticks=sum(totals[1:]) / len(cases),
                    **{f"carry_ticks_{r}": t for r, t in zip(TICK_RATES, totals, strict=True)},
                )
            )
            contrasts.append(delta)
            if name != "fixed_105":
                contrasts.append(contrast(split, records, "fixed_105", name))
        comparisons = [("fasal_two_105", "fasal_six_105"), ("fasal_two_110", "fasal_three_110")]
        for cap in ("105", "110"):
            for baseline in ("sail", "robopace"):
                comparisons.append((baseline + "_" + cap, "fasal_two_" + cap))
                if cap == "110":
                    comparisons.append((baseline + "_" + cap, "fasal_three_" + cap))
        for ref, arm in comparisons:
            contrasts.append(contrast(split, records, ref, arm))
        for label, success110 in [("both_fixed_success", True), ("only_fixed_105_success", False)]:
            subset = [
                r
                for r in records
                if r["arms"]["fixed_105"]["mark_success"]
                and r["arms"]["fixed_110"]["mark_success"] == success110
            ]
            for name in (
                "fixed_105",
                "fixed_110",
                "fasal_three_110",
                "fasal_two_110",
                "sail_110",
                "robopace_110",
            ):
                ok = [r for r in subset if r["arms"][name]["mark_success"]]
                diffs = [r["arms"]["fixed_105"]["seconds"] - r["arms"][name]["seconds"] for r in ok]
                groups.append(
                    dict(
                        split=split,
                        subset=label,
                        policy=name,
                        n=len(subset),
                        success=len(ok),
                        scenes_used_110=sum(
                            r["arms"][name]["carry_ticks_by_rate"][-1] > 0 for r in subset
                        ),
                        common_mean_saved_vs_105_s=mean(diffs) if diffs else None,
                    )
                )
    for name, table in [
        ("summary", rows),
        ("paired", paired),
        ("contrasts", contrasts),
        ("subgroups", groups),
    ]:
        write_table(OUT / f"{name}.csv", table)


if __name__ == "__main__":
    summarize()
