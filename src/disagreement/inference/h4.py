"""H4: the pre-specified selection-rule comparison and its secondary backtesting extension (descriptive only).

Pre-specified in docs/pre_analysis_plan.md, "H4". Two separate analyses on the 480 OOS formation months:

* **Comparison** (conditional observed-outcome comparison, not a portfolio return). Long leg: signal decile 10
  (saved bins 19-20); short leg: decile 1 (bins 1-2). Variants: no filter, and three filters each removing
  k = floor(phi n_leg) stocks per leg, phi in {1/3 (primary), 0.2, 0.5}: the highest CD^B, the highest
  realized_volatility (-RealizedVol, the raw value of the H2 controls) and the lowest |S^c|. Ties in priority
  are broken by ascending PERMNO; a missing characteristic is not eligible for removal (removals are counted).
  A leg's statistic is the mean of the finite ret_next of its holdings; nothing is imputed. A month enters the
  common series only if every leg of every variant has at least MIN_FINITE finite returns; the other months keep
  their calendar position (Bartlett HAC at L = 6). Per variant: long-short mean, HAC interval, Sharpe ratio;
  per filter: the paired difference against no filter.
* **Backtesting extension** (hypothetical close-to-close sensitivity, not executable). Portfolios: no filter
  and the three filters at phi = 1/3. Equal weights 1 / n_leg fixed at formation, never renormalised; a missing
  return is set to 0% or -100% (two scenarios, not bounds). One-way turnover per leg 0.5 sum |w - w~| against the
  previous weights drifted by their returns, carried across years (0.5 at the opening; reopening convention: a leg
  whose drifted value is not positive carries nothing, so its next formation costs 0.5, flagged; returns are
  unaffected); cost 2 c TO per leg, c in {10, 25, 50} bp, and f / 12 on the short notional, f in {0, 1, 2}%; both
  legs carry the full wealth (gross leverage 2). Wealth and drawdown compound from 1 and stop at the first
  nonpositive wealth, that month's return included and reported. Mean, volatility and Sharpe use all 480 monthly
  returns as hypothetical per-unit-notional returns, not continuing wealth; paired net differences against no
  filter with the HAC at L = 6.

Inputs per OOS year: conditional disagreement, H2 controls (raw realized volatility, provenance checked by
``load_h2_controls``) and target, validated by ``assemble_inference_year``; no complete-case restriction. The
published H1-H3 inference and H1 robustness are verified first, not modified. Published to ``data/diagnostics/h4/``
(never replaced; aggregate and monthly tables only, no holding), staged and renamed, the marker written last.

Command line: ``python -m disagreement.inference.h4 [--execute]``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sys
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from disagreement.controls import h2
from disagreement.controls.h2 import load_h2_controls
from disagreement.data.config import DEFAULT_CONFIG, DEFAULT_DATA_DIR, DataPaths
from disagreement.data.validation import KEY, DataValidationError
from disagreement.inference import robustness
from disagreement.inference.fama_macbeth import HAC_LAG
from disagreement.inference.inputs import CD, _keyed, assemble_inference_year, load_target
from disagreement.inference.orchestrate import _validated_grid, baseline_calendar
from disagreement.inference.output import (
    MANIFEST,
    SUMMARY,
    PublicationError,
    _dumps,
    _hashes,
    _portable,
    check_destination,
    check_inputs,
    sha256,
    verify_published,
    year_inputs,
)
from disagreement.inference.output import default_output_dir as inference_dir
from disagreement.inference.series import Inference, MonthlySeries, infer
from disagreement.signals import conditional
from disagreement.walkforward.calendar import month_range

LEGS = {"long": (19, 20), "short": (1, 2)}  # deciles 10 and 1 of the 20 saved signal bins
FILTERS = {  # filter -> (characteristic, remove the highest values)
    "disagreement": (CD, True),
    "volatility": ("realized_volatility", True),
    "signal_extremity": ("signal_extremity", False),
}
INTENSITIES = {"1/3": Fraction(1, 3), "0.2": Fraction(1, 5), "0.5": Fraction(1, 2)}  # exact floor(phi n)
UNFILTERED = "unfiltered"
VARIANTS = (UNFILTERED, *(f"{f}@{p}" for f in FILTERS for p in INTENSITIES))
MIN_FINITE = 20
PORTFOLIOS = (UNFILTERED, *(f"{f}@1/3" for f in FILTERS))
SCENARIOS = {"missing_0": 0.0, "missing_minus_100": -1.0}
COSTS_BP = (10, 25, 50)
FEES = (0.0, 0.01, 0.02)
CASES = (("gross", None, None), *((f"c{c}_f{f:g}", c, f) for c in COSTS_BP for f in FEES))
OUTPUT_FILES = ("comparison.csv", "comparison_coverage.csv", "comparison_monthly.csv", "backtest.csv",
                "backtest_paired.csv", "backtest_monthly.csv")
MEANING = ("H4 selection-rule comparison (conditional observed-outcome, not a portfolio return) and its secondary "
           "hypothetical close-to-close backtesting extension under assumed costs; descriptive, no verdict")
METADATA = {
    "legs": {leg: list(bins) for leg, bins in LEGS.items()},
    "filters": {f: {"characteristic": c, "removes": "highest" if hi else "lowest"} for f, (c, hi) in FILTERS.items()},
    "intensities": list(INTENSITIES), "primary_intensity": "1/3", "tie_break": "ascending permno",
    "min_finite_returns": MIN_FINITE, "lag": HAC_LAG, "outcome": "ret_next",
    "backtest": {"portfolios": list(PORTFOLIOS), "scenarios": SCENARIOS, "costs_bp": list(COSTS_BP),
                 "annual_borrow_fees": list(FEES), "gross_leverage": 2,
                 "undefined_drift": "reopening convention: nothing carried, next formation turnover 0.5",
                 "statistics": "all months as hypothetical per-unit-notional returns; wealth and drawdown stop "
                               "at the first nonpositive wealth, that month included"},
}


# ----------------------------------------------------------------------------------------------------------------
# Formation


@dataclass(frozen=True)
class Selection:
    """One leg of one variant in one month: holdings fixed at formation and their next-month returns."""

    permno: np.ndarray
    ret: np.ndarray  # ret_next, NaN where missing
    n_leg: int  # leg size before filtering
    k: int  # floor(phi n_leg), 0 without filter
    removed: int  # actual removals (fewer than k if too few finite characteristics)


def removal(leg: pd.DataFrame, column: str, highest: bool, k: int) -> np.ndarray:
    """PERMNOs of the k first finite values in priority order (highest or lowest first, then ascending PERMNO)."""
    values = leg[column].to_numpy(dtype="float64")
    finite = np.isfinite(values)
    order = pd.DataFrame({"key": -values[finite] if highest else values[finite],
                          "permno": leg["permno"].to_numpy()[finite]}).sort_values(["key", "permno"], kind="mergesort")
    return order["permno"].to_numpy()[:k]


def month_selections(rows: pd.DataFrame) -> dict[tuple[str, str], Selection]:
    """Every (variant, leg) of one month from all its members of U_t; ret_next plays no part in the selection."""
    rows = rows.assign(signal_extremity=np.abs(rows["centered_signal"].to_numpy(dtype="float64")))
    out = {}
    for leg, bins in LEGS.items():
        frame = rows[rows["signal_bin"].isin(bins)].sort_values("permno")
        n = len(frame)
        if n == 0:
            raise DataValidationError(f"the {leg} leg of a month is empty.")
        permno, ret = frame["permno"].to_numpy(), frame["ret_next"].to_numpy(dtype="float64")
        out[(UNFILTERED, leg)] = Selection(permno, ret, n, 0, 0)
        for name, (column, highest) in FILTERS.items():
            for label, phi in INTENSITIES.items():
                k = phi.numerator * n // phi.denominator
                keep = ~np.isin(permno, removal(frame, column, highest, k))
                out[(f"{name}@{label}", leg)] = Selection(permno[keep], ret[keep], n, k, int((~keep).sum()))
    return out


# ----------------------------------------------------------------------------------------------------------------
# Backtesting arithmetic


def rebalance(drifted: pd.Series, selection: Selection, missing: float) -> tuple[float, float, float, pd.Series]:
    """One leg at formation: (turnover, fixed-weight return over the next month, weight with a substituted return,
    drifted weights carried to the next formation; empty if the leg's drifted value is not positive, so the next
    formation reopens the leg at turnover 0.5)."""
    n = len(selection.permno)
    weights = pd.Series(1.0 / n, index=selection.permno)
    turnover = 0.5 * float(weights.sub(drifted, fill_value=0.0).abs().sum())
    observed = np.isfinite(selection.ret)
    ret = np.where(observed, selection.ret, missing)
    grown = weights.to_numpy() * (1.0 + ret)
    total = float(grown.sum())
    carried = pd.Series(grown / total, index=selection.permno) if total > 0 else pd.Series(dtype="float64")
    return turnover, float((weights.to_numpy() * ret).sum()), float((~observed).sum() / n), carried


def net_returns(long: np.ndarray, short: np.ndarray, to_long: np.ndarray, to_short: np.ndarray, cost_bp: float,
                fee: float) -> np.ndarray:
    """r_long - r_short - 2 c TO_long - 2 c TO_short - f / 12, relative to the wealth at formation."""
    c = cost_bp / 10_000
    return long - short - 2.0 * c * (to_long + to_short) - fee / 12.0


def wealth_path(returns: np.ndarray) -> tuple[float, float, int | None]:
    """(maximum drawdown, final wealth, index of the month where wealth stopped at <= 0 or None) from W_0 = 1."""
    wealth, peak, drawdown = 1.0, 1.0, 0.0
    for i, r in enumerate(returns):
        wealth *= 1.0 + r
        drawdown = max(drawdown, 1.0 - wealth / peak)
        if wealth <= 0:
            return drawdown, wealth, i
        peak = max(peak, wealth)
    return drawdown, wealth, None


def sharpe(values: np.ndarray) -> float | None:
    """Annualised Sharpe ratio: mean over population SD times sqrt(12); None for a constant series."""
    sd = float(np.std(values))
    return float(np.mean(values) / sd * np.sqrt(12.0)) if sd > 0 else None


# ----------------------------------------------------------------------------------------------------------------
# Run


@dataclass(frozen=True)
class H4Run:
    grid: np.ndarray
    monthly: pd.DataFrame  # comparison: one row per (month, variant, leg)
    eligible: np.ndarray  # common months of the comparison
    comparison: dict[str, Inference]  # variant long-short series and filter-minus-unfiltered differences
    backtest_monthly: pd.DataFrame  # one row per (month, portfolio, scenario)


def run_h4(grid: Iterable[int], years: Iterable[tuple[int, pd.DataFrame]]) -> H4Run:
    """Both analyses from validated yearly frames in calendar order (every grid month exactly once)."""
    months = _validated_grid(grid)
    rows, bt_rows, seen = [], [], []
    state = {(p, leg, s): pd.Series(dtype="float64") for p in PORTFOLIOS for leg in LEGS for s in SCENARIOS}
    for year, frame in years:
        for key, month_rows in frame.groupby("yyyymm", sort=True):
            month = int(key)  # type: ignore[arg-type]  # yyyymm is an integer column
            if month // 100 != year or month not in months or (seen and month <= seen[-1]):
                raise DataValidationError(f"{year}: month {month} is not the next grid month.")
            seen.append(month)
            selections = month_selections(month_rows)
            for (variant, leg), sel in selections.items():
                finite = np.isfinite(sel.ret)
                rows.append({"yyyymm": month, "variant": variant, "leg": leg, "n_leg": sel.n_leg, "k": sel.k,
                             "removed": sel.removed, "n_selected": len(sel.ret), "n_finite": int(finite.sum()),
                             "coverage": float(finite.mean()),
                             "leg_mean": float(sel.ret[finite].mean()) if finite.any() else np.nan})
            for portfolio in PORTFOLIOS:
                for scenario, missing in SCENARIOS.items():
                    row = {"yyyymm": month, "portfolio": portfolio, "scenario": scenario}
                    for leg in LEGS:
                        key = (portfolio, leg, scenario)
                        to, gross, miss, state[key] = rebalance(state[key], selections[(portfolio, leg)], missing)
                        row |= {f"gross_{leg}": gross, f"turnover_{leg}": to, f"missing_weight_{leg}": miss,
                                f"drift_undefined_{leg}": state[key].empty}  # nothing carried to the next month
                    bt_rows.append(row)
    if seen != months:
        raise DataValidationError(f"the input months do not cover the grid ({len(seen)} of {len(months)}).")

    monthly = pd.DataFrame(rows)
    g = np.asarray(months, dtype="int64")
    finite = monthly.pivot(index="yyyymm", columns=["variant", "leg"], values="n_finite").loc[months]
    eligible = (finite >= MIN_FINITE).all(axis=1).to_numpy()
    means = monthly.pivot(index="yyyymm", columns=["variant", "leg"], values="leg_mean").loc[months]
    spread = {v: (means[(v, "long")] - means[(v, "short")]).to_numpy() for v in VARIANTS}
    series = {v: MonthlySeries(v, g, np.where(eligible, spread[v], np.nan), eligible.copy()) for v in VARIANTS}
    for v in VARIANTS[1:]:
        series[f"{v} - {UNFILTERED}"] = MonthlySeries(f"{v} - {UNFILTERED}", g,
                                                      np.where(eligible, spread[v] - spread[UNFILTERED], np.nan),
                                                      eligible.copy())
    return H4Run(g, monthly, eligible, {name: infer(s, (HAC_LAG,)) for name, s in series.items()},
                 pd.DataFrame(bt_rows))


# ----------------------------------------------------------------------------------------------------------------
# Tables


def _statistics(inference: Inference) -> dict:
    if HAC_LAG not in inference.results:
        return {"status": "failed", "n_grid": int(inference.series.grid.size), "failure": inference.failures[HAC_LAG]}
    r = inference.results[HAC_LAG]
    return {"status": "estimated", "mean": r.mean, "se": r.se, "t": r.t, "p_value": r.p_value, "ci_low": r.ci_low,
            "ci_high": r.ci_high, "n_months": r.n_months, "n_grid": r.n_grid, "failure": None}


def artifacts(run: H4Run) -> dict[str, pd.DataFrame]:
    eligible = run.eligible
    comparison = []
    for name, inference in run.comparison.items():
        variant = name.split(" - ")[0]
        s = inference.series.values[eligible]
        comparison.append({"analysis": name, "kind": "difference_vs_unfiltered" if " - " in name else "long_short",
                           "variant": variant, **_statistics(inference),
                           "sharpe": None if " - " in name or not s.size else sharpe(s)})

    m = run.monthly
    base = m[m["variant"] == UNFILTERED].set_index(["yyyymm", "leg"])["coverage"]
    coverage = []
    for (variant, leg), g in m.groupby(["variant", "leg"], sort=False):
        diff = g.set_index(["yyyymm", "leg"])["coverage"] - base
        coverage.append({"variant": variant, "leg": leg, "mean_coverage": g["coverage"].mean(),
                         "min_coverage": g["coverage"].min(), "months_below_95": int((g["coverage"] < 0.95).sum()),
                         "mean_coverage_difference_vs_unfiltered": diff.mean(),
                         "mean_n_selected": g["n_selected"].mean(), "mean_removed": g["removed"].mean(),
                         "months_removal_shortfall": int((g["removed"] < g["k"]).sum())})
    monthly = m.merge(pd.DataFrame({"yyyymm": run.grid, "common_month": eligible}), on="yyyymm")

    bt = run.backtest_monthly
    backtest, paired, nets = [], [], {}
    for (portfolio, scenario), g in bt.groupby(["portfolio", "scenario"], sort=False):
        legs = {c: g[c].to_numpy(dtype="float64") for c in g.columns if c.startswith(("gross_", "turnover_"))}
        for case, cost, fee in CASES:
            r = (legs["gross_long"] - legs["gross_short"] if cost is None or fee is None else
                 net_returns(legs["gross_long"], legs["gross_short"], legs["turnover_long"], legs["turnover_short"],
                             cost, fee))
            nets[(portfolio, scenario, case)] = r
            drawdown, wealth, stop = wealth_path(r)
            backtest.append({
                "portfolio": portfolio, "scenario": scenario, "case": case, "cost_bp": cost, "annual_fee": fee,
                "mean": r.mean(), "volatility": float(np.std(r)), "sharpe": sharpe(r), "max_drawdown": drawdown,
                "final_wealth": wealth, "stopped_month": None if stop is None else int(run.grid[stop]),
                "stopped_return": None if stop is None else float(r[stop]),
                "mean_turnover_long": legs["turnover_long"].mean(),
                "mean_turnover_short": legs["turnover_short"].mean(),
                "mean_missing_weight_long": g["missing_weight_long"].mean(),
                "mean_missing_weight_short": g["missing_weight_short"].mean(),
                "max_missing_weight_long": g["missing_weight_long"].max(),
                "max_missing_weight_short": g["missing_weight_short"].max(),
                "drift_undefined_months": int(g["drift_undefined_long"].sum() + g["drift_undefined_short"].sum())})
    all_months = np.ones(run.grid.size, dtype=bool)
    for portfolio in PORTFOLIOS[1:]:
        for scenario in SCENARIOS:
            for case, cost, fee in CASES[1:]:
                name = f"{portfolio} - {UNFILTERED}"
                diff = nets[(portfolio, scenario, case)] - nets[(UNFILTERED, scenario, case)]
                paired.append({"portfolio": portfolio, "scenario": scenario, "case": case, "cost_bp": cost,
                               "annual_fee": fee, **_statistics(infer(MonthlySeries(name, run.grid, diff, all_months),
                                                                      (HAC_LAG,)))})
    return {"comparison.csv": pd.DataFrame(comparison), "comparison_coverage.csv": pd.DataFrame(coverage),
            "comparison_monthly.csv": monthly, "backtest.csv": pd.DataFrame(backtest),
            "backtest_paired.csv": pd.DataFrame(paired), "backtest_monthly.csv": bt}


def _expected_rows() -> dict[str, list[tuple]]:
    """The exact row keys of the four summary tables, in order."""
    return {
        "comparison.csv": [(v,) for v in VARIANTS] + [(f"{v} - {UNFILTERED}",) for v in VARIANTS[1:]],
        "comparison_coverage.csv": [(v, leg) for leg in LEGS for v in VARIANTS],
        "backtest.csv": [(p, s, c) for p in PORTFOLIOS for s in SCENARIOS for c, _, _ in CASES],
        "backtest_paired.csv": [(p, s, c) for p in PORTFOLIOS[1:] for s in SCENARIOS for c, _, _ in CASES[1:]],
    }


ROW_KEYS = {"comparison.csv": ["analysis"], "comparison_coverage.csv": ["variant", "leg"],
            "backtest.csv": ["portfolio", "scenario", "case"], "backtest_paired.csv": ["portfolio", "scenario", "case"]}


# ----------------------------------------------------------------------------------------------------------------
# Inputs, publication, verification


def load_year(paths: DataPaths, year: int) -> pd.DataFrame:
    """One validated OOS year: S, S^c, saved bins, CD^B, raw realized volatility and ret_next for all of U_t."""
    cond = conditional._load(paths.conditional_disagreement, year, conditional.OUTPUT_COLUMNS,
                             "conditional disagreement")
    controls = load_h2_controls(paths, year)  # definition, input and output SHA-256, schema, keys, months
    base = assemble_inference_year(cond, controls, load_target(paths, year), year)  # keys, ranges, bins, target
    rv = _keyed(controls, tuple(h2.OUTPUT_COLUMNS), year, f"{year} H2 controls")  # same sorted keys as base
    if (rv["realized_volatility"].notna() != rv["realized_volatility_rank"].notna()).any():
        raise DataValidationError(f"{year} H2 controls: realized_volatility and its rank are missing in other rows.")
    frame = base.loc[:, [*KEY, "ensemble_signal", "signal_bin", "centered_signal", CD, "ret_next"]].copy()
    frame["realized_volatility"] = rv["realized_volatility"].to_numpy(dtype="float64", na_value=np.nan)
    return frame


def default_output_dir(paths: DataPaths) -> Path:
    return paths.diagnostics / "h4"


def _grid(run: H4Run) -> dict:
    return {"first": int(run.grid[0]), "last": int(run.grid[-1]), "n_months": int(run.grid.size)}


def publish(run: H4Run, inputs: dict, output_dir: Path, paths: DataPaths, config_path: Path) -> dict:
    """Stage, check the inputs, write the marker last, verify and rename; an existing destination is never replaced."""
    check_destination(output_dir, paths, config_path)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = output_dir.parent / f".{output_dir.name}.staging-{uuid.uuid4().hex}"
    staging.mkdir()
    try:
        for name, table in artifacts(run).items():
            table.to_csv(staging / name, index=False, float_format="%.17g", lineterminator="\n")
        manifest = {"grid": _grid(run), "inputs": inputs,
                    "outputs": {name: sha256(staging / name) for name in OUTPUT_FILES}}
        (staging / MANIFEST).write_text(_dumps(manifest), encoding="utf-8")
        check_inputs(paths, config_path, inputs)
        excluded = run.monthly.merge(pd.DataFrame({"yyyymm": run.grid[~run.eligible]}), on="yyyymm")
        excluded = excluded[excluded["n_finite"] < MIN_FINITE]
        summary = {
            "status": "completed", "meaning": MEANING,
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "grid": _grid(run), "metadata": METADATA, "common_months": int(run.eligible.sum()),
            "excluded_months": {str(m): sorted(f"{v}/{leg}" for v, leg in zip(g["variant"], g["leg"]))
                                for m, g in excluded.groupby("yyyymm")},
            "inference_failures": {n: i.failures[HAC_LAG] for n, i in run.comparison.items() if i.failures},
            "manifest_sha256": sha256(staging / MANIFEST),
        }
        (staging / SUMMARY).write_text(_dumps(summary), encoding="utf-8")  # the completion marker, last
        verify_h4(staging)
        if os.path.lexists(output_dir):
            raise PublicationError(f"{output_dir.name}: a result set appeared during the run; nothing replaced.")
        os.rename(staging, output_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return summary


def verify_h4(output_dir: Path, paths: DataPaths | None = None, config_path: Path | None = None) -> dict:
    """Inventory, marker, frozen metadata, output hashes and table structure; with paths, every input too."""
    output_dir = Path(output_dir)
    present = {p.name for p in output_dir.iterdir()} if output_dir.is_dir() else set()
    if present != {*OUTPUT_FILES, MANIFEST, SUMMARY}:
        raise PublicationError(f"{output_dir.name}: not an H4 result set (file inventory differs).")
    try:
        summary = json.loads((output_dir / SUMMARY).read_text(encoding="utf-8"))
        manifest = json.loads((output_dir / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PublicationError(f"{output_dir.name}: unreadable marker or manifest.") from exc
    if (summary.get("status") != "completed" or summary.get("meaning") != MEANING
            or summary.get("manifest_sha256") != sha256(output_dir / MANIFEST)):
        raise PublicationError(f"{output_dir.name}: the completion marker does not match the manifest.")
    if json.dumps(summary.get("metadata"), sort_keys=True) != json.dumps(METADATA, sort_keys=True):
        raise PublicationError(f"{output_dir.name}: the completion marker misstates the frozen H4 metadata.")
    if manifest.get("outputs") != {name: sha256(output_dir / name) for name in OUTPUT_FILES}:
        raise PublicationError(f"{output_dir.name}: result files differ from the manifest.")
    try:
        grid = manifest["grid"]
        months = month_range(grid["first"], grid["last"])
        if summary.get("grid") != grid or len(months) != grid["n_months"]:
            raise ValueError("the marker and manifest calendars differ")
        for name, expected in _expected_rows().items():
            table = pd.read_csv(output_dir / name, usecols=ROW_KEYS[name])
            if list(table.itertuples(index=False, name=None)) != expected:
                raise ValueError(f"{name} does not hold the expected rows")
        for name, columns, keys in (
                ("comparison_monthly.csv", ["yyyymm", "variant", "leg"], [(v, leg) for leg in LEGS for v in VARIANTS]),
                ("backtest_monthly.csv", ["yyyymm", "portfolio", "scenario"],
                 [(p, s) for p in PORTFOLIOS for s in SCENARIOS])):
            table = pd.read_csv(output_dir / name, usecols=columns)
            if list(table.itertuples(index=False, name=None)) != [(m, *k) for m in months for k in keys]:
                raise ValueError(f"{name} does not cover every month and analysis")
        common = pd.read_csv(output_dir / "comparison_monthly.csv", usecols=["common_month"])["common_month"]
        if int(common.sum()) != summary.get("common_months") * len(VARIANTS) * len(LEGS):
            raise ValueError("the common months differ from the marker")
    except (KeyError, TypeError, ValueError) as exc:
        raise PublicationError(f"{output_dir.name}: inconsistent result structure ({exc}).") from exc
    if paths is not None and config_path is not None:
        check_inputs(paths, config_path, manifest["inputs"])
    return summary


def execute(paths: DataPaths, config_path: Path, output_dir: Path | None = None) -> dict:
    """Verify the published results, load every OOS year with provenance, run both analyses and publish."""
    destination = default_output_dir(paths) if output_dir is None else Path(output_dir)
    check_destination(destination, paths, config_path)  # before any outcome is read
    verify_published(inference_dir(paths), paths, config_path)
    robustness.verify_robustness(robustness.default_output_dir(paths), paths, config_path)
    config_hash = sha256(config_path)
    grid, years = baseline_calendar(config_path)
    record: dict = {"config": {"path": _portable(config_path, paths.root), "sha256": config_hash}, "files": {}}

    def load(year: int) -> pd.DataFrame:
        files = year_inputs(paths, year)
        before = _hashes(files, f"{year}")
        frame = load_year(paths, year)
        if _hashes(files, f"{year}") != before:
            raise DataValidationError(f"{year}: input files changed while they were read.")
        for key, (role, path) in files.items():
            record["files"][key] = {"role": role, "path": _portable(path, paths.root), "sha256": before[key]}
        return frame

    run = run_h4(grid, ((year, load(year)) for year in years))
    if sha256(config_path) != config_hash:
        raise DataValidationError("the configuration file changed during the run.")
    return publish(run, record, destination, paths, config_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m disagreement.inference.h4",
                                     description="Run and publish H4 and its secondary backtesting extension.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=None, help="default: <data-dir>/diagnostics/h4")
    parser.add_argument("--execute", action="store_true", help="load the outcomes, compute and publish")
    args = parser.parse_args(argv)
    paths = DataPaths(args.data_dir)
    destination = args.output_dir or default_output_dir(paths)
    try:
        grid, years = baseline_calendar(args.config)
        if not args.execute:
            print(f"Dry run: H4 ({len(VARIANTS)} variants) and its backtesting extension ({len(PORTFOLIOS)} portfolios "
                  f"x {len(SCENARIOS)} scenarios x {len(CASES)} cost cases) over {len(grid)} months ({grid[0]}-"
                  f"{grid[-1]}, {len(years)} OOS years) would be published to {destination}. Nothing was loaded; "
                  f"pass --execute to run.")
            return 0
        summary = execute(paths, args.config, destination)
    except (DataValidationError, PublicationError, ValueError, KeyError, OSError) as exc:
        print(f"H4 not published: {exc}", file=sys.stderr)
        return 2
    print(f"Published H4 over {summary['grid']['n_months']} months ({summary['common_months']} common comparison "
          f"months) to {destination}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
