"""Synthetic tests of H4 and its secondary backtesting extension (disagreement.inference.h4)."""

import json

import numpy as np
import pandas as pd
import pytest

from disagreement.inference import h4, output, robustness
from disagreement.inference.fama_macbeth import fama_macbeth
from disagreement.inference.h4 import (
    CASES,
    PORTFOLIOS,
    SCENARIOS,
    UNFILTERED,
    VARIANTS,
    Selection,
    artifacts,
    month_selections,
    net_returns,
    rebalance,
    run_h4,
    verify_h4,
    wealth_path,
)
from disagreement.inference.inputs import CD
from disagreement.walkforward.calendar import month_range
from test_h1_robustness import _copy, _snapshot, source  # noqa: F401  (the published synthetic year)


def _month(month, legs=10, middle=5, rng=None):
    """One month of U_t: `legs` stocks in each of bins 1-2 and 19-20 and `middle` in bin 10."""
    rng = rng or np.random.default_rng(month)
    bins = [1, 2] * (legs // 2) + [19, 20] * (legs // 2) + [10] * middle
    n = len(bins)
    sc = np.where(np.array(bins) >= 19, rng.uniform(0.6, 1.0, n), rng.uniform(-1.0, -0.6, n))
    return pd.DataFrame({"permno": np.arange(1, n + 1), "yyyymm": month, "signal_bin": bins, "centered_signal": sc,
                         "ensemble_signal": sc / 2 + 0.5, CD: rng.uniform(0, 1, n),
                         "realized_volatility": rng.uniform(0.01, 0.1, n), "ret_next": rng.normal(0, 0.1, n)})


def test_formation_filters_priorities_ties_and_missing_characteristics():
    frame = _month(200001)
    long = frame["signal_bin"] >= 19  # permnos 11..20
    frame.loc[long, CD] = [0.8, 0.9, 0.8, 0.8, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]  # a tie at the cutoff
    frame.loc[long, "realized_volatility"] = [np.nan, 0.5, np.nan, 0.7, np.nan, np.nan, 0.6, np.nan, np.nan, np.nan]
    frame.loc[long, "centered_signal"] = [0.9, 0.6, 0.6, 1.0, 0.7, 0.95, 0.65, 0.6, 0.8, 0.85]
    sel = month_selections(frame)
    removed = {key: sorted(set(sel[(UNFILTERED, key[1])].permno) - set(s.permno)) for key, s in sel.items()}
    assert sorted(sel[(UNFILTERED, "long")].permno) == list(range(11, 21))  # decile 10 = bins 19 and 20
    assert sorted(sel[(UNFILTERED, "short")].permno) == list(range(1, 11))  # decile 1 = bins 1 and 2
    # highest CD^B: 12 (0.9), then the 0.8 tie broken by ascending PERMNO: 11, 13 (14 kept at k = 3)
    assert removed[("disagreement@1/3", "long")] == [11, 12, 13] and sel[("disagreement@1/3", "long")].k == 3
    assert removed[("disagreement@0.2", "long")] == [11, 12]  # k = floor(0.2 * 10) = 2
    assert removed[("disagreement@0.5", "long")] == [11, 12, 13, 14, 20]  # k = 5
    # highest realized volatility among the three finite values only: the shortfall is counted
    assert removed[("volatility@0.2", "long")] == [14, 17]
    assert removed[("volatility@0.5", "long")] == [12, 14, 17]
    assert (sel[("volatility@0.5", "long")].k, sel[("volatility@0.5", "long")].removed) == (5, 3)
    # lowest |S^c|: the three 0.6 tie broken by ascending PERMNO, then 0.65
    assert removed[("signal_extremity@1/3", "long")] == [12, 13, 18]
    assert removed[("signal_extremity@0.5", "long")] == [12, 13, 15, 17, 18]
    assert all(s.n_leg == 10 for s in sel.values()) and set(v for v, _ in sel) == set(VARIANTS)
    changed = month_selections(frame.assign(ret_next=-frame["ret_next"]))  # selection ignores the outcome
    assert all(np.array_equal(changed[key].permno, s.permno) for key, s in sel.items())


def test_comparison_means_common_months_coverage_and_hac_on_the_calendar():
    rng = np.random.default_rng(4)
    months = month_range(200001, 200003)
    frames = [_month(m, legs=100, middle=10, rng=rng) for m in months]
    frames[1].loc[frames[1]["signal_bin"] >= 19, "ret_next"] = np.r_[rng.normal(0, 0.1, 15), np.full(85, np.nan)]
    frames[0].loc[frames[0].index[:7], "ret_next"] = np.nan  # some missing short-leg returns in an eligible month
    run = run_h4(months, [(2000, pd.concat(frames, ignore_index=True))])
    np.testing.assert_array_equal(run.eligible, [True, False, True])  # fewer than 20 finite in month 2
    m = run.monthly.set_index(["yyyymm", "variant", "leg"]).to_dict("index")
    sel = month_selections(frames[0])
    for (variant, leg), s in sel.items():  # renormalised over finite returns, coverage over all holdings
        row = m[(200001, variant, leg)]
        assert row["leg_mean"] == pytest.approx(np.nanmean(s.ret), abs=1e-15)
        assert row["coverage"] == np.isfinite(s.ret).mean() and row["n_selected"] == len(s.ret)
    assert m[(200002, UNFILTERED, "long")]["n_finite"] == 15
    spread = {v: np.array([m[(mo, v, "long")]["leg_mean"] - m[(mo, v, "short")]["leg_mean"]
                           for mo in months]) for v in VARIANTS}
    for v in VARIANTS:
        hac = fama_macbeth(np.where(run.eligible, spread[v], np.nan), run.eligible)  # gap kept: N = 3, T = 2
        assert run.comparison[v].results[6].mean == hac.mean and run.comparison[v].results[6].n_grid == 3
        if v != UNFILTERED:
            diff = run.comparison[f"{v} - {UNFILTERED}"].results[6]
            assert diff.mean == pytest.approx(hac.mean - run.comparison[UNFILTERED].results[6].mean, abs=1e-15)
    tables = artifacts(run)
    row = tables["comparison.csv"].set_index("analysis").to_dict("index")[UNFILTERED]
    eligible = spread[UNFILTERED][run.eligible]
    assert row["sharpe"] == pytest.approx(eligible.mean() / eligible.std() * np.sqrt(12), rel=1e-12)
    coverage = tables["comparison_coverage.csv"].set_index(["variant", "leg"])
    assert coverage.loc[(UNFILTERED, "long"), "min_coverage"] == 0.15
    assert coverage.loc[(UNFILTERED, "long"), "months_below_95"] == 1
    assert coverage.loc[(UNFILTERED, "short"), "mean_coverage_difference_vs_unfiltered"] == 0.0
    assert tables["comparison_monthly.csv"]["common_month"].tolist().count(False) == 2 * len(VARIANTS)


def test_backtest_turnover_scenarios_costs_and_wealth_by_hand():
    first = Selection(np.array([1, 2]), np.array([0.1, np.nan]), 2, 0, 0)
    second = Selection(np.array([2, 3]), np.array([0.0, 0.2]), 2, 0, 0)
    to, gross, miss, carried = rebalance(pd.Series(dtype="float64"), first, 0.0)
    assert (to, miss) == (0.5, 0.5) and gross == pytest.approx(0.05)  # opening; weights stay 1/2, never renormalised
    np.testing.assert_allclose(carried[[1, 2]], [0.55 / 1.05, 0.5 / 1.05])  # drifted by the month's returns
    to, gross, miss, _ = rebalance(carried, second, 0.0)  # 2 kept, 3 bought, 1 sold
    assert to == pytest.approx(0.5 * (abs(0.5 - 0.5 / 1.05) + 0.5 + 0.55 / 1.05)) and gross == pytest.approx(0.1)
    to, gross, _, carried = rebalance(pd.Series(dtype="float64"), first, -1.0)
    assert gross == pytest.approx(0.05 - 0.5) and carried[1] == 1.0 and carried[2] == 0.0
    assert rebalance(carried, second, -1.0)[0] == pytest.approx(1.0)
    wiped = rebalance(pd.Series(dtype="float64"), Selection(np.array([1]), np.array([np.nan]), 1, 0, 0), -1.0)[3]
    assert wiped.empty and rebalance(wiped, second, -1.0)[0] == 0.5  # undefined drift: nothing carried, flagged
    net = net_returns(np.array([0.05]), np.array([-0.02]), np.array([0.5]), np.array([0.5]), 25, 0.01)
    assert net[0] == pytest.approx(0.07 - 2 * 0.0025 * 1.0 - 0.01 / 12)  # both legs charged, fee on the short leg
    assert wealth_path(np.array([0.1, -0.5, 0.2])) == pytest.approx((0.5, 0.66, None))
    drawdown, wealth, stop = wealth_path(np.array([0.1, -1.2, 0.5]))  # stops at <= 0; the adverse month is kept
    assert (stop, wealth) == (1, pytest.approx(-0.22)) and drawdown == pytest.approx(1.2)


def test_holdings_and_drifted_weights_carry_across_the_year_boundary():
    months = month_range(200011, 200102)
    frames = [_month(m, legs=40) for m in months]  # the same unfiltered holdings every month
    for f in frames[1:]:
        f.loc[f.index[::7], "ret_next"] = np.nan  # missing returns drift differently under each scenario
    run = run_h4(months, [(2000, pd.concat(frames[:2])), (2001, pd.concat(frames[2:]))])
    bt = run.backtest_monthly.set_index(["portfolio", "scenario", "yyyymm"])
    for portfolio in PORTFOLIOS:
        for scenario, missing in SCENARIOS.items():
            drifted = {leg: pd.Series(dtype="float64") for leg in h4.LEGS}
            for month, frame in zip(months, frames):  # one uninterrupted chain from the opening month
                for leg in h4.LEGS:
                    to, _, _, drifted[leg] = rebalance(drifted[leg], month_selections(frame)[(portfolio, leg)],
                                                       missing)
                    assert bt.loc[(portfolio, scenario, month), f"turnover_{leg}"] == pytest.approx(to, abs=1e-15)
    january = bt.loc[(UNFILTERED, "missing_0", 200101), ["turnover_long", "turnover_short"]].to_numpy()
    assert (january < 0.2).all()  # December's drifted holdings continue: no reopening at 0.5 in January


# ----------------------------------------------------------------------------------------------------------------
# Execution and publication on the synthetic published year


def _prepared(source, tmp_path):  # noqa: F811
    paths, config = _copy(source, tmp_path)
    robustness.execute(paths, config)  # H4 verifies both published result sets first
    return paths, config


def test_execution_publishes_separate_aggregate_tables_and_never_replaces_them(source, tmp_path, capsys):  # noqa: F811
    paths, config = _prepared(source, tmp_path)
    before = {name: _snapshot(paths.diagnostics / name) for name in ("inference", "h1_robustness")}
    argv = ["--data-dir", str(paths.root), "--config", str(config)]
    assert h4.main([*argv, "--execute"]) == 0 and "Published H4 over 12 months" in capsys.readouterr().out
    destination = paths.diagnostics / "h4"
    summary = verify_h4(destination, paths, config)
    assert {name: _snapshot(paths.diagnostics / name) for name in before} == before
    assert summary["common_months"] == 12 and summary["metadata"]["primary_intensity"] == "1/3"
    tables = {name: pd.read_csv(destination / name) for name in h4.OUTPUT_FILES}
    assert all("permno" not in t.columns for t in tables.values())  # no holding is published
    assert len(tables["comparison.csv"]) == 19 and len(tables["backtest.csv"]) == 4 * 2 * len(CASES)
    assert len(tables["backtest_paired.csv"]) == 3 * 2 * (len(CASES) - 1)
    bt = tables["backtest.csv"]
    assert set(bt["portfolio"]) == set(PORTFOLIOS) and set(bt["scenario"]) == set(SCENARIOS)
    opening = tables["backtest_monthly.csv"].groupby(["portfolio", "scenario"])["turnover_long"].first()
    np.testing.assert_allclose(opening, 0.5, rtol=0, atol=1e-12)  # 0.5 sum 1/n: the opening trade
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    assert {"2004/h2_controls", "2004/target", "2004/conditional_disagreement"} <= set(manifest["inputs"]["files"])
    assert h4.main([*argv, "--execute"]) == 2 and "already exists" in capsys.readouterr().err

    original = {p.name: p.read_bytes() for p in destination.iterdir()}
    marker = json.loads(original["summary.json"])
    marker["metadata"]["min_finite_returns"] = 10
    (destination / "summary.json").write_text(json.dumps(marker), encoding="utf-8")
    with pytest.raises(output.PublicationError, match="frozen H4 metadata"):
        verify_h4(destination)
    (destination / "summary.json").write_bytes(original["summary.json"])
    tables["backtest_paired.csv"].iloc[:-1].to_csv(destination / "backtest_paired.csv", index=False)
    manifest["outputs"]["backtest_paired.csv"] = output.sha256(destination / "backtest_paired.csv")
    (destination / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    marker = json.loads(original["summary.json"])
    marker["manifest_sha256"] = output.sha256(destination / "manifest.json")
    (destination / "summary.json").write_text(json.dumps(marker), encoding="utf-8")
    with pytest.raises(output.PublicationError, match="inconsistent result structure"):
        verify_h4(destination)  # resealed, but a row is missing


def test_changed_inputs_and_dry_run_publish_nothing(source, tmp_path, monkeypatch, capsys):  # noqa: F811
    paths, config = _prepared(source, tmp_path)
    real_run = h4.run_h4

    def then_change(*args, **kwargs):  # an input changes after the run, before publication
        result = real_run(*args, **kwargs)
        (paths.target / "target_2004.parquet").write_bytes(b"changed")
        return result

    monkeypatch.setattr(h4, "run_h4", then_change)
    with pytest.raises(Exception, match="changed since they were read"):
        h4.execute(paths, config)
    assert not (paths.diagnostics / "h4").exists()
    assert not [p for p in paths.diagnostics.iterdir() if "staging" in p.name]
    monkeypatch.undo()

    def forbidden(*args, **kwargs):
        raise AssertionError("nothing may be loaded without --execute")

    for module, name in ((pd, "read_parquet"), (pd, "read_csv"), (h4, "execute")):
        monkeypatch.setattr(module, name, forbidden)
    assert h4.main(["--data-dir", str(paths.root), "--config", str(config)]) == 0
    assert "Dry run: H4 (10 variants)" in capsys.readouterr().out and not (paths.diagnostics / "h4").exists()
