"""Verify an SPX run using independent raw checks and a sorted RU replay."""
import argparse
import csv
from datetime import date
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import polars as pl


ROOT = Path(__file__).resolve().parent


def check_hashes(records, base):
    for record in records:
        path = base / record["name"]
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(2**20), b""):
                h.update(chunk)
        if h.hexdigest() != record["sha256"] or path.stat().st_size != record["bytes"]:
            raise ValueError(f"File fingerprint differs for {path.name}")


def check_contracts(data, episodes, cfg):
    tests = episodes.filter(pl.col("split") == "test")
    dev = episodes.filter(pl.col("split") == "development")
    dates = [dev["date"][0], dev["date"][-1], tests["date"][0], date(2020, 3, 16),
             date(2021, 12, 31), date(2025, 1, 8), tests["date"][-1]]
    sample = episodes.filter(pl.col("date").is_in(dates)).to_dicts()
    if len(sample) != len(dates):
        raise ValueError("A verification date is missing from the frozen panel")
    sessions = {x[key] for x in sample for key in ("date", "next_date")}
    chains = {}
    for year in sorted({d.year for d in sessions}):
        source = pl.scan_parquet(data / f"data_{year}.parquet")
        cols = ["date", "secid", "optionid", "cp_flag", "am_settlement", "exercise_style", "contract_size",
                "exdate", "strike_price", "best_bid", "best_offer", "impl_volatility", "delta"]
        rows = (source.filter(pl.col("date").is_in([d.isoformat() for d in sessions if d.year == year]))
                .select(cols).collect().to_dicts())
        for row in rows:
            chains.setdefault(row["date"], []).append(row)
    spot = {
        r["date"]: r["close"] for r in pl.read_parquet(
            data / "security_prices.parquet", columns=["date", "secid", "close"]
        ).to_dicts() if r["secid"] == cfg["security_id"]
    }
    c = cfg["contract"]
    for x in sample:
        start, finish = (x[k].isoformat() for k in ("date", "next_date"))
        np.testing.assert_array_equal([x["spot"], x["next_spot"]], [spot[start], spot[finish]])
        candidates = []
        for row in chains[start]:
            if (row["secid"], row["cp_flag"], row["am_settlement"], row["exercise_style"], row["contract_size"]) != (
                    cfg["security_id"], "C", 0, "E", cfg["contract_multiplier"]):
                continue
            strike = row["strike_price"] / 1000
            days = (date.fromisoformat(row["exdate"]) - x["date"]).days
            bid, ask, delta, iv = (row[k] for k in ("best_bid", "best_offer", "delta", "impl_volatility"))
            if (not all(v is not None and math.isfinite(v) for v in (bid, ask, delta, iv))
                    or not c["dte_min"] <= days <= c["dte_max"] or strike <= 0
                    or not c["entry_min_bid"] <= bid <= ask or not 0 < delta <= 1 or iv <= 0):
                continue
            moneyness = abs(math.log(strike / spot[start]))
            spread = 2 * (ask - bid) / (ask + bid)
            if moneyness <= c["max_abs_log_moneyness"] and spread <= c["entry_max_spread"]:
                key = (abs(days - c["dte_target"]), moneyness, spread, row["optionid"])
                candidates.append((key, row))
        chosen = min(candidates, key=lambda r: r[0])[1]
        assert chosen["optionid"] == x["optionid"], start
        exit_row, = [r for r in chains[finish] if r["optionid"] == chosen["optionid"]
                     and r["secid"] == chosen["secid"]]
        assert exit_row["exdate"] == chosen["exdate"] and exit_row["strike_price"] == chosen["strike_price"]
        np.testing.assert_array_equal(
            [x["entry_bid"], x["entry_ask"], x["exit_bid"], x["exit_ask"], x["delta"]],
            [chosen["best_bid"], chosen["best_offer"], exit_row["best_bid"],
             exit_row["best_offer"], chosen["delta"]],
        )
        if start == "2025-01-08":
            assert finish == "2025-01-10"
    return [d.isoformat() for d in dates]


def sorted_ru(x, tau):
    index = x.shape[-1] - 1 - math.floor(x.shape[-1] * tau + 1e-12)
    q = np.sort(x, axis=-1)[..., index]
    return q + np.maximum(x - q[..., None], 0).mean(axis=-1) / tau


def check_main(out, episodes, cfg):
    archive = np.load(out / "main_choices.npz", allow_pickle=False)
    rows = [r for r in csv.DictReader((out / "budget_results.csv").open(encoding="utf-8"))
            if r["group"] == "main"]
    a = np.asarray(cfg["multipliers"])
    tau = 1 - float(cfg["es_level"])
    spot0 = episodes["spot"].to_numpy()
    ds = episodes["next_spot"].to_numpy() - spot0
    v0 = (episodes["entry_bid"].to_numpy() + episodes["entry_ask"].to_numpy()) / 2
    v1 = (episodes["exit_bid"].to_numpy() + episodes["exit_ask"].to_numpy()) / 2
    delta = episodes["delta"].to_numpy()
    loss = np.column_stack([(v1 - v0 - m * delta * ds) / spot0 * 1e4 for m in a])
    es = sorted_ru(loss.T, tau)
    np.testing.assert_allclose(archive["risks"], es, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(archive["n"], cfg["budgets_per_rule"])
    np.testing.assert_array_equal(archive["multipliers"], a)

    n_dates, k = loss.shape
    repeats = cfg["main_replicates"]
    sample_seed, bootstrap_seed = np.random.SeedSequence([cfg["seed"], 0]).spawn(2)
    rng = np.random.default_rng(sample_seed)
    anchor = cfg["multipliers"].index(cfg["anchor_multiplier"])
    for i in range(0, repeats, 128):
        stop = min(i + 128, repeats)
        dates = rng.permuted(np.broadcast_to(np.arange(n_dates, dtype=np.int32), (stop - i, k, n_dates)),
                             axis=-1)
        for b, n in enumerate(cfg["budgets_per_rule"]):
            sync = [sorted_ru(loss[dates[:, anchor, :n], j], tau) for j in range(k)]
            ind = [sorted_ru(loss[dates[:, j, :n], j], tau) for j in range(k)]
            choose = np.column_stack((np.argmin(sync, axis=0), np.argmin(ind, axis=0)))
            np.testing.assert_array_equal(choose, archive["choices"][b, i:stop, :])

    boot_rng = np.random.default_rng(bootstrap_seed)
    regret = es - es.min()
    success = (es == es.min()).astype(int)
    for b, r in enumerate(rows):
        selected = archive["choices"][b]
        joint = np.zeros((k, k), dtype=int)
        np.add.at(joint, (selected[:, 0], selected[:, 1]), 1)
        boot = boot_rng.multinomial(repeats, joint.ravel() / repeats, size=cfg["bootstrap_replicates"])
        d = regret[None, :] - regret[:, None]
        lo, hi = np.quantile((boot @ d.ravel()) / repeats, [0.025, 0.975])
        observed = [regret[selected[:, 0]].mean(), regret[selected[:, 1]].mean(),
                    (regret[selected[:, 1]] - regret[selected[:, 0]]).mean(), lo, hi,
                    success[selected[:, 0]].mean(), success[selected[:, 1]].mean()]
        fields = ("sync_regret_bps", "ind_regret_bps", "regret_reduction_bps",
                  "regret_reduction_bps_lo", "regret_reduction_bps_hi", "sync_pcs", "ind_pcs")
        np.testing.assert_allclose(observed, [float(r[c]) for c in fields], rtol=0, atol=1e-10)
    return len(rows) * repeats


def verify(data, out):
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    for records, base in [
        (manifest["input_fingerprints"], data), (manifest["code_fingerprints"], ROOT),
        (manifest["output_fingerprints"], out),
    ]:
        check_hashes(records, base)
    episodes = pl.read_parquet(out / "episode_inputs.parquet")
    raw_dates = check_contracts(data, episodes, manifest["protocol"])
    pairs = check_main(out, episodes.filter(pl.col("split") == "test"), manifest["protocol"])
    return {"status": "passed", "hashes_checked": {
                k: len(manifest[k]) for k in ("input_fingerprints", "code_fingerprints", "output_fingerprints")
            },
            "raw_contract_and_spot_check_dates": raw_dates,
            "replayed_main_paired_choices": pairs,
            "main_point_estimates_and_paired_interval_bounds": "matched"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.data_dir, args.results), indent=2, allow_nan=False))

