"""Build one dated, exact-contract SPX hedge episode per eligible session."""
from datetime import date, timedelta

import exchange_calendars as xc
import numpy as np
import polars as pl


def require_unique(frame, keys, label):
    if frame.select(keys).is_duplicated().any():
        raise ValueError(f"Duplicate {label} for keys {keys}")


def source_paths(data_dir, protocol):
    start = date.fromisoformat(protocol["development_start"])
    last = date.fromisoformat(protocol["last_mark"])
    chains = [data_dir / f"data_{year}.parquet" for year in range(start.year, last.year + 1)]
    return data_dir / "security_prices.parquet", chains


def build_calendar(spot_file, protocol):
    start = date.fromisoformat(protocol["development_start"])
    split = date.fromisoformat(protocol["test_start"])
    last = date.fromisoformat(protocol["last_mark"])
    if not start < split < last:
        raise ValueError("Expected development start < test start < last mark")
    exchange = xc.get_calendar("XNYS", start=start - timedelta(days=7), end=last + timedelta(days=7))
    exclusions = {date.fromisoformat(day) for day in protocol["calendar_overrides"]}
    dates = [stamp.date() for stamp in exchange.sessions_in_range(start, last)
             if stamp.date() not in exclusions]

    spot = (
        pl.read_parquet(spot_file, columns=["date", "secid", "ticker", "close"])
        .filter((pl.col("secid") == protocol["security_id"]) & (pl.col("ticker") == "SPX"))
        .select(pl.col("date").str.to_date("%Y-%m-%d"), pl.col("close").alias("spot"))
        .filter(pl.col("date").is_between(start, last))
    )
    require_unique(spot, ["date"], "SPX close")
    if set(spot["date"]) - set(dates):
        raise ValueError("SPX closing price recorded outside the regular-session calendar")
    spot = spot.with_columns(
        pl.when(pl.col("spot").is_finite() & (pl.col("spot") > 0)).then(pl.col("spot"))
        .otherwise(None).alias("spot")
    )
    return (
        pl.DataFrame({"date": dates[:-1], "next_date": dates[1:]})
        .filter(~((pl.col("date") < split) & (pl.col("next_date") >= split)))
        .join(spot, on="date", how="left", validate="1:1")
        .join(spot.rename({"date": "next_date", "spot": "next_spot"}),
              on="next_date", how="left", validate="1:1")
        .with_columns(
            pl.when(pl.col("date") < split).then(pl.lit("development"))
            .otherwise(pl.lit("test")).alias("split")
        )
        .sort("date")
    )


def read_calls(chain_files, protocol):
    columns = [
        "date", "exdate", "secid", "am_settlement", "exercise_style", "contract_size", "cp_flag",
        "strike_price", "optionid", "best_bid", "best_offer", "delta", "impl_volatility",
    ]
    return (
        pl.scan_parquet(chain_files)
        .select(columns)
        .filter(
            (pl.col("secid") == protocol["security_id"]) & (pl.col("am_settlement") == 0)
            & (pl.col("exercise_style") == "E")
            & (pl.col("contract_size") == protocol["contract_multiplier"])
            & (pl.col("cp_flag") == "C") & (pl.col("optionid") > 0)
        )
        .with_columns(
            pl.col("date", "exdate").str.to_date("%Y-%m-%d"),
            (pl.col("strike_price") / 1000).alias("strike"),
            ((pl.col("best_bid") + pl.col("best_offer")) / 2).alias("mid"),
        )
        .with_columns(
            (pl.col("exdate") - pl.col("date")).dt.total_days().alias("dte"),
            ((pl.col("best_offer") - pl.col("best_bid")) / pl.col("mid")).alias("spread"),
        )
        .filter(pl.col("dte").is_between(1, protocol["contract"]["dte_max"]))
        .select("date", "exdate", "optionid", "strike", "dte", "best_bid", "best_offer", "delta",
                "impl_volatility", "spread")
        .collect()
    )


def valid_quote(minimum_bid, maximum_spread):
    bid, ask, spread = pl.col("best_bid"), pl.col("best_offer"), pl.col("spread")
    return (
        bid.is_finite() & ask.is_finite() & (bid >= minimum_bid) & (ask >= bid)
        & spread.is_finite() & (spread <= maximum_spread)
    ).fill_null(False)


def choose_entry(calls, entry_spot, contract):
    return (
        calls
        .filter(
            pl.col("dte").is_between(contract["dte_min"], contract["dte_max"])
            & valid_quote(contract["entry_min_bid"], contract["entry_max_spread"])
            & pl.col("delta").is_finite() & (pl.col("delta") > 0) & (pl.col("delta") <= 1)
            & pl.col("impl_volatility").is_finite() & (pl.col("impl_volatility") > 0)
            & (pl.col("strike") > 0)
        )
        .join(entry_spot, on="date", how="inner", validate="m:1")
        .with_columns(
            (pl.col("strike") / pl.col("spot")).log().abs().alias("abs_log_moneyness"),
            (pl.col("dte") - contract["dte_target"]).abs().alias("dte_distance"),
        )
        .filter(pl.col("abs_log_moneyness") <= contract["max_abs_log_moneyness"])
        .sort(["date", "dte_distance", "abs_log_moneyness", "spread", "optionid"])
        .unique("date", keep="first", maintain_order=True)
        .rename({"best_bid": "entry_bid", "best_offer": "entry_ask", "spread": "entry_spread"})
    )


def pair_episodes(calls, calendar, contract):
    # Rank contracts from entry information, then attach the outcome session.
    entries = choose_entry(calls, calendar.select("date", "spot"), contract)
    open_keys = entries.select("date", "optionid")
    require_unique(calls.join(open_keys, on=["date", "optionid"], how="semi"),
                   ["date", "optionid"], "chosen opening mark")
    entries = entries.drop("spot").join(calendar.select("date", "next_date"), on="date", validate="1:1")
    exit_keys = entries.select(pl.col("next_date").alias("date"), "optionid")
    exits = (
        calls.join(exit_keys, on=["date", "optionid"], how="semi")
        .select(
            pl.col("date").alias("next_date"), "optionid",
            pl.col("exdate").alias("exit_exdate"), pl.col("strike").alias("exit_strike"),
            pl.col("best_bid").alias("exit_bid"), pl.col("best_offer").alias("exit_ask"),
            pl.col("spread").alias("exit_spread"),
            valid_quote(contract["exit_min_bid"], contract["exit_max_spread"]).alias("valid_exit"),
        )
    )
    require_unique(exits, ["next_date", "optionid"], "chosen closing mark")
    matched = (
        calendar.join(entries.drop("next_date"), on="date", how="left", validate="1:1")
        .join(exits, on=["next_date", "optionid"], how="left", validate="m:1")
        .with_columns(
            pl.when(pl.col("spot").is_null()).then(pl.lit("missing_entry_spot"))
            .when(pl.col("optionid").is_null()).then(pl.lit("no_opening_candidate"))
            .when(pl.col("next_spot").is_null()).then(pl.lit("missing_exit_spot"))
            .when(pl.col("exit_exdate").is_null()).then(pl.lit("missing_exit_option"))
            .when(~((pl.col("exdate") == pl.col("exit_exdate")) & (pl.col("strike") == pl.col("exit_strike"))).fill_null(False))
            .then(pl.lit("changed_contract"))
            .when(~pl.col("valid_exit")).then(pl.lit("invalid_exit_quote"))
            .otherwise(pl.lit("matched")).alias("status")
        )
        .sort("date")
    )
    coverage = (
        matched.with_columns(pl.col("date").dt.year().alias("year"))
        .group_by(["split", "year", "status"]).agg(pl.len().alias("dates"))
        .sort(["split", "year", "status"])
    )
    episodes = matched.filter(pl.col("status") == "matched").select(
        "split", "date", "next_date", "optionid", "exdate", "strike", "dte", "abs_log_moneyness",
        "delta", "spot", "next_spot", "entry_bid", "entry_ask", "exit_bid", "exit_ask",
        "entry_spread", "exit_spread",
    )
    return episodes, coverage


def loss_matrices(episodes, multipliers, hedge_cost_per_side_bp):
    """Gross marks and the bid-to-ask plus hedge-cost sensitivity, in notional bp."""
    spot = episodes["spot"].to_numpy()[:, None]
    next_spot = episodes["next_spot"].to_numpy()[:, None]
    delta = episodes["delta"].to_numpy()[:, None]
    hedge = delta * np.asarray(multipliers, dtype=float)[None, :]
    entry_bid = episodes["entry_bid"].to_numpy()[:, None]
    entry_ask = episodes["entry_ask"].to_numpy()[:, None]
    exit_bid = episodes["exit_bid"].to_numpy()[:, None]
    exit_ask = episodes["exit_ask"].to_numpy()[:, None]

    mid_change = ((exit_bid + exit_ask) - (entry_bid + entry_ask)) / 2
    hedge_gain = hedge * (next_spot - spot)
    hedge_fee = (hedge_cost_per_side_bp / 1e4) * np.abs(hedge) * (spot + next_spot)
    gross = (mid_change - hedge_gain) * (1e4 / spot)
    costs = (exit_ask - entry_bid - hedge_gain + hedge_fee) * (1e4 / spot)
    return gross, costs


def validate_accounting(episodes, gross, costs, multipliers):
    if not np.isfinite(gross).all() or not np.isfinite(costs).all():
        raise ValueError("Hedge losses must be finite")
    a = np.asarray(multipliers, dtype=float)
    scale = 1e4 * episodes["delta"].to_numpy() * (
        episodes["next_spot"].to_numpy() / episodes["spot"].to_numpy() - 1
    )
    expected = -scale[:, None] * (a - a[0])
    observed = gross - gross[:, [0]]
    np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-10)
    if np.min(costs - gross) < -1e-10:
        raise ValueError("Nonnegative fees and quote spreads lowered the measured losses")
    return float(np.max(np.abs(observed - expected)))


