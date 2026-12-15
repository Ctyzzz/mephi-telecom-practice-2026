"""Reproduce the evaluation and build the offline demonstration."""

import argparse
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import load, seconds
from .demo import render, write_text
from .mobility import cluster_profiles, movement_anomalies, moves
from .network import analyze_network
from .sessions import duration_model, station_model, temporal


def overview(df, manifest, duplicates, limits):
    a, b, c, d = limits
    start, site, _, _, tied = temporal(df)
    in_range = (start >= a) & (start < d)
    duration = (df.end.to_numpy() - start)[in_range] / 60
    daily = pd.DataFrame({"start_day": pd.to_datetime(start[in_range], unit="s").floor("D"),
                          "missing": site[in_range] < 0})
    daily = daily.groupby("start_day").missing.agg(["size", "mean"]).reset_index()
    daily["start_day"] = daily.start_day.dt.strftime("%Y-%m-%d")
    return {
        "files": manifest, "raw_rows": sum(f["rows"] for f in manifest),
        "invalid": sum(f["invalid"] for f in manifest), "duplicates": duplicates,
        "outside_interval": int((~in_range).sum()), "sessions": int(in_range.sum()),
        "users": int(df.loc[in_range, "user"].nunique()), "sites": int(df.loc[in_range & (site >= 0), "site"].nunique()),
        "missing_site": int((in_range & (site == -1)).sum()), "tied_start_rows": int((in_range & tied).sum()),
        "zero_duration": int((duration == 0).sum()), "duration_ge_175m": int((duration >= 175).sum()),
        "duration_quantiles_min": dict(zip(["p10", "p50", "p90", "p99", "max"],
                                           np.quantile(duration, [.1, .5, .9, .99, 1]).tolist())),
        "train_sessions": int(((start >= a) & (start < b)).sum()),
        "validation_sessions": int(((start >= b) & (start < c)).sum()),
        "test_sessions": int(((start >= c) & (start < d)).sum()),
        "daily": daily.to_dict("records"),
    }


def read_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object")
    positive = ("training_sample", "threads", "minimum_site_train_days", "alert_after_hours", "long_gap_hours")
    for key in positive:
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config["long_gap_hours"] <= config["alert_after_hours"]:
        raise ValueError("long_gap_hours must exceed alert_after_hours")
    seed = config["seed"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer from 0 to 4294967295")
    minimum_expected = config["minimum_site_expected_sessions"]
    fraction = config["anomaly_tail_fraction"]
    if type(minimum_expected) not in (int, float) or not np.isfinite(minimum_expected) or minimum_expected < 0:
        raise ValueError("minimum_site_expected_sessions must be a finite nonnegative number")
    if type(fraction) not in (int, float) or not 0 < fraction < 1:
        raise ValueError("anomaly_tail_fraction must be between 0 and 1")
    date_fields = ("start", "validation_start", "test_start", "end")
    if any(not isinstance(config[k], str) or np.isnat(np.datetime64(config[k], "s")) for k in date_fields):
        raise ValueError("Period boundaries must be valid dates")
    limits = tuple(seconds(config[k]) for k in date_fields)
    if any(b <= a for a, b in zip(limits, limits[1:])) or any(v % 86400 for v in limits):
        raise ValueError("Use four strictly increasing dates at midnight")
    if limits[1] - limits[0] < 56 * 86400 or min(np.diff(limits)[1:]) < 7 * 86400:
        raise ValueError("Use at least 56 days of training and 7 days each for validation and test")
    return config, limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("Shanghai-Telcome-Six-Months-DataSet"))
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--config", type=Path, default=Path("config/default.json"))
    parser.add_argument("--out", type=Path, default=Path("deliverables"))
    parser.add_argument("--save-models", type=Path, help="Optional trusted-local joblib model bundle")
    args = parser.parse_args()
    try:
        config, limits = read_config(args.config)
        if args.save_models:
            protected = {args.config.resolve(), (args.out / "metrics.json").resolve(),
                         (args.out / "demo.html").resolve()}
            protected.update(path.resolve() for path in args.data.glob("data_*.xlsx"))
            if args.save_models.resolve() in protected:
                raise ValueError("--save-models must not overwrite an input, configuration, or report file")
        df, locations, manifest, duplicates, user_ids = load(args.data, args.cache)
    except KeyError as err:
        parser.error(f"Missing configuration setting: {err.args[0]}")
    except (OSError, ValueError) as err:
        parser.error(str(err))
    for low, high in zip(limits, limits[1:]):
        if not ((df.start >= low) & (df.start < high)).any():
            parser.error("The dataset has no session starts in one of the configured periods")
    report = {"configuration": config, "data": overview(df, manifest, duplicates, limits)}
    models = {}
    with threadpool_limits(limits=config["threads"]):
        print(f"Data: {len(df):,} distinct records, {len(locations):,} coordinate sites", flush=True)
        report["duration"], models["duration"] = duration_model(df, limits, config)
        print("Session duration finished", flush=True)
        report["station"], models["station"] = station_model(df, len(locations), limits)
        print("Next station finished", flush=True)
        legs = moves(df, locations)
        ix, _, km, _ = legs
        report["clusters"], models["clusters"] = cluster_profiles(df, ix, km, limits, config)
        report["mobility"], models["mobility"] = movement_anomalies(df, locations, *legs, limits, config)
        print("User profiles and mobility finished", flush=True)
        report["load"], report["outage"], models["network"] = analyze_network(df, locations, limits, config)
        print("Network load and inactive-period replay finished", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "metrics.json"
    write_text(path, json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    render(report, args.out / "demo.html")
    if args.save_models:
        args.save_models.parent.mkdir(parents=True, exist_ok=True)
        models["configuration"] = config
        models["locations"] = locations.drop(columns="sessions")
        models["user_ids"] = user_ids
        with tempfile.NamedTemporaryFile(dir=args.save_models.parent, suffix=".joblib", delete=False) as out:
            temporary = Path(out.name)
        try:
            joblib.dump(models, temporary, compress=3)
            temporary.replace(args.save_models)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Saved {path} and demo.html")


if __name__ == "__main__":
    main()
