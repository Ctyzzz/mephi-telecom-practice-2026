"""Hourly session load, inactivity replay and evidence for alert triage."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from sklearn.neighbors import BallTree

from .data import timestamp


def hourly_panels(df, site_ids, begin, end, n_sites):
    """Split [start, end) at hour boundaries and retain instantaneous starts."""
    hours = (end - begin) // 3600
    mapper = np.full(n_sites + 1, -1, dtype="int32")
    mapper[site_ids + 1] = np.arange(len(site_ids))
    site = mapper[df.site.to_numpy() + 1]
    start, finish = df.start.to_numpy() - begin, df.end.to_numpy() - begin
    has_start = (site >= 0) & (start >= 0) & (start < hours * 3600)
    starts = np.bincount(site[has_start] * hours + start[has_start] // 3600,
                         minlength=len(site_ids) * hours).reshape(-1, hours).astype("int32")
    overlaps = (site >= 0) & (start < hours * 3600) & (finish > 0) & (finish > start)
    site, start, finish = site[overlaps], start[overlaps], finish[overlaps]
    start = start.clip(0, hours * 3600)
    finish = finish.clip(0, hours * 3600)
    first, last = start // 3600, (finish - 1) // 3600
    same = first == last
    pos = np.bincount(site[same] * hours + first[same], weights=(finish - start)[same],
                      minlength=len(site_ids) * hours)
    site, first, last, start, finish = (v[~same] for v in (site, first, last, start, finish))
    pos += np.bincount(site * hours + first, weights=(first + 1) * 3600 - start, minlength=len(pos))
    pos += np.bincount(site * hours + last, weights=finish - last * 3600, minlength=len(pos))
    wider = (last - first) > 1
    delta = (np.bincount(site[wider] * hours + first[wider] + 1, minlength=len(pos))
             - np.bincount(site[wider] * hours + last[wider], minlength=len(pos))).reshape(-1, hours)
    seconds = pos.reshape(-1, hours) + 3600 * delta.cumsum(axis=1)
    return (seconds / 3600).astype("float32"), starts


def hourly_features(load, active, week_slot, prefix_starts, train_hours):
    sites, hours = load.shape
    flat = np.empty((sites, hours, 13), dtype="float32")
    prior = np.zeros_like(load)
    prior[:, 1:] = load[:, :-1]
    flat[:, :, 0] = prior
    for column, lag in [(1, 2), (2, 24), (3, 168)]:
        flat[:, :lag, column] = np.nan
        flat[:, lag:, column] = load[:, :-lag]
    cumulative = np.pad(load.cumsum(axis=1, dtype="float64"), ((0, 0), (1, 0)))
    for column, window in [(4, 3), (5, 24)]:
        flat[:, :window, column] = np.nan
        flat[:, window:, column] = (cumulative[:, window:hours] - cumulative[:, :hours-window]) / window
    flat[:, :, 6] = np.sin((week_slot % 24) * np.pi / 12)
    flat[:, :, 7] = np.cos((week_slot % 24) * np.pi / 12)
    flat[:, :, 8] = week_slot // 24
    flat[:, :, 9] = np.log1p(prefix_starts)[:, None]
    active_share = active[:, :train_hours].mean(axis=1)
    flat[:, :, 10] = active_share[:, None]
    profile = seasonal_profile(load, week_slot, train_hours)
    flat[:, :, 11] = profile[:, week_slot]
    flat[:, :, 12] = np.log1p(prior.sum(axis=0))
    return flat, profile, active_share


def seasonal_profile(values, week_slot, stop):
    return np.column_stack([values[:, :stop][:, week_slot[:stop] == h].mean(axis=1)
                            for h in range(168)])


def load_scores(y, pred, local_threshold):
    error = pred - y
    active = y > 0
    peaks = (y >= local_threshold) & active
    return {"mae_sessions": float(np.abs(error).mean()), "rmse_sessions": float(np.sqrt(np.mean(error**2))),
            "wape": float(np.abs(error).sum() / y.sum()) if active.any() else None,
            "active_mae_sessions": float(np.abs(error[active]).mean()) if active.any() else None,
            "peak_mae_sessions": float(np.abs(error[peaks]).mean()) if peaks.any() else None, "n": int(len(y))}


def train_load(load, active, week_slot, prefix_starts, val_idx, test_idx, cfg):
    warmup = min(28 * 24, val_idx // 2)
    x, profile, active_share = hourly_features(load, active, week_slot, prefix_starts, warmup)
    n_sites, n_hours = load.shape
    flattened = x.reshape(-1, x.shape[-1])
    y = load.reshape(-1)
    fit_ids = (np.arange(n_sites)[:, None] * n_hours + np.arange(warmup, val_idx)).ravel()
    rng = np.random.default_rng(cfg["seed"])
    fit_ids = rng.choice(fit_ids, min(cfg["training_sample"], len(fit_ids)), replace=False)
    peak = np.quantile(load[:, :val_idx], 0.95, axis=1)
    seasonal = seasonal_profile(load, week_slot, val_idx)
    models = {}
    for name, leaves in [("hgb_small", 19), ("hgb", 35)]:
        model = HistGradientBoostingRegressor(
            max_iter=160, max_leaf_nodes=leaves, min_samples_leaf=55, early_stopping=False,
            learning_rate=0.10, l2_regularization=1, random_state=cfg["seed"])
        models[name] = model.fit(flattened[fit_ids], y[fit_ids])

    def evaluate(first, last, choices):
        actual = load[:, first:last].ravel()
        limit = np.repeat(peak, last-first)
        previous = load[:, first-1:last-1]
        weekly = load[:, first-168:last-168]
        result = {"last_hour": load_scores(actual, previous.ravel(), limit),
                  "last_week": load_scores(actual, weekly.ravel(), limit),
                  "seasonal_mean": load_scores(actual, seasonal[:, week_slot[first:last]].ravel(), limit)}
        predictions = {}
        for name in choices:
            forecast = models[name].predict(x[:, first:last].reshape(-1, x.shape[-1])).clip(0)
            result[name] = load_scores(actual, forecast, limit)
            predictions[name] = forecast.reshape(-1, last-first)
        return result, predictions

    validation, _ = evaluate(val_idx, test_idx, models)
    choice = min(models, key=lambda n: validation[n]["mae_sessions"])
    results, forecasts = evaluate(test_idx, n_hours, [choice])
    model_data = {"model": models[choice], "profile": profile, "train_peak": peak, "seasonal": seasonal,
                  "prefix_starts": prefix_starts, "prefix_active_share": active_share}
    return {"model": choice, "fit_rows": len(fit_ids), "sites": n_sites, "validation": validation,
            "test": results}, forecasts[choice], model_data


def gap_events(load, starts, expected, network_z, missing_share, sites_near, week_slot, thresholds):
    min_age, min_expect = thresholds
    active = (load > 0) | (starts > 0)
    total_hours = active.shape[1]
    pieces = []
    for j, mask in enumerate(active):
        switches = np.diff(np.r_[False, ~mask, False].astype("int8"))
        beginnings = np.flatnonzero(switches == 1)
        finishes = np.flatnonzero(switches == -1)
        keep = (beginnings >= 24) & (finishes - beginnings >= min_age)
        for_starts, for_ends = beginnings[keep], finishes[keep]
        if not len(for_starts):
            continue
        asof = for_starts + min_age
        anticipated = sum(expected[j, asof - i - 1] for i in range(min_age)) / min_age
        keep = anticipated >= min_expect
        first, last, asof, anticipated = (v[keep] for v in (for_starts, for_ends, asof, anticipated))
        keep = asof < total_hours
        first, last, asof, anticipated = (v[keep] for v in (first, last, asof, anticipated))
        neighbor_idx = sites_near[j]
        neighbor_active = (active[neighbor_idx[:, None], asof - 1].mean(axis=0)
                           if len(neighbor_idx) else np.full(len(asof), np.nan))
        earlier_load = sum(load[j, first - lag] for lag in range(1, 25)) / 24
        pieces.append(pd.DataFrame({
            "row": j, "first": first, "last": last, "asof": asof, "hours": last-first,
            "censored": last == total_hours, "expected": anticipated,
            "neighbor_active": neighbor_active, "earlier_load": earlier_load,
            "network_ratio": network_z[asof-1], "missing_share": missing_share[asof-1],
            "hour_sin": np.sin((asof % 24) * np.pi / 12), "hour_cos": np.cos((asof % 24) * np.pi / 12),
            "weekend": (week_slot[asof] // 24 >= 5).astype("int8"),
        }))
    return pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()


def binary_metrics(truth, probability, threshold):
    guess = probability >= threshold
    p, r, f, _ = precision_recall_fscore_support(truth, guess, average="binary", zero_division=0)
    return {"precision": float(p), "recall": float(r), "f1": float(f), "alerts": int(guess.sum()),
            "tp": int((guess & truth).sum()), "fp": int((guess & ~truth).sum()),
            "fn": int((~guess & truth).sum()), "tn": int((~guess & ~truth).sum())}


def outages(load, starts, site_ids, locations, network_starts, missing_share, week_slot, begin,
            val_idx, test_idx, cfg):
    age = cfg["alert_after_hours"]
    long = cfg["long_gap_hours"]
    warmup = 28 * 24
    profile = seasonal_profile(load, week_slot, warmup)
    expect = profile[:, week_slot]
    network_profile = seasonal_profile(network_starts[None, :], week_slot, warmup)[0]
    ratio = network_starts / np.maximum(network_profile[week_slot], 1)
    coordinate = np.radians(locations.loc[site_ids, ["lat", "lon"]].to_numpy())
    near = BallTree(coordinate, metric="haversine").query(
        coordinate, k=min(6, len(site_ids)), return_distance=False)[:, 1:]
    events = gap_events(load, starts, expect, ratio, missing_share, near, week_slot,
                        (age, cfg["minimum_site_expected_sessions"]))
    if events.empty:
        raise ValueError("Inactivity replay found no periods that meet the configured alert criteria")
    fit = events[(events["first"] >= warmup) & (events["last"] < val_idx)]
    validation = events[(events["first"] >= val_idx) & (events["last"] < test_idx)]
    scored = events[(events["first"] >= test_idx)].copy()
    complete = ~scored.censored.to_numpy()
    cols = ["expected", "neighbor_active", "earlier_load", "network_ratio",
            "missing_share", "hour_sin", "hour_cos", "weekend"]
    train_y = fit.hours.to_numpy()
    val_y = validation.hours.to_numpy()
    if len(np.unique(train_y >= long)) < 2:
        raise ValueError("The training period needs both short and long closed inactivity intervals")
    if not len(val_y) or not complete.any():
        raise ValueError("Validation and test periods need closed inactivity intervals")
    pred = HistGradientBoostingRegressor(
        loss="absolute_error", max_leaf_nodes=22, max_iter=145, min_samples_leaf=45,
        early_stopping=False, random_state=cfg["seed"]).fit(fit[cols], train_y)
    risk = HistGradientBoostingClassifier(
        max_leaf_nodes=22, max_iter=145, min_samples_leaf=45, early_stopping=False,
        random_state=cfg["seed"]).fit(fit[cols], train_y >= long)
    pval = risk.predict_proba(validation[cols])[:, 1]
    thresholds = np.unique(np.r_[0.5, np.quantile(pval, np.linspace(0.10, 0.98, 70))])
    cutoff = max(thresholds, key=lambda t: (binary_metrics(val_y >= long, pval, t)["f1"], t))
    scored["prediction"] = pred.predict(scored[cols]).clip(age)
    scored["probability"] = risk.predict_proba(scored[cols])[:, 1]
    scored["alert"] = scored.probability >= cutoff
    truth = scored.hours.to_numpy()[complete]
    scores = scored.probability.to_numpy()[complete]
    estimates = scored.prediction.to_numpy()[complete]
    prior = float(np.median(train_y))
    alert_score = binary_metrics(truth >= long, scores, cutoff)
    alert_score.update({"average_precision": float(average_precision_score(truth >= long, scores))
                        if (truth >= long).any() else None,
                        "roc_auc": float(roc_auc_score(truth >= long, scores))
                        if len(np.unique(truth >= long)) == 2 else None,
                        "prevalence": float((truth >= long).mean())})
    examples = []
    masks = [(scored.alert & ~scored.censored & (scored.hours >= long), "tp"),
             (scored.alert & ~scored.censored & (scored.hours < long), "fp"),
             (~scored.alert & ~scored.censored & (scored.hours >= long), "fn"),
             (scored.censored, "censored"),
             (scored.alert & (scored.network_ratio < .65), "network_signal")]
    used = set()
    for mask, label in masks:
        excerpt = scored.loc[mask & ~scored.index.isin(used)].sort_values("probability", ascending=False)
        if excerpt.empty:
            continue
        idx = excerpt.index[0]
        used.add(idx)
        item = excerpt.iloc[0]
        row, event_start, asof = int(item.row), int(item["first"]), int(item["asof"])
        t0 = event_start - 12
        # Keep the first returning hour visible when revealing a closed episode.
        t1 = min(max(event_start + 36, int(item["last"]) + 1), load.shape[1])
        if item.network_ratio < 0.65:
            diagnosis = "shared_drop"
        elif item.missing_share > 0.25:
            diagnosis = "missing_location"
        elif item.neighbor_active >= 0.6:
            diagnosis = "local_silence"
        elif not np.isfinite(item.neighbor_active):
            diagnosis = "unknown_neighbors"
        else:
            diagnosis = "weak_activity"
        examples.append({"label": label, "site": int(site_ids[row]),
                         "start": timestamp(begin + event_start * 3600), "as_of": timestamp(begin + asof * 3600),
                         "predicted_h": round(float(item.prediction), 2), "p_long": float(item.probability),
                         "alert": bool(item.alert), "actual_h": None if item.censored else int(item.hours),
                         "observed_h": int(item.hours), "expected_sessions": float(item.expected),
                         "neighbors_active": float(item.neighbor_active) if np.isfinite(item.neighbor_active) else None,
                         "city_activity_ratio": float(item.network_ratio),
                         "missing_share": float(item.missing_share), "diagnosis": diagnosis,
                         "series_start": timestamp(begin + t0 * 3600), "known_points": asof-t0,
                         "actual_series": load[row, t0:t1].round(4).tolist(),
                         "expected_series": expect[row, t0:t1].round(4).tolist()})
    result = {"fit_events": len(fit), "validation_events": len(validation), "test_complete": int(complete.sum()),
              "test_censored": int((~complete).sum()), "cutoff": float(cutoff),
              "long_hours": long, "observed_hours_at_scoring": age, "median_baseline_h": prior,
              "validation_mae_h": float(np.abs(pred.predict(validation[cols]).clip(age)-val_y).mean()),
              "test_mae_h": float(np.abs(estimates-truth).mean()),
              "test_median_baseline_mae_h": float(np.abs(truth-prior).mean()),
              "test_median_ae_h": float(np.median(np.abs(estimates-truth))),
              "test_p90_ae_h": float(np.quantile(np.abs(estimates-truth), .90)),
              "true_long": int((truth >= long).sum()), "classification": alert_score, "examples": examples}
    return result, {"duration": pred, "classifier": risk, "threshold": cutoff, "features": cols,
                    "profile": profile, "network_profile": network_profile, "neighbors": near}


def analyze_network(df, locations, limits, cfg):
    begin, val, test, end = limits
    start = df.start.to_numpy()
    n_hours, val_idx, test_idx = [(value - begin) // 3600 for value in (end, val, test)]
    history = df.loc[(start >= begin) & (start < val) & (df.site >= 0), ["site", "start"]]
    history["day"] = history.start // 86400
    train_days = history.groupby("site").day.nunique()
    site_ids = train_days[train_days >= cfg["minimum_site_train_days"]].index.to_numpy()
    if not len(site_ids):
        raise ValueError("No sites meet minimum_site_train_days in the training period")
    load, starts = hourly_panels(df, site_ids, begin, end, len(locations))
    active = (load > 0) | (starts > 0)
    week_slot = ((begin // 3600 + 72) + np.arange(n_hours)) % 168
    counts_train = np.bincount(history.site, minlength=len(locations))[site_ids]
    del history
    within = (start >= begin) & (start < end)
    network_starts = np.bincount((start[within] - begin) // 3600, minlength=n_hours)
    missing = within & (df.site.to_numpy() < 0)
    network_missing = np.bincount((start[missing] - begin) // 3600, minlength=n_hours)
    missing_share = network_missing / np.maximum(network_starts, 1)
    # This history-derived forecast feature is frozen before the earliest fitted target.
    prefix = (start >= begin) & (start < begin + 28 * 86400) & (df.site.to_numpy() >= 0)
    counts_prefix = np.bincount(df.site.to_numpy()[prefix], minlength=len(locations))[site_ids]
    summary, forecast, load_model = train_load(load, active, week_slot, counts_prefix, val_idx, test_idx, cfg)
    outage_result, outage_model = outages(load, starts, site_ids, locations, network_starts, missing_share,
                                          week_slot, begin, val_idx, test_idx, cfg)
    summary.update({"hours": n_hours, "all_sites": len(locations),
                    "eligible_train_site_session_share": float(counts_train.sum() / (
                        (start >= begin) & (start < val) & (df.site >= 0)).sum()),
                    "test_zero_activity_share": float((~active[:, test_idx:]).mean()),
                    "hour_of_day": [{"hour": h, "actual": float(load[:, test_idx:][:, np.arange(
                        n_hours-test_idx) % 24 == h].mean()), "prediction": float(forecast[:, np.arange(
                        n_hours-test_idx) % 24 == h].mean())} for h in range(24)]})
    return summary, outage_result, {"load": load_model, "outage": outage_model, "sites": site_ids}
