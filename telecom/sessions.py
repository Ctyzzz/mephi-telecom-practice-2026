"""Time-aware session features, duration regression and station ranking."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error

from .data import timestamp


def temporal(df):
    start = df.start.to_numpy()
    user = df.user.to_numpy()
    site = df.site.to_numpy()
    left = np.empty(len(df), dtype=bool)
    left[0] = False
    left[1:] = user[1:] == user[:-1]
    same = left & (start == np.roll(start, 1))
    tied = same | np.roll(same, -1)
    prev = left & ~tied & ~np.roll(tied, 1)
    next_ok = np.roll(left, -1) & ~tied & ~np.roll(tied, -1)
    return start, site, prev, next_ok, tied


def duration_scores(actual, predicted):
    error = actual - predicted
    return {"mae_min": float(np.abs(error).mean()), "median_ae_min": float(np.median(np.abs(error))),
            "rmse_min": float(np.sqrt(np.mean(error ** 2))),
            "rmsle": float(np.sqrt(np.mean((np.log1p(actual) - np.log1p(predicted)) ** 2)))}


def duration_model(df, limits, cfg):
    begin, val, test, end = limits
    start, site, prev, _, _ = temporal(df)
    finish = df.end.to_numpy()
    user = df.user.to_numpy()
    minutes = (finish - start) / 60
    epoch_day = start // 86400
    hour = start % 86400 / 3600
    weekday = (epoch_day + 3) % 7
    site_index = site + 1
    history = (start >= begin) & (start < val) & (finish < val)
    test_ok = (start >= test) & (start < end) & (finish < end)
    val_ok = (start >= val) & (start < test) & (finish < test)
    warmup_end = begin + 30 * 86400
    train_idx = np.flatnonzero(history & (start >= warmup_end))
    if not len(train_idx) or not val_ok.any() or not test_ok.any():
        raise ValueError("Duration modelling needs completed sessions in all three periods")
    baseline = float(np.median(minutes[history]))
    known_before = prev & (np.roll(finish, 1) <= start)
    # No current end, next event, or whole-period profile enters these features.
    x = pd.DataFrame({
        "hour_sin": np.sin(hour * np.pi / 12).astype("float32"),
        "hour_cos": np.cos(hour * np.pi / 12).astype("float32"),
        "weekday": weekday.astype("float32"),
        "weekend": (weekday >= 5).astype("float32"),
        "previous_start_gap_log": np.where(
            prev, np.log1p(np.maximum(0, start - np.roll(start, 1)) / 60), np.nan).astype("float32"),
        "previous_completed_duration_log": np.where(
            known_before, np.log1p(np.roll(minutes, 1)), np.nan).astype("float32"),
        "previous_finished_gap_log": np.where(
            known_before, np.log1p(np.maximum(0, start - np.roll(finish, 1)) / 60), np.nan).astype("float32"),
        "same_site_as_previous": np.where(
            prev & (site >= 0) & (np.roll(site, 1) >= 0), site == np.roll(site, 1), np.nan).astype("float32"),
        "site_missing": (site < 0).astype("float32"),
    })
    # Freeze the profiles after the first 30 days, before fitting the model.
    warmup = (start >= begin) & (start < warmup_end) & (finish < warmup_end)
    by_user = pd.Series(minutes[warmup]).groupby(user[warmup]).median()
    by_site = pd.Series(minutes[warmup]).groupby(site_index[warmup]).median()
    x["june_user_median_log"] = np.log1p(pd.Series(user).map(by_user)).astype("float32")
    x["june_site_median_log"] = np.log1p(pd.Series(site_index).map(by_site)).astype("float32")
    x["june_site_frequency_log"] = np.log1p(np.bincount(
        site_index[warmup], minlength=int(site_index.max()) + 1)[site_index]).astype("float32")
    rng = np.random.default_rng(cfg["seed"])
    train_idx = np.sort(rng.choice(train_idx, min(len(train_idx), cfg["training_sample"]), replace=False))
    x_val, y_val = x.loc[val_ok], minutes[val_ok]
    models = {}
    configs = {"hgb_log": ("squared_error", 31, 150), "hgb_median": ("absolute_error", 31, 145)}
    validation = {"train_median": duration_scores(y_val, np.full(len(y_val), baseline))}
    for name, (loss, leaves, iterations) in configs.items():
        model = HistGradientBoostingRegressor(
            loss=loss, max_leaf_nodes=leaves, max_iter=iterations, learning_rate=0.09,
            min_samples_leaf=65, l2_regularization=1, early_stopping=False, random_state=cfg["seed"])
        target = minutes[train_idx]
        model.fit(x.iloc[train_idx], np.log1p(target) if name == "hgb_log" else target)
        models[name] = model
        prediction = predict_duration(name, model, x_val)
        validation[name] = duration_scores(y_val, prediction)
    choice = min(models, key=lambda n: validation[n]["mae_min"])
    x_test, y_test = x.loc[test_ok], minutes[test_ok]
    pred = predict_duration(choice, models[choice], x_test)
    importance_ids = rng.choice(len(y_val), min(8000, len(y_val)), replace=False)
    def score(estimator, features, target):
        return -mean_absolute_error(target, predict_duration(choice, estimator, features))
    importance = permutation_importance(models[choice], x_val.iloc[importance_ids],
                                        y_val[importance_ids], scoring=score, n_repeats=3,
                                        random_state=cfg["seed"]).importances_mean
    parts = {}
    for label, mask in {"known_site": site[test_ok] >= 0, "missing_site": site[test_ok] < 0,
                        "under_5m": y_test < 5, "over_60m": y_test >= 60}.items():
        if mask.any():
            parts[label] = {"n": int(mask.sum()), **duration_scores(y_test[mask], pred[mask])}
    ids = np.argsort(start[test_ok], kind="stable")
    ids = ids[np.linspace(0, len(ids)-1, 8, dtype=int)]
    examples = [{"time": timestamp(start[test_ok][i]), "actual_min": round(float(y_test[i]), 2),
                 "predicted_min": round(float(pred[i]), 2)} for i in ids]
    return {
        "model": choice, "fit_rows": len(train_idx), "validation_rows": len(y_val), "test_rows": len(y_test),
        "unresolved_at_test_end": int(((start >= test) & (start < end) & (finish >= end)).sum()),
        "validation": validation,
        "test": {"train_median": duration_scores(y_test, np.full(len(y_test), baseline)),
                 choice: duration_scores(y_test, pred)},
        "errors": parts,
        "important_features": dict(sorted(zip(x.columns, importance.tolist()), key=lambda pair: -pair[1])[:5]),
        "examples": examples,
    }, {"model": models[choice], "name": choice, "user_medians": by_user, "site_medians": by_site,
        "site_counts": np.bincount(site_index[warmup], minlength=int(site_index.max()) + 1),
        "baseline": baseline}


def predict_duration(name, model, features):
    prediction = model.predict(features)
    return np.maximum(0, np.expm1(prediction) if name == "hgb_log" else prediction)


class StationTable:
    """Top five candidates, with conditional frequencies from pre-validation labels."""

    def __init__(self, keys, targets):
        counts = pd.DataFrame({"key": keys, "target": targets}).value_counts(sort=False).rename("n").reset_index()
        counts["support"] = counts.groupby("key", sort=False).n.transform("sum")
        counts.sort_values(["key", "n", "target"], ascending=[True, False, True], inplace=True)
        counts["rank"] = counts.groupby("key", sort=False).cumcount()
        counts = counts[counts["rank"] < 5]
        keys, inverse = np.unique(counts.key.to_numpy(), return_inverse=True)
        self.keys = keys
        ranks = counts["rank"].to_numpy()
        self.sites = np.full((len(keys) + 1, 5), -1, dtype="int32")
        self.freq = np.zeros_like(self.sites, dtype="float32")
        self.support = np.zeros(len(keys) + 1, dtype="int32")
        self.sites[inverse, ranks] = counts.target
        self.freq[inverse, ranks] = counts.n / counts.support
        self.support[inverse] = counts.support

    def lookup(self, keys):
        if not len(self.keys):
            fallback = np.zeros(len(keys), dtype=np.intp)
            return self.sites[fallback], self.freq[fallback], self.support[fallback]
        idx = np.searchsorted(self.keys, keys)
        safe = idx.clip(0, len(self.keys) - 1)
        idx[(idx >= len(self.keys)) | (self.keys[safe] != keys)] = len(self.keys)
        return self.sites[idx], self.freq[idx], self.support[idx]


def rank_station(table, keys, weights):
    choices, scores = [], []
    for name, weight in weights.items():
        candidate, freq, n = table[name].lookup(keys[name])
        choices.append(candidate)
        scores.append(weight * freq * (n / (n + 4))[:, None])
    candidates = np.concatenate(choices, axis=1)
    scores = np.concatenate(scores, axis=1)
    points = np.zeros_like(scores)
    for j in range(candidates.shape[1]):
        points[:, j] = ((candidates == candidates[:, j:j+1]) * scores).sum(axis=1)
    points[candidates < 0] = -1
    result = np.full((len(candidates), 5), -1, dtype="int32")
    for rank in range(result.shape[1]):
        col = points.argmax(axis=1)
        station = candidates[np.arange(len(col)), col]
        station = np.where(points[np.arange(len(col)), col] >= 0, station, -1)
        result[:, rank] = station
        points[candidates == station[:, None]] = -1
    return result


def station_scores(actual, predictions):
    hit = actual[:, None] == predictions
    return {"top_1": float(hit[:, 0].mean()), "top_3": float(hit[:, :3].any(axis=1).mean()),
            "top_5": float(hit.any(axis=1).mean()), "mrr_5": float((hit / np.arange(1, 6)).sum(axis=1).mean())}


def station_model(df, n_sites, limits):
    begin, val, test, end = limits
    start, site, _, next_ok, _ = temporal(df)
    nxt = np.roll(site, -1)
    next_start = np.roll(start, -1)
    user = df.user.to_numpy().astype("int64")
    slot = (start // 14400) % 6
    index = site.astype("int64") + 1
    codes = {"user_site": user * (n_sites + 1) + index, "user": user, "site_slot": index * 6 + slot,
             "site": index, "global": np.zeros(len(df), dtype="int8")}
    valid = next_ok & (nxt >= 0)
    # The current site is available at session start when the source recorded one.
    train = valid & (start >= begin) & (next_start < val)
    october = np.flatnonzero(valid & (start >= val) & (next_start < test))
    november = np.flatnonzero(valid & (start >= test) & (next_start < end))
    if not train.any() or not len(october) or not len(november):
        raise ValueError("Station ranking needs unambiguous transitions with known destinations in all three periods")
    tables = {name: StationTable(key[train], nxt[train]) for name, key in codes.items()}
    variants = {"site_markov": {"site": 1.0, "global": 0.05},
                "personal": {"user": 0.84, "site": 0.2, "global": 0.03},
                "blend": {"user_site": 1.50, "user": 0.65, "site_slot": 0.27, "site": 0.38, "global": 0.03},
                "blend_site": {"user_site": 1.5, "user": 0.34, "site_slot": 0.40, "site": 0.70, "global": 0.03}}

    def predict(indices, weights):
        batches = np.array_split(indices, max(1, (len(indices) + 14999) // 15000))
        return np.concatenate([rank_station(tables, {k: codes[k][chunk] for k in weights}, weights)
                               for chunk in batches])

    def repeat(indices):
        guess = np.full((len(indices), 5), -1, dtype="int32")
        guess[:, 0] = site[indices]
        return guess

    validation = {"repeat_site": station_scores(nxt[october], repeat(october))}
    for name, weights in variants.items():
        validation[name] = station_scores(nxt[october], predict(october, weights))
    choice = max(variants, key=lambda n: validation[n]["mrr_5"])
    prediction = predict(november, variants[choice])
    known = np.isin(nxt[november], np.unique(nxt[train]))
    splits = {}
    for label, mask in {"same_site": site[november] == nxt[november],
                        "different_known_current": (site[november] >= 0) & (site[november] != nxt[november]),
                        "unknown_current": site[november] < 0,
                        "unseen_target": ~known}.items():
        if mask.any():
            splits[label] = {"n": int(mask.sum()), **station_scores(nxt[november][mask], prediction[mask])}
    examples = []
    chronological = np.argsort(start[november], kind="stable")
    for i in chronological[np.linspace(0, len(november)-1, 8, dtype=int)]:
        ix = november[i]
        examples.append({"time": timestamp(start[ix]), "current": int(site[ix]), "actual": int(nxt[ix]),
                         "prediction": [int(v) for v in prediction[i, :3] if v >= 0]})
    return {
        "model": choice, "train_rows": int(train.sum()), "validation_rows": len(october), "test_rows": len(november),
        "coverage": float(len(november) / ((start >= test) & (start < end)).sum()),
        "validation": validation, "errors": splits, "examples": examples,
        "test": {"repeat_site": station_scores(nxt[november], repeat(november)),
                 "site_markov": station_scores(nxt[november], predict(november, variants["site_markov"])),
                 choice: station_scores(nxt[november], prediction)},
    }, {"tables": tables, "weights": variants[choice], "n_sites": n_sites}
