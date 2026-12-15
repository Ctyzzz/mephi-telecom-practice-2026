"""User profiles and interpretable mobility-anomaly triage."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import adjusted_rand_score, average_precision_score, roc_auc_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from .data import distance, timestamp
from .sessions import temporal


def moves(df, locations):
    start, site, prev, _, _ = temporal(df)
    last_site = np.roll(site, 1)
    gap = (start - np.roll(start, 1)) / 60
    valid = prev & (site >= 0) & (last_site >= 0) & (gap > 0) & (gap <= 1440)
    ix = np.flatnonzero(valid)
    gap = gap[ix]
    lat, lon = locations.lat.to_numpy(), locations.lon.to_numpy()
    km = distance(lat[last_site[ix]], lon[last_site[ix]], lat[site[ix]], lon[site[ix]])
    return ix, gap, km, last_site[ix]


def user_profiles(df, move_idx, move_km, begin, end):
    period = (df.start >= begin) & (df.start < end)
    obs = df.loc[period].copy()
    obs["day"] = obs.start // 86400
    obs["night"] = (obs.start % 86400 < 6 * 3600).astype("float32")
    obs["duration"] = (obs.end - obs.start).where(obs.end < end) / 60
    profiles = obs.groupby("user").agg(
        observations=("site", "size"), active_days=("day", "nunique"),
        nighttime_share=("night", "mean"), median_duration_min=("duration", "median"))
    known = obs.loc[obs.site >= 0]
    profiles["known_obs"] = known.groupby("user").size()
    # Count distinct locations within each day so longer windows do not depress this rate.
    daily_sites = known.groupby(["user", "day"]).site.nunique()
    profiles["sites_per_active_day"] = daily_sites.groupby(level="user").sum() / profiles.active_days
    peak = known.groupby(["user", "site"]).size().groupby(level=0).max()
    profiles["main_site_share"] = peak / profiles.known_obs
    eligible_moves = period.to_numpy()[move_idx]
    # A previous event outside the window is excluded using its actual timestamp.
    eligible_moves &= df.start.to_numpy()[move_idx - 1] >= begin
    leg = pd.DataFrame({"user": df.user.to_numpy()[move_idx[eligible_moves]],
                        "change": move_km[eligible_moves] > 0.05, "distance": move_km[eligible_moves]})
    profiles["site_change_share"] = leg.groupby("user").change.mean()
    profiles["mean_leg_km"] = leg.groupby("user").distance.mean()
    profiles["sessions_per_day"] = profiles.observations / ((end - begin) / 86400)
    profiles["active_day_share"] = profiles.active_days / ((end - begin) / 86400)
    columns = ["sessions_per_day", "active_day_share", "sites_per_active_day", "main_site_share",
               "median_duration_min", "nighttime_share", "site_change_share", "mean_leg_km"]
    eligible = (profiles.known_obs >= 25) & (profiles.active_days >= 7)
    return profiles.loc[eligible, columns].dropna(), len(profiles)


def cluster_profiles(df, move_idx, move_km, limits, cfg):
    begin, val, test, end = limits
    historical, all_users = user_profiles(df, move_idx, move_km, begin, val)
    october, _ = user_profiles(df, move_idx, move_km, val, test)
    november, november_users = user_profiles(df, move_idx, move_km, test, end)
    logged = ["sessions_per_day", "sites_per_active_day", "median_duration_min", "mean_leg_km"]
    if len(historical) < 3 or len(october) < 3 or november.empty:
        raise ValueError("Clustering needs eligible user profiles in all three periods")

    def transform(frame):
        x = frame.copy()
        x[logged] = np.log1p(x[logged])
        return x

    scaler = StandardScaler().fit(transform(historical))
    train_z = scaler.transform(transform(historical))
    val_z = scaler.transform(transform(october))
    models, compare = {}, {}
    max_k = min(6, len(historical) - 1, len(np.unique(train_z, axis=0)))
    for k in range(2, max_k + 1):
        model = KMeans(n_clusters=k, n_init=12, random_state=cfg["seed"]).fit(train_z)
        val_labels = model.predict(val_z)
        train_score = silhouette(train_z, model.labels_, cfg["seed"])
        val_score = silhouette(val_z, val_labels, cfg["seed"])
        compare[k] = {"train_silhouette": train_score, "validation_silhouette": val_score,
                      "min_train_share": float(np.bincount(model.labels_, minlength=k).min() / len(train_z))}
        if val_score is not None:
            models[k] = model
    if not models:
        raise ValueError("No clustering candidate has enough occupied groups for a validation silhouette")
    chosen = max(models, key=lambda k: compare[k]["validation_silhouette"])
    model = models[chosen]
    test_z = scaler.transform(transform(november))
    labels = model.predict(test_z)
    overlap = october.index.intersection(november.index)
    prev_labels = pd.Series(model.predict(val_z), index=october.index).loc[overlap]
    next_labels = pd.Series(labels, index=november.index).loc[overlap]
    centers = historical.assign(cluster=model.labels_).groupby("cluster")
    profiles = [{"cluster": int(i) + 1, "train_users": int((model.labels_ == i).sum()),
                 "test_users": int((labels == i).sum()), **values}
                for i, values in centers.median().to_dict("index").items()]
    test_silhouette = silhouette(test_z, labels, cfg["seed"])
    return {"k": chosen, "train_users": len(historical), "all_train_users": all_users,
            "test_users": len(november), "all_test_users": november_users, "common_users": len(overlap),
            "test_silhouette": test_silhouette,
            "october_november_ari": float(adjusted_rand_score(prev_labels, next_labels)) if len(overlap) > 1 else None,
            "same_cluster_share": float((prev_labels == next_labels).mean()) if len(overlap) else None,
            "experiments": compare,
            "profiles": profiles}, {"scaler": scaler, "model": model, "logged": logged}


def silhouette(features, labels, seed):
    size = min(3500, len(features))
    if size < len(features):
        indices = np.random.RandomState(seed).permutation(len(features))[:size]
        features, labels = features[indices], labels[indices]
    if not 1 < len(np.unique(labels)) < size:
        return None
    return float(silhouette_score(features, labels))


def movement_anomalies(df, locations, ix, gap, km, last_site, limits, cfg):
    begin, val, test, end = limits
    start = df.start.to_numpy()[ix]
    site = df.site.to_numpy()[ix]
    finish = df.end.to_numpy()[ix - 1]
    train = (start >= begin) & (start < val)
    october = (start >= val) & (start < test)
    november = (start >= test) & (start < end)
    if not all(mask.any() for mask in (train, october, november)):
        raise ValueError("Mobility anomaly detection needs time-ordered transitions in all three periods")
    site_counts = np.bincount(site[train], minlength=len(locations))

    def features(leg_km, gap_min, ids, prev, overlap, time):
        speed = leg_km * 60 / np.maximum(gap_min, 1 / 60)
        return np.column_stack((np.log1p(leg_km), np.log1p(gap_min), np.log1p(speed),
                                (ids != prev).astype("float32"), overlap.astype("float32"),
                                np.log1p(site_counts[ids]), np.cos((time % 86400) * 2 * np.pi / 86400)))

    x = features(km, gap, site, last_site, finish > start, start).astype("float32")
    rng = np.random.default_rng(cfg["seed"])
    train_ids = np.flatnonzero(train)
    fit_ids = rng.choice(train_ids, min(140000, len(train_ids)), replace=False)
    model = IsolationForest(n_estimators=100, max_samples=min(512, len(fit_ids)),
                            random_state=cfg["seed"], n_jobs=cfg["threads"]).fit(x[fit_ids])
    val_s = -model.score_samples(x[october])
    threshold = float(np.quantile(val_s, 1 - cfg["anomaly_tail_fraction"]))
    test_ids = np.flatnonzero(november)
    test_s = np.concatenate([-model.score_samples(x[chunk])
                             for chunk in np.array_split(test_ids, min(12, len(test_ids)))])
    flags = test_s >= threshold
    speed_threshold = float(np.quantile(x[october, 2], 1 - cfg["anomaly_tail_fraction"]))

    candidates = test_ids[(gap[test_ids] >= 1.5) & (gap[test_ids] <= 6) & (km[test_ids] <= 1)]
    active_sites = np.flatnonzero(site_counts > 30)
    source = rng.choice(candidates, min(2500, len(candidates)), replace=False) if len(active_sites) else candidates[:0]
    # Swap the destination to a real, training-observed site 8–35 km away.
    coord_lat, coord_lon = locations.lat.to_numpy(), locations.lon.to_numpy()
    random_sites = rng.choice(active_sites, size=(len(source), 25), replace=True)
    origin = last_site[source]
    candidate_km = distance(coord_lat[origin, None], coord_lon[origin, None],
                            coord_lat[random_sites], coord_lon[random_sites])
    far = (candidate_km >= 8) & (candidate_km <= 35)
    chosen_col = far.argmax(axis=1)
    found = far.any(axis=1)
    picked = random_sites[np.arange(len(source)), chosen_col][found]
    synthetic_km = candidate_km[np.arange(len(source)), chosen_col][found]
    source = source[found]
    synthetic_x = features(synthetic_km, gap[source], picked, last_site[source],
                           finish[source] > start[source], start[source])
    y = np.r_[np.zeros(len(source)), np.ones(len(source))]

    def stress(normal, changed, cutoff):
        score = np.r_[normal, changed]
        return {"roc_auc": float(roc_auc_score(y, score)),
                "average_precision": float(average_precision_score(y, score)),
                "injected_recall": float((changed >= cutoff).mean()),
                "original_flag_rate": float((normal >= cutoff).mean())}

    stress_results = None
    if len(source):
        stress_results = {"isolation_forest": stress(-model.score_samples(x[source]),
                                                     -model.score_samples(synthetic_x), threshold),
                          "speed_rule": stress(x[source, 2], synthetic_x[:, 2], speed_threshold)}
    examples = []
    flagged = np.flatnonzero(flags)
    for pos in flagged[np.argsort(-test_s[flagged], kind="stable")[:8]]:
        i = test_ids[pos]
        speed = km[i] * 60 / gap[i]
        evidence = []
        if speed >= 130 and km[i] >= 1:
            evidence.append("high_apparent_speed")
        if finish[i] > start[i] and last_site[i] != site[i]:
            evidence.append("overlapping_sessions")
        if not evidence:
            evidence.append("unusual_combination")
        examples.append({"time": timestamp(start[i]), "gap_min": round(float(gap[i]), 2),
                         "distance_km": round(float(km[i]), 2), "speed_kmh": round(float(speed), 1),
                         "score": float(test_s[pos]), "evidence": evidence})
    return {"validation_moves": int(october.sum()), "test_moves": len(test_ids),
            "flags": int(flags.sum()), "flag_rate": float(flags.mean()), "threshold": threshold,
            "synthetic_pairs": len(source),
            "stress_test": stress_results,
            "examples": examples}, {"model": model, "threshold": threshold, "site_counts": site_counts}
