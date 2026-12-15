import unittest

import numpy as np
import pandas as pd

from telecom.mobility import silhouette, user_profiles
from telecom.network import gap_events, hourly_panels, load_scores
from telecom.sessions import StationTable, rank_station, temporal


class TemporalTests(unittest.TestCase):
    def test_exact_hour_intersections_and_instantaneous_start(self):
        sessions = pd.DataFrame({
            "start": [-1800, 1800, 3600, 9000, 13500, 50, 14400],
            "end": [1800, 3600, 3600, 12600, 16200, 100, 14500],
            "site": [0, 0, 0, 0, 0, -1, 0],
        })
        load, starts = hourly_panels(sessions, np.array([0]), 0, 14400, n_sites=1)
        np.testing.assert_array_equal(load, [[1.0, 0.0, 0.5, 0.75]])
        np.testing.assert_array_equal(starts, [[1, 1, 1, 1]])

    def test_ambiguous_starts_and_user_boundaries(self):
        sessions = pd.DataFrame({
            "start": [10, 11, 11, 14, 17, 18],
            "site": [0, 1, 1, 2, 0, -1],
            "user": [0, 0, 0, 0, 0, 1],
        })
        _, _, prev, nxt, tied = temporal(sessions)
        np.testing.assert_array_equal(tied, [False, True, True, False, False, False])
        np.testing.assert_array_equal(prev, [False, False, False, False, True, False])
        np.testing.assert_array_equal(nxt, [False, False, False, True, False, False])

    def test_rank_fuses_duplicate_candidates_and_falls_back(self):
        table = {
            "local": StationTable(np.array([2, 2, 2]), np.array([7, 7, 3])),
            "global": StationTable(np.array([0, 0, 0, 0]), np.array([7, 3, 8, 8])),
        }
        inputs = {"local": np.array([2, 9]), "global": np.array([0, 0])}
        result = rank_station(table, inputs, {"local": 1.0, "global": .5})
        np.testing.assert_array_equal(result[:, :3], [[7, 3, 8], [8, 3, 7]])

    def test_empty_station_table_has_missing_candidates(self):
        table = StationTable(np.array([], dtype=int), np.array([], dtype=int))
        sites, frequencies, support = table.lookup(np.array([2, 9]))
        np.testing.assert_array_equal(sites, np.full((2, 5), -1))
        np.testing.assert_array_equal(frequencies, np.zeros((2, 5)))
        np.testing.assert_array_equal(support, [0, 0])

    def test_gap_censoring_and_only_prior_activity_in_features(self):
        load = np.ones((2, 40), dtype="float32")
        load[0, 27:32] = 0
        load[1, 37:] = 0
        starts = np.zeros_like(load)
        series = np.arange(40, dtype=float)
        events = gap_events(load, starts, np.ones_like(load), series, series / 100,
                            np.array([[1], [0]]), np.arange(40) % 168, (2, 0.18))
        recovered, censored = events.iloc[0], events.iloc[1]
        self.assertEqual((recovered["asof"], recovered.hours), (29, 5))
        self.assertEqual(recovered.network_ratio, 28)
        self.assertFalse(recovered.censored)
        self.assertEqual((censored["asof"], censored.hours), (39, 3))
        self.assertTrue(censored.censored)

    def test_empty_gap_replay_and_zero_load_metrics(self):
        load = np.ones((1, 40))
        events = gap_events(load, load, load, np.ones(40), np.zeros(40),
                            np.empty((1, 0), dtype=int), np.arange(40), (2, 0.18))
        self.assertTrue(events.empty)
        scores = load_scores(np.zeros(4), np.ones(4), np.zeros(4))
        self.assertEqual(scores["mae_sessions"], 1.0)
        self.assertIsNone(scores["wape"])
        self.assertIsNone(scores["active_mae_sessions"])
        self.assertIsNone(scores["peak_mae_sessions"])

    def test_daily_site_count_counts_repeat_visits_on_different_days(self):
        starts = np.repeat(np.arange(7) * 86400, 4) + np.tile([0, 60, 120, 180], 7)
        sessions = pd.DataFrame({"start": starts, "end": starts + 30,
                                 "site": np.tile([0, 1, 0, 1], 7), "user": 0})
        profiles, _ = user_profiles(sessions, np.arange(1, len(sessions)),
                                    np.ones(len(sessions) - 1), 0, 7 * 86400)
        self.assertEqual(profiles.loc[0, "sites_per_active_day"], 2.0)

    def test_silhouette_is_undefined_for_one_occupied_group(self):
        self.assertIsNone(silhouette(np.arange(6).reshape(3, 2), np.zeros(3), 2026))
