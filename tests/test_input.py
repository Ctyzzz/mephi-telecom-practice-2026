import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from telecom.__main__ import read_config
from telecom.data import HEADER, parse_file


class InputTests(unittest.TestCase):
    def test_invalid_location_preserves_session_and_wrong_date_type_is_rejected(self):
        fields = (*HEADER, "user-1", "invalid latitude")
        shared = "<sst>" + "".join(f"<si><t>{value}</t></si>" for value in fields) + "</sst>"

        def cell(column, row, kind, value):
            return f'<c r="{column}{row}" t="{kind}"><v>{value}</v></c>'

        header = "<row>" + "".join(cell(col, 1, "s", idx) for idx, col in enumerate("ABCDEFG")) + "</row>"
        rows = []
        for i, start_kind, lat_kind, lat in [(2, "n", "s", 8), (3, "s", "n", 31.2), (4, "n", "n", 31.2)]:
            row = (cell("C", i, start_kind, 41900) + cell("D", i, "n", 41900.01)
                   + cell("E", i, lat_kind, lat) + cell("F", i, "n", 121.5) + cell("G", i, "s", 7))
            rows.append(f"<row>{row}</row>")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data_test.xlsx"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("xl/sharedStrings.xml", shared)
                archive.writestr("xl/worksheets/sheet1.xml", "<worksheet>" + header + "".join(rows) + "</worksheet>")
            arrays, _, seen, invalid = parse_file(path)
        self.assertEqual((seen, invalid), (3, 1))
        np.testing.assert_allclose(arrays["lat"], [np.nan, 31.2], equal_nan=True)
        np.testing.assert_allclose(arrays["lon"], [np.nan, 121.5], equal_nan=True)

    def test_config_reports_invalid_numeric_setting(self):
        config_path = Path(__file__).resolve().parents[1] / "config/default.json"
        config, _ = read_config(config_path)
        config["anomaly_tail_fraction"] = -0.02
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "anomaly_tail_fraction"):
                read_config(path)
