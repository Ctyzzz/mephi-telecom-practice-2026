"""Stream the supplied XLSX files into compact, source-keyed NumPy caches."""

import hashlib
import re
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd


EXCEL_EPOCH = np.datetime64("1899-12-30", "s").astype("int64")
CELL = re.compile(rb'<c r="([A-G])\d+"([^>]*)><v>([^<]*)</v></c>')
CELL_TYPE = re.compile(rb'\st="([^"]+)"')
HEADER = ("month", "date", "start time", "end time", "latitude", "longitude", "user id")
FIELDS = ("start", "end", "lat", "lon", "user")


def cell_value(cells, column, expected_type):
    attributes, value = cells[column]
    cell_type = CELL_TYPE.search(attributes)
    if (cell_type[1] if cell_type else b"n") != expected_type:
        raise ValueError(f"Unexpected cell type in column {column.decode('ascii')}")
    return value


def coordinates(cells):
    try:
        lat = float(cell_value(cells, b"E", b"n"))
        lon = float(cell_value(cells, b"F", b"n"))
    except (KeyError, ValueError):
        return np.nan, np.nan
    if -90 <= lat <= 90 and -180 <= lon <= 180:
        return lat, lon
    return np.nan, np.nan


def parse_file(path):
    """Read the fixed seven-column sheet exported with this dataset."""
    with zipfile.ZipFile(path) as book:
        strings = ElementTree.fromstring(book.read("xl/sharedStrings.xml"))
        strings = ["".join(n.text or "" for n in entry.iter() if n.tag.rpartition("}")[2] == "t")
                   for entry in strings]
        with book.open("xl/worksheets/sheet1.xml") as sheet:
            buffer = b""
            columns = [[] for _ in FIELDS]
            blocks = []
            seen = skipped = 0
            while chunk := sheet.read(4 * 1024 * 1024):
                rows = (buffer + chunk).split(b"</row>")
                buffer = rows.pop()
                for row in rows:
                    cells = {key: (attributes, value) for key, attributes, value in CELL.findall(row)}
                    seen += 1
                    if seen == 1:
                        try:
                            names = tuple(strings[int(cell_value(cells, bytes([letter]), b"s"))]
                                          for letter in b"ABCDEFG")
                        except (KeyError, IndexError, ValueError) as err:
                            raise ValueError(f"{path.name}: unreadable header") from err
                        if names != HEADER:
                            raise ValueError(f"{path.name}: unexpected header {names}")
                        continue
                    try:
                        start = round(float(cell_value(cells, b"C", b"n")) * 86400) + EXCEL_EPOCH
                        end = round(float(cell_value(cells, b"D", b"n")) * 86400) + EXCEL_EPOCH
                        user = int(cell_value(cells, b"G", b"s"))
                        valid = (0 <= user < len(strings) and len(strings[user]) > 0
                                 and end >= start and start > 0)
                    except (KeyError, ValueError, OverflowError):
                        valid = False
                    if valid:
                        lat, lon = coordinates(cells)
                        for column, value in zip(columns, (start, end, lat, lon, user)):
                            column.append(value)
                    else:
                        skipped += 1
                if len(columns[0]) >= 150_000:
                    blocks.append([np.array(col) for col in columns])
                    columns = [[] for _ in FIELDS]
            blocks.append([np.array(col, dtype=dtype) for col, dtype in
                           zip(columns, ("int64", "int64", "float64", "float64", "int64"))])
    arrays = [np.concatenate(parts) for parts in zip(*blocks)]
    if not len(arrays[0]):
        raise ValueError(f"{path.name}: no readable session rows ({skipped} invalid)")
    return dict(zip(FIELDS, arrays)), np.array(strings), seen - 1, skipped


def source_files(data_dir):
    files = sorted(Path(data_dir).glob("data_*.xlsx"))
    if not files:
        raise FileNotFoundError(f"No data_*.xlsx files in {data_dir}")
    return files


def cache_file(path, cache_dir):
    fingerprint = sha256(path)
    target = Path(cache_dir) / f"{path.stem}-{fingerprint[:16]}-v3.npz"
    if not target.exists():
        try:
            arrays, strings, seen, skipped = parse_file(path)
        except (KeyError, zipfile.BadZipFile) as err:
            raise ValueError(f"{path.name}: unreadable XLSX archive ({err})") from err
        out = tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".npz", delete=False)
        temp = Path(out.name)
        try:
            with out:
                np.savez(out, **arrays, strings=strings, seen=seen, skipped=skipped)
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
        print(f"{path.name}: {seen:,} rows, {skipped:,} invalid", flush=True)
    return target, fingerprint


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(data_dir, cache_dir):
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    frames, manifest = [], []
    user_ids = {}
    for path in source_files(data_dir):
        target, fingerprint = cache_file(path, cache_dir)
        with np.load(target, allow_pickle=False) as source:
            frame = pd.DataFrame({key: source[key] for key in FIELDS})
            users = source["strings"]
            used = np.unique(frame.user.to_numpy())
            codes = np.full(len(users), -1, dtype="int32")
            for idx in used:
                codes[idx] = user_ids.setdefault(users[idx], len(user_ids))
            frame["user"] = codes[frame.user.to_numpy()]
            meta = {"file": path.name, "sha256": fingerprint, "rows": int(source["seen"]),
                    "invalid": int(source["skipped"]), "start": timestamp(frame.start.min()),
                    "last_start": timestamp(frame.start.max()), "missing_location": int(frame.lat.isna().sum())}
            manifest.append(meta)
            frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    del frames
    before = len(df)
    df = df.drop_duplicates(ignore_index=True)
    coords = df.groupby(["lat", "lon"], sort=True, observed=True)
    df["site"] = coords.ngroup().fillna(-1).astype("int32")
    locations = coords.size().rename("sessions").reset_index()
    df = df.drop(columns=["lat", "lon"]).sort_values(["user", "start", "site", "end"],
                                                     ignore_index=True)
    return df, locations, manifest, before - len(df), user_ids


def seconds(date):
    return int(np.datetime64(date, "s").astype("int64"))


def timestamp(value):
    return str(np.datetime64(int(value), "s"))


def distance(lat1, lon1, lat2, lon2):
    a = np.sin(np.radians(lat2 - lat1) / 2) ** 2
    a += np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(
        np.radians(lon2 - lon1) / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
