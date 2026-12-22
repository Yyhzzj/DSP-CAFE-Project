"""Validate portable data manifests without importing the training stack."""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
DEFAULT = ROOT / "data/manifest.csv"
FIELDS = "data_id path size_bytes sha256 source license generator parameters".split()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identifier(value):
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value)
            and not PureWindowsPath(value).is_reserved(), f"Invalid identifier: {value!r}")


def relative(value):
    """Accept either separator, but never a drive, traversal or platform-specific alias."""
    parts = value.replace("\\", "/").split("/")
    require(all(p not in ("", ".", "..") and not p.endswith((" ", "."))
                and not re.search(r'[<>:"|?*\x00-\x1f]', p)
                and not PureWindowsPath(p).is_reserved() for p in parts),
            f"Invalid relative path: {value!r}")
    return Path(*parts)


def local_file(value, root=ROOT):
    path = root / relative(value)
    require(path.resolve().is_relative_to(root.resolve()) and path.is_file(),
            f"Missing or unsafe file: {value}")
    return path


def read_rows(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        require(sorted(reader.fieldnames or []) == sorted(fields), f"{path.name}: expected {fields}")
        seen = set()
        for line, row in enumerate(reader, 2):
            require(None not in row and all(v is not None and v == v.strip() for v in row.values()),
                    f"{path.name}:{line}: invalid columns or whitespace")
            key = row[fields[0]]
            identifier(key)
            require(key.lower() not in seen, f"Duplicate {fields[0]}: {key}")
            seen.add(key.lower())
            yield row


def load_manifest(path=DEFAULT):
    entries = {}
    for row in read_rows(path, FIELDS):
        key = row["data_id"]
        require(row["source"] and row["license"], f"{key}: missing source or license")
        if row["path"]:
            relative(row["path"])
            require(row["size_bytes"].isascii() and row["size_bytes"].isdigit()
                    and re.fullmatch("[0-9a-f]{64}", row["sha256"])
                    and not row["generator"] and not row["parameters"], f"{key}: invalid file metadata")
        else:
            require(not row["size_bytes"] and not row["sha256"], f"{key}: synthetic file metadata")
            p = json.loads(row["parameters"])
            require(isinstance(p, dict), f"{key}: expected generator parameters")
            if row["generator"] == "make_1d_signal":
                from signal_data import N_SAMPLES, SAMPLE_RATE_HZ, SIGNAL_SPECS
                valid = (key in SIGNAL_SPECS and p == {"n": N_SAMPLES, "sample_rate_hz": SAMPLE_RATE_HZ})
            elif row["generator"] == "sine_1hz":
                fs = p.get("sample_rate_hz")
                valid = (set(p) == {"n", "sample_rate_hz"} and type(p["n"]) is int and p["n"] > 0
                         and type(fs) in (int, float) and math.isfinite(fs) and fs > 0)
            elif row["generator"] == "coordinate_rgb":
                shape = p.get("grid_shape")
                valid = (set(p) == {"grid_shape", "normalize"} and isinstance(shape, list)
                         and len(shape) == 2 and all(type(v) is int and v > 0 for v in shape)
                         and type(p["normalize"]) is bool)
            else:
                raise ValueError(f"{key}: unknown generator")
            require(valid, f"{key}: invalid generator parameters")
        entries[key] = row
    return entries


def check_entry(entry, root=ROOT):
    if entry["path"]:
        path = local_file(entry["path"], root)
        require(path.stat().st_size == int(entry["size_bytes"]), f"{entry['data_id']}: size mismatch")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        require(digest == entry["sha256"], f"{entry['data_id']}: SHA256 mismatch")


def validate_data(job, cfg, entries, root=ROOT):
    key = job["data_id"]
    data = cfg["data"]
    require(key in entries and key == data["data_id"], f"{key}: data_id mismatch")
    require(not key.startswith("e5_"), "Use the dedicated E5 replay entry")
    row = entries[key]
    if key.startswith("p1_"):
        require(cfg["experiment"]["kind"] == "pilot", "Pilot inputs require kind=pilot")
        require(row["path"], "Expected a registered pilot image")
    if key.startswith("signal_"):
        require(row["generator"] == "make_1d_signal", "Wrong signal generator")
    require(job["data_sha256"] == row["sha256"], f"{key}: job SHA256 mismatch")
    if row["path"]:
        require(data.get("data_path") and relative(data["data_path"]) == relative(row["path"]),
                f"{key}: data_path mismatch")
        check_entry(row, root)
    else:
        params = {k: v for k, v in data.items() if k not in ("data_id", "data_path")}
        require(data.get("data_path") is None and params == json.loads(row["parameters"]),
                f"{key}: synthetic parameters mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT)
    parser.add_argument("--data-id")
    args = parser.parse_args()
    try:
        entries = load_manifest(args.manifest)
        for key in ([args.data_id] if args.data_id else entries):
            require(key in entries, f"Unknown data_id: {key}")
            check_entry(entries[key])
            print("OK", key, entries[key]["path"] or entries[key]["generator"])
    except (OSError, csv.Error, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
