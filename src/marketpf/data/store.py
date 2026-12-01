"""Local data store: Parquet files under data/ (never committed) plus DuckDB for ad-hoc SQL.

    data/raw/<source>/...           exactly what a connector downloaded (cached; reruns are offline)
    data/obs/<name>.parquet         observation tables in the schema of ``marketpf.data.schema``
    data/manifest.json              one entry per file: rows, columns, sha256, source, license, retrieved_at

Paths resolve against MPF_DATA_DIR (default: <repo>/data).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]


def data_dir() -> Path:
    return Path(os.environ.get("MPF_DATA_DIR", REPO / "data"))


def raw_dir(source: str) -> Path:
    p = data_dir() / "raw" / source
    p.mkdir(parents=True, exist_ok=True)
    return p


def obs_path(name: str) -> Path:
    p = data_dir() / "obs"
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{name}.parquet"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _manifest_path() -> Path:
    return data_dir() / "manifest.json"


def record(path: Path, source: str, license: str, note: str = "", rows: int | None = None) -> dict:
    mp = _manifest_path()
    man = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    rel = str(Path(path).resolve().relative_to(data_dir().resolve())).replace("\\", "/")
    entry = {"source": source, "license": license, "sha256": sha256_file(Path(path)), "rows": rows, "note": note,
             "retrieved_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()}
    man[rel] = entry
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(man, indent=1, sort_keys=True), encoding="utf-8")
    return entry


def save_frame(df: pd.DataFrame, path: Path, source: str, license: str, note: str = "") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    record(path, source, license, note, rows=len(df))
    return path


def save_obs(df: pd.DataFrame, name: str, source: str, license: str, note: str = "") -> Path:
    return save_frame(df, obs_path(name), source, license, note)


def load_obs(name: str) -> pd.DataFrame:
    p = obs_path(name)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found: run `python -m marketpf fetch` first (see docs/DATA.md)")
    df = pd.read_parquet(p)
    for c in ("source_time", "available_time"):
        if c in df and getattr(df[c].dt, "tz", None) is None:
            df[c] = df[c].dt.tz_localize("UTC")          # stored as UTC; restore the timezone
    return df


def available(name: str) -> bool:
    return obs_path(name).exists()


def duck(sql: str) -> pd.DataFrame:
    """Run SQL over the observation tables; each data/obs/<name>.parquet is visible as a view <name>."""
    import duckdb
    con = duckdb.connect()
    for p in (data_dir() / "obs").glob("*.parquet"):
        con.execute(f"create view {p.stem} as select * from read_parquet('{p.as_posix()}')")
    try:
        return con.execute(sql).df()
    finally:
        con.close()
