#!/usr/bin/env python3
"""ApoMetalBench staged, resumable dataset-building pipeline.

The scientific rules are intentionally kept close to the previously validated
notebook implementation.  Expensive stages checkpoint item state and scientific
tables in one DuckDB database; the notebook is only a controller and monitor.
"""

from __future__ import annotations

import argparse
import contextlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fcntl
import gzip
from hashlib import sha1, sha256
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
from typing import Any, Iterable
from urllib.parse import urljoin
import xml.etree.ElementTree as ET

import duckdb
import gemmi
import numpy as np
import pandas as pd
import requests
from tqdm import tqdm


PROJECT_DIR = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = "1"
RUN_STAGES = ("candidates", "assets", "qc", "coverage", "finalize")
STAGE_VERSIONS = {
    "candidates": "1",
    "assets": "1",
    "qc": "4",
    "coverage": "4",
    "finalize": "5",
}
TERMINAL_STATUSES = {"ok", "excluded", "not_found"}
FAILURE_STATUSES = {"retryable_failed", "unexpected_failed"}


@dataclass(frozen=True)
class Settings:
    project_dir: Path = PROJECT_DIR
    mespeus_url: str = "https://mespeus.nchu.edu.tw/metal_sites.tar.gz"
    mespeus_snapshot: str = "2026-06"
    mespeus_sha256: str = "38cc1ce28b4ff3a8531918ce7fda3e4af8b209a26b7a4fa3515691658d5dd91a"
    ahoj_api: str = "https://apoholo.cz/api/"
    full_resolution_max: float = 3.0
    core_resolution_max: float = 2.5
    min_direct_protein_donors: int = 2
    min_atom_occupancy: float = 0.9
    density_rscc_min: float = 0.8
    density_rsr_max: float = 0.4
    mespeus_rmsd_warn: float = 0.2
    mespeus_target_tolerance: float = 0.75
    mmseqs_identity: float = 0.30
    mmseqs_coverage: float = 0.60
    timeout: int = 90

    @property
    def raw(self) -> Path:
        return self.project_dir / "data" / "raw"

    @property
    def checkpoints(self) -> Path:
        return self.project_dir / "data" / "checkpoints"

    @property
    def processed(self) -> Path:
        return self.project_dir / "data" / "processed" / "v1"

    @property
    def mespeus_archive(self) -> Path:
        return self.raw / "mespeus" / f"metal_sites_{self.mespeus_snapshot}.tar.gz"

    @property
    def mmcif_dir(self) -> Path:
        return self.raw / "pdb_mmcif"

    @property
    def validation_dir(self) -> Path:
        return self.raw / "wwpdb_validation"

    @property
    def sifts_dir(self) -> Path:
        return self.raw / "sifts_xml"

    @property
    def db_path(self) -> Path:
        return self.checkpoints / "pipeline.duckdb"

    @property
    def progress_path(self) -> Path:
        return self.checkpoints / "progress.json"

    @property
    def log_path(self) -> Path:
        return self.checkpoints / "current.log"

    @property
    def structure_cache(self) -> Path:
        return self.checkpoints / "structures"

    @property
    def work_dir(self) -> Path:
        return self.checkpoints / "work"


CFG = Settings()

AA3 = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "MSE", "SEC", "PYL", "HID", "HIE", "HIP",
}
WATER_NAMES = {"HOH", "WAT", "DOD"}
AA3_TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "U", "PYL": "O", "HID": "H",
    "HIE": "H", "HIP": "H",
}


class NotFoundError(RuntimeError):
    pass


class RetryableRequestError(RuntimeError):
    pass


class StageIncomplete(RuntimeError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ensure_dirs() -> None:
    for path in (
        CFG.checkpoints,
        CFG.raw,
        CFG.mmcif_dir,
        CFG.validation_dir,
        CFG.sifts_dir,
        CFG.raw / "alphafold_db",
        CFG.raw / "uniprot",
        CFG.structure_cache,
        CFG.work_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)


def file_sha256(path: str | Path, block_size: int = 1 << 20) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_id(prefix: str, *parts: object) -> str:
    payload = "|".join(str(x).strip().upper() for x in parts)
    return f"{prefix}_{sha1(payload.encode()).hexdigest()[:16]}"


def safe_id(value: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")


def atomic_json_write(payload: object, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    tmp.replace(path)


def atomic_dataframe_write(frame: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".parquet":
        frame.to_parquet(tmp, index=False)
    elif path.suffix == ".csv":
        frame.to_csv(tmp, index=False)
    else:
        raise ValueError(path)
    tmp.replace(path)


def request_json(url: str, *, params: dict | None = None, timeout: int | None = None) -> Any:
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            response = requests.get(url, params=params, timeout=timeout or CFG.timeout)
            if response.status_code == 404:
                raise NotFoundError(f"HTTP 404: {url}")
            if response.status_code == 429 or response.status_code >= 500:
                raise RetryableRequestError(f"HTTP {response.status_code}: {url}")
            response.raise_for_status()
            return response.json()
        except NotFoundError:
            raise
        except (requests.Timeout, requests.ConnectionError, RetryableRequestError) as exc:
            last_error = exc
            if attempt < 3:
                time.sleep((2**attempt) + (0.1 * (attempt + 1)))
                continue
            raise RetryableRequestError(f"JSON request failed after retries: {url}: {exc}") from exc
        except requests.HTTPError as exc:
            raise RuntimeError(f"Non-retryable HTTP error for {url}: {exc}") from exc
        except ValueError as exc:
            raise RuntimeError(f"Invalid JSON response from {url}: {exc}") from exc
    raise RetryableRequestError(f"JSON request failed: {url}: {last_error}")


def download_atomic(
    url: str, path: str | Path, *, expected_sha256: str | None = None
) -> tuple[Path, bool]:
    path = Path(path)
    if path.exists() and path.stat().st_size > 0:
        if expected_sha256 is None or file_sha256(path) == expected_sha256:
            return path, True
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=CFG.timeout) as response:
                if response.status_code == 404:
                    raise NotFoundError(f"HTTP 404: {url}")
                if response.status_code == 429 or response.status_code >= 500:
                    raise RetryableRequestError(f"HTTP {response.status_code}: {url}")
                response.raise_for_status()
                with tmp.open("wb") as handle:
                    for block in response.iter_content(1 << 20):
                        if block:
                            handle.write(block)
            if not tmp.exists() or tmp.stat().st_size == 0:
                raise RetryableRequestError(f"Empty download: {url}")
            if expected_sha256 and file_sha256(tmp) != expected_sha256:
                raise RuntimeError(f"Checksum mismatch: {url}")
            tmp.replace(path)
            return path, False
        except NotFoundError:
            tmp.unlink(missing_ok=True)
            raise
        except (requests.Timeout, requests.ConnectionError, RetryableRequestError) as exc:
            last_error = exc
            tmp.unlink(missing_ok=True)
            if attempt < 3:
                time.sleep((2**attempt) + (0.1 * (attempt + 1)))
                continue
            raise RetryableRequestError(f"Download failed after retries: {url}: {exc}") from exc
        except requests.HTTPError as exc:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Non-retryable HTTP error for {url}: {exc}") from exc
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    raise RetryableRequestError(f"Download failed: {url}: {last_error}")


def table_exists(con: duckdb.DuckDBPyConnection, table: str) -> bool:
    return bool(
        con.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_schema='main' AND table_name=?",
            [table],
        ).fetchone()[0]
    )


def init_db(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS metadata (
            key VARCHAR PRIMARY KEY,
            value VARCHAR NOT NULL,
            updated_at VARCHAR NOT NULL
        );
        CREATE TABLE IF NOT EXISTS stage_items (
            stage VARCHAR NOT NULL,
            item_id VARCHAR NOT NULL,
            fingerprint VARCHAR NOT NULL,
            status VARCHAR NOT NULL,
            attempts INTEGER NOT NULL,
            message VARCHAR,
            payload_json VARCHAR,
            updated_at VARCHAR NOT NULL,
            PRIMARY KEY(stage, item_id, fingerprint)
        );
        CREATE TABLE IF NOT EXISTS stage_runs (
            run_id VARCHAR PRIMARY KEY,
            stage VARCHAR NOT NULL,
            scope VARCHAR NOT NULL,
            fingerprint VARCHAR NOT NULL,
            status VARCHAR NOT NULL,
            expected_count BIGINT NOT NULL,
            processed_count BIGINT NOT NULL,
            ok_count BIGINT NOT NULL,
            excluded_count BIGINT NOT NULL,
            failed_count BIGINT NOT NULL,
            started_at VARCHAR NOT NULL,
            finished_at VARCHAR,
            message VARCHAR
        );
        """
    )
    con.execute(
        "UPDATE stage_runs SET status='interrupted', finished_at=? WHERE status='running'",
        [utc_now()],
    )
    set_metadata(con, "schema_version", SCHEMA_VERSION)
    set_metadata(con, "duckdb_version", duckdb.__version__)


def set_metadata(con: duckdb.DuckDBPyConnection, key: str, value: object) -> None:
    con.execute(
        "INSERT OR REPLACE INTO metadata VALUES (?, ?, ?)", [key, str(value), utc_now()]
    )


def read_table(con: duckdb.DuckDBPyConnection, table: str) -> pd.DataFrame:
    if not table_exists(con, table):
        return pd.DataFrame()
    return con.execute(f'SELECT * FROM "{table}"').fetchdf()


def replace_table_df(con: duckdb.DuckDBPyConnection, table: str, frame: pd.DataFrame) -> None:
    con.register("_incoming", frame)
    try:
        con.execute(f'CREATE OR REPLACE TABLE "{table}" AS SELECT * FROM _incoming')
    finally:
        con.unregister("_incoming")


def import_table_file(con: duckdb.DuckDBPyConnection, table: str, path: Path) -> None:
    if path.suffix == ".parquet":
        con.execute(f'CREATE OR REPLACE TABLE "{table}" AS SELECT * FROM read_parquet(?)', [str(path)])
    elif path.suffix == ".csv":
        replace_table_df(con, table, pd.read_csv(path, keep_default_na=False))
    else:
        raise ValueError(path)


def _quote_ident(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def upsert_dataframe(
    con: duckdb.DuckDBPyConnection,
    table: str,
    frame: pd.DataFrame,
    key_columns: list[str],
) -> None:
    if frame.empty:
        return
    frame = frame.copy()
    if not table_exists(con, table):
        replace_table_df(con, table, frame)
        return
    con.register("_incoming", frame)
    try:
        existing = con.execute(f'DESCRIBE "{table}"').fetchdf()
        existing_columns = existing["column_name"].tolist()
        incoming_desc = con.execute("DESCRIBE SELECT * FROM _incoming").fetchdf()
        incoming_types = dict(zip(incoming_desc["column_name"], incoming_desc["column_type"]))
        for column in frame.columns:
            if column not in existing_columns:
                con.execute(
                    f'ALTER TABLE "{table}" ADD COLUMN {_quote_ident(column)} {incoming_types[column]}'
                )
                existing_columns.append(column)
        for column in existing_columns:
            if column not in frame.columns:
                frame[column] = None
        con.unregister("_incoming")
        con.register("_incoming", frame[existing_columns])
        condition = " AND ".join(
            f't.{_quote_ident(column)} = s.{_quote_ident(column)}' for column in key_columns
        )
        con.execute(f'DELETE FROM "{table}" AS t USING _incoming AS s WHERE {condition}')
        con.execute(f'INSERT INTO "{table}" BY NAME SELECT * FROM _incoming')
    finally:
        with contextlib.suppress(Exception):
            con.unregister("_incoming")


def delete_table_keys(
    con: duckdb.DuckDBPyConnection, table: str, key_column: str, values: Iterable[str]
) -> None:
    values = list(dict.fromkeys(map(str, values)))
    if not values or not table_exists(con, table):
        return
    keys = pd.DataFrame({key_column: values})
    con.register("_keys", keys)
    try:
        con.execute(
            f'DELETE FROM "{table}" AS t USING _keys AS k '
            f'WHERE t.{_quote_ident(key_column)} = k.{_quote_ident(key_column)}'
        )
    finally:
        con.unregister("_keys")


def write_task_items(con: duckdb.DuckDBPyConnection, records: list[dict]) -> None:
    if not records:
        return
    rows = []
    for record in records:
        rows.append(
            {
                "stage": record["stage"],
                "item_id": record["item_id"],
                "fingerprint": record["fingerprint"],
                "status": record["status"],
                "attempts": int(record.get("attempts", 1)),
                "message": str(record.get("message", ""))[:4000],
                "payload_json": json.dumps(record.get("payload", {}), sort_keys=True, default=str),
                "updated_at": utc_now(),
            }
        )
    frame = pd.DataFrame(rows).drop_duplicates(
        ["stage", "item_id", "fingerprint"], keep="last"
    )
    con.register("_tasks", frame)
    try:
        previous = con.execute(
            """
            SELECT s.stage, s.item_id, s.fingerprint, s.attempts
            FROM stage_items s JOIN _tasks t
              ON s.stage=t.stage AND s.item_id=t.item_id AND s.fingerprint=t.fingerprint
            """
        ).fetchdf()
    finally:
        con.unregister("_tasks")
    if not previous.empty:
        attempts = {
            (row.stage, row.item_id, row.fingerprint): int(row.attempts) + 1
            for row in previous.itertuples(index=False)
        }
        frame["attempts"] = [
            attempts.get((row.stage, row.item_id, row.fingerprint), int(row.attempts))
            for row in frame.itertuples(index=False)
        ]
    con.register("_tasks", frame)
    try:
        con.execute(
            """
            DELETE FROM stage_items AS s USING _tasks AS t
            WHERE s.stage=t.stage AND s.item_id=t.item_id AND s.fingerprint=t.fingerprint
            """
        )
        con.execute("INSERT INTO stage_items BY NAME SELECT * FROM _tasks")
    finally:
        con.unregister("_tasks")


def task_records(
    con: duckdb.DuckDBPyConnection, stage: str, fingerprint: str, item_ids: list[str]
) -> pd.DataFrame:
    if not item_ids:
        return pd.DataFrame(columns=["item_id", "status", "attempts", "message"])
    expected = pd.DataFrame({"item_id": list(dict.fromkeys(item_ids))})
    con.register("_expected", expected)
    try:
        return con.execute(
            """
            SELECT s.item_id, s.status, s.attempts, s.message
            FROM stage_items s JOIN _expected e USING(item_id)
            WHERE s.stage=? AND s.fingerprint=?
            """,
            [stage, fingerprint],
        ).fetchdf()
    finally:
        con.unregister("_expected")


def scheduled_items(
    con: duckdb.DuckDBPyConnection,
    stage: str,
    fingerprint: str,
    item_ids: list[str],
    redo: str,
) -> tuple[list[str], dict[str, int]]:
    current = task_records(con, stage, fingerprint, item_ids)
    by_id = dict(zip(current.item_id.astype(str), current.status.astype(str))) if not current.empty else {}
    counts = {name: 0 for name in ["ok", "excluded", "not_found", "retryable_failed", "unexpected_failed"]}
    if redo == "all":
        return item_ids, {key: 0 for key in counts}
    pending = []
    for item_id in item_ids:
        status = by_id.get(item_id)
        if status is None or status == "retryable_failed":
            pending.append(item_id)
        elif redo == "failed" and status == "unexpected_failed":
            pending.append(item_id)
    pending_set = set(pending)
    for item_id, status in by_id.items():
        if item_id not in pending_set and status in counts:
            counts[status] += 1
    return pending, counts


def stage_fingerprint(stage: str) -> str:
    payload = {
        "schema": SCHEMA_VERSION,
        "stage": stage,
        "stage_version": STAGE_VERSIONS[stage],
        "mespeus_sha256": CFG.mespeus_sha256,
        "settings": {
            key: value
            for key, value in asdict(CFG).items()
            if key
            in {
                "full_resolution_max",
                "core_resolution_max",
                "min_direct_protein_donors",
                "min_atom_occupancy",
                "density_rscc_min",
                "density_rsr_max",
                "mespeus_rmsd_warn",
                "mespeus_target_tolerance",
                "mmseqs_identity",
                "mmseqs_coverage",
            }
        },
    }
    return sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:20]


def append_dataframe(
    con: duckdb.DuckDBPyConnection, table: str, frame: pd.DataFrame
) -> None:
    if frame.empty:
        return
    if not table_exists(con, table):
        replace_table_df(con, table, frame)
        return
    existing = con.execute(f'DESCRIBE "{table}"').fetchdf()
    existing_columns = existing["column_name"].tolist()
    con.register("_append_probe", frame)
    try:
        incoming_desc = con.execute("DESCRIBE SELECT * FROM _append_probe").fetchdf()
    finally:
        con.unregister("_append_probe")
    incoming_types = dict(zip(incoming_desc["column_name"], incoming_desc["column_type"]))
    for column in frame.columns:
        if column not in existing_columns:
            con.execute(
                f'ALTER TABLE "{table}" ADD COLUMN {_quote_ident(column)} {incoming_types[column]}'
            )
            existing_columns.append(column)
    aligned = frame.copy()
    for column in existing_columns:
        if column not in aligned:
            aligned[column] = None
    con.register("_append", aligned[existing_columns])
    try:
        con.execute(f'INSERT INTO "{table}" BY NAME SELECT * FROM _append')
    finally:
        con.unregister("_append")


class Progress:
    def __init__(
        self,
        con: duckdb.DuckDBPyConnection,
        run_id: str,
        stage: str,
        scope: str,
        fingerprint: str,
        total: int,
        initial: dict[str, int] | None = None,
    ) -> None:
        self.con = con
        self.run_id = run_id
        self.stage = stage
        self.scope = scope
        self.fingerprint = fingerprint
        self.total = int(total)
        self.started = time.time()
        self.counts = {"ok": 0, "excluded": 0, "not_found": 0, "retryable_failed": 0, "unexpected_failed": 0}
        if initial:
            self.counts.update({key: int(value) for key, value in initial.items() if key in self.counts})
        self.last_message = ""
        self._write("running")

    @property
    def processed(self) -> int:
        return sum(self.counts.values())

    def set_total(self, value: int) -> None:
        self.total = int(value)
        self._write("running")

    def add(self, status: str, message: str = "") -> None:
        self.counts[status] = self.counts.get(status, 0) + 1
        if message:
            self.last_message = message[:500]

    def flush(self) -> None:
        self._write("running")

    def finish(self, status: str, message: str = "") -> None:
        if message:
            self.last_message = message[:500]
        self._write(status, finished=True)

    def _payload(self, status: str) -> dict:
        elapsed = max(0.001, time.time() - self.started)
        newly_processed = max(0, self.processed)
        rate = newly_processed / elapsed
        remaining = max(0, self.total - self.processed)
        return {
            "run_id": self.run_id,
            "stage": self.stage,
            "scope": self.scope,
            "status": status,
            "pid": os.getpid(),
            "fingerprint": self.fingerprint,
            "total": self.total,
            "processed": self.processed,
            **self.counts,
            "rate_per_second": round(rate, 3),
            "eta_seconds": round(remaining / rate, 1) if rate > 0 else None,
            "last_message": self.last_message,
            "heartbeat": utc_now(),
        }

    def _write(self, status: str, finished: bool = False) -> None:
        payload = self._payload(status)
        atomic_json_write(payload, CFG.progress_path)
        failed = self.counts["retryable_failed"] + self.counts["unexpected_failed"]
        self.con.execute(
            """
            UPDATE stage_runs SET status=?, expected_count=?, processed_count=?, ok_count=?,
                excluded_count=?, failed_count=?, finished_at=?, message=? WHERE run_id=?
            """,
            [
                status,
                self.total,
                self.processed,
                self.counts["ok"],
                self.counts["excluded"] + self.counts["not_found"],
                failed,
                utc_now() if finished else None,
                self.last_message,
                self.run_id,
            ],
        )


@contextlib.contextmanager
def stage_session(stage: str, scope: str) -> Iterable[tuple[duckdb.DuckDBPyConnection, Progress]]:
    ensure_dirs()
    lock_path = CFG.checkpoints / "pipeline.lock"
    lock_handle = lock_path.open("a+")
    try:
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another ApoMetalBench write task is already running") from exc
        con = duckdb.connect(str(CFG.db_path))
        init_db(con)
        run_id = f"{datetime.now().strftime('%Y%m%dT%H%M%S')}_{os.getpid()}"
        fingerprint = stage_fingerprint(stage)
        con.execute(
            "INSERT INTO stage_runs VALUES (?, ?, ?, ?, 'running', 0, 0, 0, 0, 0, ?, NULL, '')",
            [run_id, stage, scope, fingerprint, utc_now()],
        )
        tracker = Progress(con, run_id, stage, scope, fingerprint, 0)
        try:
            yield con, tracker
        except BaseException as exc:
            with contextlib.suppress(Exception):
                tracker.finish("failed", f"{type(exc).__name__}: {exc}")
            raise
        else:
            tracker.finish("complete")
        finally:
            con.close()
    finally:
        with contextlib.suppress(Exception):
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
        lock_handle.close()


# ----------------------------- Scientific core -----------------------------

MESPEUS_COLUMNS = {
    "No.": "row_number",
    "Distance": "distance",
    "Coordination Number": "coordination_number",
    "Shape": "shape",
    "Metal Name": "metal",
    "Metal Residue ID": "metal_residue_id",
    "Metal Chain ID": "metal_chain",
    "Donor Atom Name": "donor_atom",
    "Donor Residue": "donor_residue",
    "Donor Chain ID": "donor_chain",
    "Donor Residue ID": "donor_residue_id",
    "PDB": "pdb_id",
    "Resolution": "resolution",
    "RMSD": "mespeus_rmsd",
    "Difference": "distance_difference",
}


@lru_cache(maxsize=2)
def mespeus_member_map(archive: str | Path) -> dict[str, str]:
    archive = Path(archive)
    if not archive.exists():
        raise FileNotFoundError(archive)
    observed = file_sha256(archive)
    if observed != CFG.mespeus_sha256:
        raise ValueError(
            f"MESPEUS checksum mismatch: expected {CFG.mespeus_sha256}, observed {observed}"
        )
    with tarfile.open(archive, "r:gz") as tar:
        members = {}
        for member in tar.getmembers():
            match = re.fullmatch(r"csv/metal/([A-Z]{1,2})\.csv", member.name)
            if match and member.isfile():
                members[match.group(1)] = member.name
    if not members:
        raise ValueError("No MESPEUS metal CSV members found")
    return dict(sorted(members.items()))


def normalize_mespeus(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [str(column).strip() for column in frame.columns]
    frame = frame.rename(columns=MESPEUS_COLUMNS)
    missing = set(MESPEUS_COLUMNS.values()) - set(frame.columns)
    if missing:
        raise ValueError(f"MESPEUS columns missing: {sorted(missing)}")
    for column in [
        "metal",
        "metal_chain",
        "metal_residue_id",
        "donor_atom",
        "donor_residue",
        "donor_chain",
        "donor_residue_id",
        "pdb_id",
        "shape",
    ]:
        frame[column] = frame[column].fillna("").astype(str).str.strip()
    frame["metal"] = frame["metal"].str.upper()
    frame["pdb_id"] = frame["pdb_id"].str.lower()
    for column in [
        "distance",
        "coordination_number",
        "resolution",
        "mespeus_rmsd",
        "distance_difference",
    ]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["mespeus_site_key"] = (
        frame["pdb_id"]
        + ":"
        + frame["metal_chain"]
        + ":"
        + frame["metal"]
        + ":"
        + frame["metal_residue_id"]
    )
    return frame[list(MESPEUS_COLUMNS.values()) + ["mespeus_site_key"]]


def read_mespeus_metal(archive: str | Path, metal: str) -> pd.DataFrame:
    members = mespeus_member_map(archive)
    member = members[str(metal).upper()]
    with tarfile.open(archive, "r:gz") as tar:
        handle = tar.extractfile(member)
        if handle is None:
            raise FileNotFoundError(member)
        return normalize_mespeus(pd.read_csv(handle, dtype=str, keep_default_na=False))


def standard_donor_element(residue: object, atom: object) -> str:
    """Infer elements only for standard protein/water atom names."""
    residue = str(residue).strip().upper()
    atom = re.sub(r"^[0-9]+", "", str(atom).strip().upper())
    if residue not in AA3 | WATER_NAMES or not atom:
        return ""
    if atom.startswith("SE"):
        return "SE"
    return atom[0]


def mespeus_target_rules(metal: str) -> dict:
    """Reconstruct MESPEUS target distances from Distance - Difference.

    MESPEUS identifies donors with target distance + 0.75 A and excludes C/P.
    Exact standard-residue atom rules are preferred; element medians are only a
    fallback for atoms whose component-specific rule is absent.
    """
    table = read_mespeus_metal(CFG.mespeus_archive, metal).copy()
    table["target_distance"] = pd.to_numeric(table["distance"], errors="coerce") - pd.to_numeric(
        table["distance_difference"], errors="coerce"
    )
    table["donor_element_hint"] = [
        standard_donor_element(residue, atom)
        for residue, atom in zip(table["donor_residue"], table["donor_atom"])
    ]
    standard = table[
        table["donor_residue"].isin(AA3 | WATER_NAMES)
        & table["target_distance"].notna()
    ].copy()
    exact = (
        standard.groupby(["donor_residue", "donor_atom"])["target_distance"]
        .median()
        .to_dict()
    )
    by_element = (
        standard[standard["donor_element_hint"].ne("")]
        .groupby("donor_element_hint")["target_distance"]
        .median()
        .to_dict()
    )
    maximum = max([*exact.values(), *by_element.values()], default=3.0)
    return {
        "exact": {f"{residue}|{atom}": float(value) for (residue, atom), value in exact.items()},
        "element": {str(element): float(value) for element, value in by_element.items()},
        "max_radius": float(maximum + CFG.mespeus_target_tolerance),
    }


def mespeus_rows_for_candidates(archive: str | Path, candidates: pd.DataFrame) -> pd.DataFrame:
    key_columns = ["pdb_id", "metal", "metal_chain", "metal_residue_id"]
    missing = set(key_columns) - set(candidates.columns)
    if missing:
        raise ValueError(f"Candidate columns missing: {sorted(missing)}")
    archive = Path(archive)
    members = mespeus_member_map(archive)
    parts = []
    with tarfile.open(archive, "r:gz") as tar:
        for metal, group in candidates.groupby(candidates["metal"].str.upper()):
            handle = tar.extractfile(members[str(metal).upper()])
            if handle is None:
                raise FileNotFoundError(members[str(metal).upper()])
            table = normalize_mespeus(pd.read_csv(handle, dtype=str, keep_default_na=False))
            keys = group[key_columns].drop_duplicates().copy()
            keys["pdb_id"] = keys["pdb_id"].astype(str).str.lower()
            keys["metal"] = keys["metal"].astype(str).str.upper()
            for column in ["metal_chain", "metal_residue_id"]:
                keys[column] = keys[column].astype(str).str.strip()
            parts.append(table.merge(keys, on=key_columns, how="inner"))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def parse_query_poi(value: object) -> tuple[str, str, str]:
    parts = str(value).strip().split("_")
    if len(parts) < 3:
        return "", "", ""
    return "_".join(parts[:-2]), parts[-2].upper(), parts[-1]


def normalize_ahoj_search(metal: str, payload: dict) -> pd.DataFrame:
    rows = []
    for entry in payload.get("entries", []):
        poi = entry.get("query_pocket_attrs") or {}
        chain, _poi_metal, serial = parse_query_poi(
            poi.get("query_POI") or entry.get("target_ligand_group", "")
        )
        uniprots = entry.get("target_uniprot_ids") or []
        rows.append(
            {
                "entry_key": entry.get("entry_key", ""),
                "metal": str(metal).upper(),
                "pdb_id": str(entry.get("target_pdb_id", "")).lower(),
                "metal_chain": chain or entry.get("query_chain", ""),
                "metal_residue_id": serial,
                "primary_uniprot_id": str(uniprots[0]).split("-")[0] if uniprots else "",
                "query_uniprot_ids": ";".join(uniprots),
                "holo_resolution": pd.to_numeric(entry.get("target_resolution"), errors="coerce"),
                "holo_experimental_method": entry.get("target_experimental_method", ""),
                "num_apo_candidates": int(entry.get("num_apo_pdbids") or 0),
                "num_holo_candidates": int(entry.get("num_holo_pdbids") or 0),
                "entry_result_url": urljoin(
                    CFG.ahoj_api, f"db/entry/{entry.get('entry_key')}/query-result"
                ),
                "ahoj_version": "v2c",
                "physiology_confidence": "probable_biological",
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    is_xray = frame["holo_experimental_method"].astype(str).str.upper().str.contains("X-RAY")
    return (
        frame[
            is_xray
            & frame["holo_resolution"].le(CFG.full_resolution_max)
            & frame["num_apo_candidates"].gt(0)
        ]
        .sort_values(["metal", "holo_resolution", "entry_key"], na_position="last")
        .reset_index(drop=True)
    )


def query_ahoj_metal(metal: str) -> pd.DataFrame:
    payload = request_json(
        urljoin(CFG.ahoj_api, "db/search"),
        params={
            "ligands": metal,
            "xray_only": "true",
            "exclude_nmr": "true",
            "res_threshold": str(CFG.full_resolution_max),
        },
    )
    return normalize_ahoj_search(metal, payload)


def fetch_ahoj_entry(entry: dict) -> tuple[dict, list[dict]]:
    payload = request_json(str(entry["entry_result_url"]))
    apo_rows = []
    for apo in payload.get("found_apo", []):
        chains = apo.get("chains") or []
        apo_rows.append(
            {
                "entry_key": entry["entry_key"],
                "apo_pdb_id": str(apo.get("pdb_id", "")).lower(),
                "apo_chain": str(chains[0]) if len(chains) == 1 else ";".join(map(str, chains)),
                "apo_assignment": apo.get("apoholo_assignment", ""),
                "apo_resolution": pd.to_numeric(apo.get("resolution"), errors="coerce"),
                "apo_experimental_method": apo.get("experimental_method", ""),
                "apo_mapped_percent": pd.to_numeric(
                    apo.get("mapped_binding_residues_percent"), errors="coerce"
                ),
                "apo_mapped_observed": pd.to_numeric(
                    apo.get("mapped_binding_residues_observed"), errors="coerce"
                ),
                "apo_unobserved": pd.to_numeric(
                    apo.get("mapped_binding_residues_unobserved"), errors="coerce"
                ),
                "apo_pocket_rmsd": pd.to_numeric(apo.get("pocket_rmsd"), errors="coerce"),
            }
        )
    apo = pd.DataFrame(apo_rows)
    if apo.empty:
        return {**entry, "pair_status": "no_apo"}, apo_rows
    valid = apo[
        apo["apo_assignment"].eq("A")
        & apo["apo_experimental_method"].astype(str).str.upper().str.contains("X-RAY")
        & apo["apo_resolution"].le(CFG.full_resolution_max)
        & ~apo["apo_chain"].str.contains(";", regex=False)
    ].copy()
    if valid.empty:
        return {**entry, "pair_status": "no_eligible_apo"}, apo_rows
    valid = valid.sort_values(
        [
            "apo_mapped_percent",
            "apo_unobserved",
            "apo_resolution",
            "apo_pocket_rmsd",
            "apo_pdb_id",
            "apo_chain",
        ],
        ascending=[False, True, True, True, True, True],
        na_position="last",
    )
    return {**entry, "pair_status": "ok", **valid.iloc[0].to_dict()}, apo_rows


def select_candidate_scope(
    con: duckdb.DuckDBPyConnection, scope: str, limit_per_metal: int
) -> pd.DataFrame:
    candidates = read_table(con, "ahoj_candidates")
    if candidates.empty:
        raise StageIncomplete("No AHoJ candidates are available")
    candidates = candidates.sort_values(
        ["metal", "holo_resolution", "entry_key"], na_position="last"
    )
    if scope == "smoke":
        candidates = candidates.groupby("metal", sort=True, as_index=False).head(limit_per_metal)
    return candidates.reset_index(drop=True)


def eligible_pairs_for_scope(
    con: duckdb.DuckDBPyConnection, scope: str, limit_per_metal: int
) -> pd.DataFrame:
    candidates = select_candidate_scope(con, scope, limit_per_metal)
    pairs = read_table(con, "ahoj_pairs")
    if pairs.empty:
        return pairs
    return pairs[
        pairs["entry_key"].astype(str).isin(set(candidates["entry_key"].astype(str)))
        & pairs["pair_status"].eq("ok")
    ].copy()


def pdb_character(value: object) -> str:
    text = "" if value is None else str(value)
    return text[0] if text and text[0].isprintable() and text[0] not in {"?", "."} else " "


def format_pdb_atom_name(name: object, element: object) -> str:
    atom_name = str(name or "").strip()[:4]
    symbol = str(element or "").strip().upper()
    if len(atom_name) >= 4:
        return atom_name
    if atom_name[:1].isdigit() or len(symbol) == 2:
        return f"{atom_name:<4}"
    return f" {atom_name:<3}"


def write_protein_pdb(
    cif_path: str | Path,
    chain_id: str,
    out_path: str | Path,
    allowed_auth_residues: set[str] | None = None,
) -> dict:
    structure = gemmi.read_structure(str(cif_path))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    chain_out = str(chain_id).strip()[:1] or "A"
    serial = atoms = residues = 0
    lines = [
        f"REMARK ApoMetalBench protein-only export from {Path(cif_path).name} chain {chain_id}"
    ]
    model = structure[0]
    chain = model.find_chain(str(chain_id))
    if chain is None:
        return {"status": "missing_chain", "output_pdb": str(out_path), "atoms": 0, "residues": 0}
    for residue in chain:
        if residue.name.strip().upper() not in AA3:
            continue
        auth_key = f"{residue.seqid.num}{pdb_character(residue.seqid.icode).strip()}"
        if allowed_auth_residues is not None and auth_key not in allowed_auth_residues:
            continue
        wrote = False
        for atom in residue:
            if atom.element.name.upper() == "H":
                continue
            element = atom.element.name.strip().upper()[:2]
            lines.append(
                f"ATOM  {serial + 1:5d} {format_pdb_atom_name(atom.name, element)}"
                f"{pdb_character(atom.altloc)}{residue.name.strip().upper():>3} {chain_out}"
                f"{int(residue.seqid.num):4d}{pdb_character(residue.seqid.icode)}   "
                f"{atom.pos.x:8.3f}{atom.pos.y:8.3f}{atom.pos.z:8.3f}"
                f"{float(atom.occ):6.2f}{float(atom.b_iso):6.2f}          {element:>2}"
            )
            serial += 1
            atoms += 1
            wrote = True
        residues += int(wrote)
    lines.extend(["TER", "END"])
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    reread = gemmi.read_pdb(str(tmp))
    if not reread or reread[0].find_chain(chain_out) is None:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"Invalid generated PDB: {out_path}")
    tmp.replace(out_path)
    return {
        "status": "ok",
        "output_pdb": str(out_path),
        "atoms": atoms,
        "residues": residues,
        "input_chain_id": chain_out,
    }


R0 = {
    ("NA", "I"): {"N": 1.88, "O": 1.75, "F": 1.67, "S": 2.23, "CL": 2.16, "BR": 2.32},
    ("MG", "II"): {"N": 1.78, "O": 1.67, "F": 1.64, "S": 2.20, "CL": 2.11, "BR": 2.26},
    ("K", "I"): {"N": 2.22, "O": 2.07, "F": 2.03, "S": 2.62, "CL": 2.49, "BR": 2.63},
    ("CA", "II"): {"N": 2.07, "O": 1.93, "F": 1.89, "S": 2.42, "CL": 2.33, "BR": 2.51},
    ("ZN", "II"): {"N": 1.75, "O": 1.69, "F": 1.64, "S": 2.09, "CL": 2.01, "BR": 2.14},
    ("FE", "II_LS"): {"N": 1.57, "O": 1.70, "F": 1.67, "S": 2.08, "CL": 2.05, "BR": 2.21},
    ("FE", "II_HS"): {"N": 1.76, "O": 1.70, "F": 1.67, "S": 2.08, "CL": 2.05, "BR": 2.21},
    ("FE", "III_LS"): {"N": 1.70, "O": 1.76, "F": 1.67, "S": 2.10, "CL": 2.09, "BR": 2.23},
    ("FE", "III_HS"): {"N": 1.83, "O": 1.76, "F": 1.67, "S": 2.10, "CL": 2.09, "BR": 2.23},
}
VALENCE_RANGES = {
    "I": {"green": (0.7, 1.3), "amber_low": (0.4, 0.7), "amber_high": (1.3, 1.6)},
    "II_MNFECO": {"green": (1.6, 2.4), "amber_low": (1.2, 1.6), "amber_high": (2.4, 2.8)},
    "II_NICUZN": {"green": (1.7, 2.3), "amber_low": (1.3, 1.7), "amber_high": (2.3, 2.7)},
    "II_MGCA": {"green": (1.7, 2.3), "amber_low": (1.4, 1.7), "amber_high": (2.3, 2.6)},
    "III": {"green": (2.7, 3.3), "amber_low": (2.5, 2.7), "amber_high": (3.3, 3.5)},
}


def classify_interval(value: float | None, ranges: dict) -> str:
    if value is None or not np.isfinite(value):
        return "not_applicable"
    low, high = ranges["green"]
    if low <= value <= high:
        return "green"
    for name in ["amber_low", "amber_high"]:
        low, high = ranges[name]
        if low <= value <= high:
            return "amber"
    return "red"


def occupancy_status(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return "amber"
    if 0.9 <= value <= 1.0:
        return "green"
    if 0.1 < value < 0.9:
        return "amber"
    return "red"


def bfactor_ratio(metal_b: float | None, env_b: float | None) -> float | None:
    if metal_b is None or env_b is None or metal_b <= 0 or env_b <= 0:
        return None
    return float(math.exp(-abs(math.log(metal_b / env_b))))


def bfactor_status(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return "amber"
    return "green" if value >= 0.86 else ("amber" if value >= 0.54 else "red")


def nvecsum_status(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return "not_applicable"
    return "green" if value <= 0.10 else ("amber" if value <= 0.23 else "red")


def density_status(rscc: float | None, rsr: float | None) -> str:
    if rscc is None or rsr is None or not np.isfinite(rscc) or not np.isfinite(rsr):
        return "amber"
    return "green" if rscc >= CFG.density_rscc_min and rsr <= CFG.density_rsr_max else "red"


def r0_hypotheses(metal: str) -> list[tuple[str, dict[str, float], dict]]:
    metal = metal.upper()
    rows = []
    for (candidate_metal, state), params in R0.items():
        if candidate_metal != metal:
            continue
        if state.startswith("I") and not state.startswith("II"):
            ranges = VALENCE_RANGES["I"]
        elif state.startswith("III"):
            ranges = VALENCE_RANGES["III"]
        elif metal in {"MG", "CA"}:
            ranges = VALENCE_RANGES["II_MGCA"]
        elif metal in {"NI", "CU", "ZN"}:
            ranges = VALENCE_RANGES["II_NICUZN"]
        else:
            ranges = VALENCE_RANGES["II_MNFECO"]
        rows.append((state, params, ranges))
    return rows


def compute_bond_valence(donors: pd.DataFrame, metal_pos: np.ndarray) -> dict:
    required = {"metal", "donor_element", "donor_b", "donor_xyz"}
    if donors.empty or not required <= set(donors.columns):
        return {"supported": False, "hypotheses": [], "best": {}}
    results = []
    elements = donors["donor_element"].astype(str).str.upper().tolist()
    coords = np.vstack(donors["donor_xyz"]) if len(donors) else np.empty((0, 3))
    distances = np.linalg.norm(coords - metal_pos[None, :], axis=1) if len(coords) else np.array([])
    for state, params, ranges in r0_hypotheses(str(donors["metal"].iloc[0])):
        if not elements or any(element not in params for element in elements):
            continue
        weights = np.array(
            [math.exp((params[element] - distance) / 0.37) for element, distance in zip(elements, distances)]
        )
        valence = float(weights.sum())
        unit = (coords - metal_pos[None, :]) / distances[:, None]
        nvec = (
            float(np.linalg.norm((unit * weights[:, None]).sum(axis=0)) / valence)
            if valence > 0
            else np.nan
        )
        env_b = float(
            np.average(pd.to_numeric(donors["donor_b"], errors="coerce"), weights=weights)
        )
        results.append(
            {
                "state": state,
                "valence": valence,
                "valence_status": classify_interval(valence, ranges),
                "nvecsum": nvec,
                "nvecsum_status": nvecsum_status(nvec),
                "env_b_weighted": env_b,
            }
        )
    rank = {"green": 0, "amber": 1, "red": 2, "not_applicable": 3}
    results.sort(
        key=lambda item: (
            rank[item["valence_status"]],
            rank[item["nvecsum_status"]],
            item["state"],
        )
    )
    return {"supported": bool(results), "hypotheses": results, "best": results[0] if results else {}}


def pdb_cif_url(pdb_id: str) -> str:
    return f"https://www.ebi.ac.uk/pdbe/entry-files/download/{pdb_id.lower()}.cif"


def validation_url(pdb_id: str) -> str:
    return f"https://www.ebi.ac.uk/pdbe/entry-files/download/{pdb_id.lower()}_validation.xml"


def sifts_url(pdb_id: str) -> str:
    return f"https://ftp.ebi.ac.uk/pub/databases/msd/sifts/xml/{pdb_id.lower()}.xml.gz"


def parse_validation(path: str | Path, chain: str, resnum: str, metal: str) -> dict:
    if not Path(path).exists():
        return {"validation_status": "missing", "rscc": np.nan, "rsr": np.nan}
    root = ET.parse(path).getroot()
    matches = []
    for node in root.iter():
        if node.tag.split("}")[-1] != "ModelledSubgroup":
            continue
        attributes = node.attrib
        if (
            attributes.get("chain") == str(chain)
            and attributes.get("resnum") == str(resnum)
            and attributes.get("resname", "").upper() == metal.upper()
        ):
            matches.append(attributes)
    if len(matches) != 1:
        return {
            "validation_status": f"match_count_{len(matches)}",
            "rscc": np.nan,
            "rsr": np.nan,
        }
    return {
        "validation_status": "ok",
        "rscc": float(matches[0].get("rscc", "nan")),
        "rsr": float(matches[0].get("rsr", "nan")),
    }


def parse_sifts(path: str | Path) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame()
    opener = gzip.open if str(path).endswith(".gz") else open
    rows = []
    with opener(path, "rb") as handle:
        root = ET.parse(handle).getroot()
    for residue in root.iter():
        if residue.tag.split("}")[-1] != "residue":
            continue
        refs = [child for child in residue if child.tag.split("}")[-1] == "crossRefDb"]
        pdb = next((ref.attrib for ref in refs if ref.attrib.get("dbSource") == "PDB"), None)
        uniprot = next(
            (ref.attrib for ref in refs if ref.attrib.get("dbSource") == "UniProt"), None
        )
        if pdb and uniprot:
            annotations = [
                (child.text or "").strip().lower().replace("-", "_").replace(" ", "_")
                for child in residue
                if child.tag.split("}")[-1] == "residueDetail"
            ]
            rows.append(
                {
                    "pdb_chain": pdb.get("dbChainId", ""),
                    "pdb_resnum": pdb.get("dbResNum", ""),
                    "pdb_resname": pdb.get("dbResName", ""),
                    "uniprot_id": uniprot.get("dbAccessionId", "").split("-")[0],
                    "uniprot_position": pd.to_numeric(uniprot.get("dbResNum"), errors="coerce"),
                    "uniprot_resname": uniprot.get("dbResName", ""),
                    "observed": "not_observed" not in annotations,
                }
            )
    return pd.DataFrame(rows).drop_duplicates()


def auth_residue_key(residue: gemmi.Residue) -> str:
    return f"{residue.seqid.num}{pdb_character(residue.seqid.icode).strip()}"


def find_metal(model: gemmi.Model, metal: str, chain_id: str, residue_id: str):
    matches = []
    for chain in model:
        if chain.name != str(chain_id):
            continue
        for residue in chain:
            if auth_residue_key(residue) != str(residue_id):
                continue
            for atom in residue:
                if atom.element.name.upper() == metal.upper():
                    matches.append((chain, residue, atom))
    return matches[0] if len(matches) == 1 else None


def _donor_record(
    structure: gemmi.Structure,
    model: gemmi.Model,
    metal_atom: gemmi.Atom,
    mark,
    cra,
    *,
    target_rule: str,
) -> dict:
    site_pos = structure.cell.find_nearest_pbc_position(
        metal_atom.pos, cra.atom.pos, int(mark.image_idx)
    )
    residue_name = cra.residue.name.strip().upper()
    return {
        "donor_match_status": "ok",
        "donor_chain": cra.chain.name,
        "donor_residue_id": auth_residue_key(cra.residue),
        "donor_residue": residue_name,
        "donor_atom": cra.atom.name.strip(),
        "donor_element": cra.atom.element.name.upper(),
        "donor_distance": metal_atom.pos.dist(site_pos),
        "donor_occupancy": float(cra.atom.occ),
        "donor_b": float(cra.atom.b_iso),
        "donor_altloc": pdb_character(cra.atom.altloc).strip(),
        "symmetry_image_idx": int(mark.image_idx),
        "donor_xyz": [site_pos.x, site_pos.y, site_pos.z],
        "donor_asu_xyz": [cra.atom.pos.x, cra.atom.pos.y, cra.atom.pos.z],
        "donor_class": (
            "protein"
            if residue_name in AA3
            else ("water" if residue_name in WATER_NAMES else "other")
        ),
        "target_distance_rule": target_rule,
    }


def _match_mespeus_donors(
    structure: gemmi.Structure,
    model: gemmi.Model,
    metal_atom: gemmi.Atom,
    marks: list,
    site_rows: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for row in site_rows.itertuples(index=False):
        options = []
        for mark in marks:
            cra = mark.to_cra(model)
            if (
                cra.chain.name == str(row.donor_chain)
                and auth_residue_key(cra.residue) == str(row.donor_residue_id)
                and cra.atom.name.strip() == str(row.donor_atom).strip()
            ):
                record = _donor_record(
                    structure, model, metal_atom, mark, cra, target_rule="mespeus_exact"
                )
                options.append(
                    (
                        abs(record["donor_distance"] - float(row.distance)),
                        -record["donor_occupancy"],
                        record["donor_altloc"],
                        record,
                    )
                )
        if options:
            record = sorted(options, key=lambda item: item[:3])[0][3]
            record["metal"] = row.metal
            record["mespeus_distance"] = float(row.distance)
            record["mespeus_distance_delta"] = record["donor_distance"] - float(row.distance)
            rows.append(record)
        else:
            rows.append(
                {
                    "donor_match_status": "not_found",
                    "metal": row.metal,
                    "donor_chain": row.donor_chain,
                    "donor_residue_id": row.donor_residue_id,
                    "donor_residue": row.donor_residue,
                    "donor_atom": row.donor_atom,
                }
            )
    return pd.DataFrame(rows)


def _detect_holo_donors(
    structure: gemmi.Structure,
    model: gemmi.Model,
    metal: str,
    metal_atom: gemmi.Atom,
    marks: list,
    target_rules: dict,
) -> pd.DataFrame:
    candidates = []
    for mark in marks:
        cra = mark.to_cra(model)
        element = cra.atom.element.name.upper()
        site_pos = structure.cell.find_nearest_pbc_position(
            metal_atom.pos, cra.atom.pos, int(mark.image_idx)
        )
        distance = metal_atom.pos.dist(site_pos)
        if distance < 0.1 or element in {"H", "C", "P"}:
            continue
        residue = cra.residue.name.strip().upper()
        atom = cra.atom.name.strip()
        exact_key = f"{residue}|{atom}"
        if exact_key in target_rules["exact"]:
            target = target_rules["exact"][exact_key]
            rule = "mespeus_target_exact"
        else:
            target = target_rules["element"].get(element)
            rule = "mespeus_target_element"
        if target is None or distance > target + CFG.mespeus_target_tolerance:
            continue
        record = _donor_record(
            structure, model, metal_atom, mark, cra, target_rule=rule
        )
        record["metal"] = metal
        key = (
            record["donor_chain"],
            record["donor_residue_id"],
            record["donor_atom"],
            record["symmetry_image_idx"],
        )
        candidates.append((key, record))
    best = {}
    for key, record in candidates:
        rank = (-record["donor_occupancy"], bool(record["donor_altloc"]), record["donor_altloc"])
        if key not in best or rank < best[key][0]:
            best[key] = (rank, record)
    return pd.DataFrame([best[key][1] for key in sorted(best)])


def donor_atom_evidence(
    cif_path: str | Path,
    site_rows: pd.DataFrame,
    target_rules: dict,
    metal: str,
    metal_chain: str,
    metal_residue_id: str,
) -> tuple[dict, pd.DataFrame]:
    structure = gemmi.read_structure(str(cif_path))
    model = structure[0]
    metal_hit = find_metal(model, metal, metal_chain, metal_residue_id)
    if metal_hit is None:
        return {"atom_match_status": "metal_not_unique"}, pd.DataFrame()
    _, _metal_residue, metal_atom = metal_hit
    mespeus_max = (
        pd.to_numeric(site_rows["distance"], errors="coerce").max()
        if "distance" in site_rows
        else np.nan
    )
    max_radius = max(4.0, float(target_rules.get("max_radius", 4.0)))
    if pd.notna(mespeus_max):
        max_radius = max(max_radius, float(mespeus_max) + 0.5)
    search = gemmi.NeighborSearch(model, structure.cell, max_radius).populate()
    marks = list(search.find_atoms(metal_atom.pos, "\0", radius=max_radius))
    matched = (
        _match_mespeus_donors(structure, model, metal_atom, marks, site_rows)
        if not site_rows.empty
        else pd.DataFrame()
    )
    mespeus_complete = not matched.empty and matched["donor_match_status"].eq("ok").all()
    donors = _detect_holo_donors(
        structure, model, metal, metal_atom, marks, target_rules
    )
    donor_source = "holo_mespeus_target_distance"
    mespeus_donor_match_status = (
        "not_applicable" if site_rows.empty else ("complete" if mespeus_complete else "incomplete")
    )
    metal_pos = np.array([metal_atom.pos.x, metal_atom.pos.y, metal_atom.pos.z])
    if donors.empty:
        protein = pd.DataFrame()
        matched_donors = pd.DataFrame()
        target_protein = pd.DataFrame()
    else:
        matched_mask = donors["donor_match_status"].eq("ok")
        protein = donors[
            matched_mask & donors.get("donor_class", pd.Series("", index=donors.index)).eq("protein")
        ].copy()
        matched_donors = donors[matched_mask].copy()
        target_protein = protein[
            protein["donor_chain"].eq(str(metal_chain))
            & pd.to_numeric(protein["symmetry_image_idx"], errors="coerce").fillna(0).eq(0)
        ].copy()
    bond_valence = compute_bond_valence(matched_donors, metal_pos)
    best = bond_valence.get("best", {})
    env_b_unweighted = (
        pd.to_numeric(matched_donors["donor_b"], errors="coerce").mean()
        if "donor_b" in matched_donors
        else np.nan
    )
    env_b = best.get("env_b_weighted", env_b_unweighted)
    if len(target_protein):
        anchor = gemmi.Position(*target_protein.iloc[0]["donor_asu_xyz"])
        gold_pos = structure.cell.find_nearest_pbc_position(anchor, metal_atom.pos, 0)
    else:
        gold_pos = metal_atom.pos
    evidence = {
        "atom_match_status": "ok",
        "donor_definition_status": "complete" if not donors.empty else "no_donors",
        "donor_definition_source": donor_source,
        "mespeus_donor_match_status": mespeus_donor_match_status,
        "metal_occupancy": float(metal_atom.occ),
        "metal_b": float(metal_atom.b_iso),
        "metal_altloc": pdb_character(metal_atom.altloc).strip(),
        "metal_asu_x": float(metal_atom.pos.x),
        "metal_asu_y": float(metal_atom.pos.y),
        "metal_asu_z": float(metal_atom.pos.z),
        "gold_metal_x": float(gold_pos.x),
        "gold_metal_y": float(gold_pos.y),
        "gold_metal_z": float(gold_pos.z),
        "protein_donor_count": int(len(protein)),
        "target_chain_protein_donor_count": int(len(target_protein)),
        "symmetry_donor_count": int(
            pd.to_numeric(donors.get("symmetry_image_idx"), errors="coerce").fillna(0).gt(0).sum()
        ) if "symmetry_image_idx" in donors else 0,
        "symmetry_protein_donor_count": int(
            pd.to_numeric(protein.get("symmetry_image_idx"), errors="coerce").fillna(0).gt(0).sum()
        ) if len(protein) else 0,
        "other_chain_protein_donor_count": int(
            (protein["donor_chain"] != str(metal_chain)).sum()
        )
        if len(protein)
        else 0,
        "min_donor_occupancy": (
            pd.to_numeric(donors["donor_occupancy"], errors="coerce").min()
            if "donor_occupancy" in donors
            else np.nan
        ),
        "min_protein_donor_occupancy": (
            pd.to_numeric(target_protein["donor_occupancy"], errors="coerce").min()
            if "donor_occupancy" in target_protein
            else np.nan
        ),
        "has_donor_altloc": bool(
            donors.get("donor_altloc", pd.Series(dtype=str)).fillna("").astype(str).ne("").any()
        ),
        "has_protein_donor_altloc": bool(
            target_protein.get("donor_altloc", pd.Series(dtype=str))
            .fillna("").astype(str).ne("").any()
        ),
        "cmm_parameter_supported": bool(bond_valence["supported"]),
        "bond_valence": best.get("valence", np.nan),
        "bond_valence_status": best.get("valence_status", "not_applicable"),
        "nvecsum": best.get("nvecsum", np.nan),
        "nvecsum_status": best.get("nvecsum_status", "not_applicable"),
        "cmm_hypotheses_json": json.dumps(bond_valence["hypotheses"], sort_keys=True),
        "environment_b": env_b,
        "b_factor_ratio": bfactor_ratio(float(metal_atom.b_iso), env_b),
    }
    evidence["occupancy_status"] = occupancy_status(evidence["metal_occupancy"])
    evidence["b_factor_status"] = bfactor_status(evidence["b_factor_ratio"])
    return evidence, donors


def map_protein_donors(
    donors: pd.DataFrame,
    sifts: pd.DataFrame,
    expected_uniprot: str,
    target_chain: str,
) -> dict:
    if donors.empty or not {"donor_match_status", "donor_class"} <= set(donors.columns):
        return {"mapping_status": "no_protein_donors", "canonical_donor_signature": ""}
    protein = donors[
        donors["donor_match_status"].eq("ok")
        & donors["donor_class"].eq("protein")
        & donors["donor_chain"].eq(str(target_chain))
        & pd.to_numeric(donors["symmetry_image_idx"], errors="coerce").fillna(0).eq(0)
    ].copy()
    if protein.empty:
        return {"mapping_status": "no_protein_donors", "canonical_donor_signature": ""}
    required = {"pdb_chain", "pdb_resnum", "uniprot_id", "uniprot_position"}
    if sifts.empty or not required <= set(sifts.columns):
        return {"mapping_status": "missing_sifts", "canonical_donor_signature": ""}
    donor_residues = protein[
        ["donor_chain", "donor_residue_id", "donor_residue"]
    ].drop_duplicates()
    available = sifts.copy()
    if "observed" in available:
        available = available[available["observed"].fillna(False)]
    merged = donor_residues.merge(
        available,
        left_on=["donor_chain", "donor_residue_id"],
        right_on=["pdb_chain", "pdb_resnum"],
        how="left",
    )
    expected_accession = str(expected_uniprot).split("-")[0]
    expected_count = len(donor_residues)
    resolved_positions = []
    for _, donor in donor_residues.iterrows():
        hits = merged[
            merged["donor_chain"].eq(donor["donor_chain"])
            & merged["donor_residue_id"].eq(donor["donor_residue_id"])
            & merged["uniprot_id"].fillna("").eq(expected_accession)
        ].copy()
        positions = sorted(
            set(pd.to_numeric(hits["uniprot_position"], errors="coerce").dropna().astype(int))
        )
        if len(positions) != 1:
            return {
                "mapping_status": "incomplete",
                "canonical_donor_signature": "",
                "mapped_protein_donor_count": len(resolved_positions),
            }
        if (
            hits["pdb_resname"].fillna("").astype(str).str.upper().map(AA3_TO1).fillna("?")
            != hits["uniprot_resname"].fillna("").astype(str).str.upper()
        ).any():
            return {
                "mapping_status": "donor_mutation",
                "canonical_donor_signature": "",
                "mapped_protein_donor_count": len(resolved_positions),
            }
        resolved_positions.append(positions[0])
    positions = sorted(set(resolved_positions))
    if len(positions) != expected_count:
        return {
            "mapping_status": "non_bijective",
            "canonical_donor_signature": "",
            "mapped_protein_donor_count": len(positions),
        }
    return {
        "mapping_status": "complete",
        "canonical_donor_signature": ";".join(map(str, positions)),
        "mapped_protein_donor_count": len(positions),
    }


def mutation_free_donor_coverage(
    apo_sifts: pd.DataFrame,
    expected_uniprot: str,
    donor_positions: set[int],
    apo_chain: str,
) -> tuple[bool, str]:
    required = {"uniprot_id", "uniprot_position", "pdb_resname", "uniprot_resname"}
    if apo_sifts.empty or not required <= set(apo_sifts.columns):
        return False, "apo_sifts_missing"
    mapped = apo_sifts[
        apo_sifts["uniprot_id"].eq(str(expected_uniprot).split("-")[0])
        & apo_sifts["pdb_chain"].eq(str(apo_chain))
    ].copy()
    if "observed" in mapped:
        mapped = mapped[mapped["observed"].fillna(False)]
    mapped["uniprot_position"] = pd.to_numeric(mapped["uniprot_position"], errors="coerce")
    subset = mapped[mapped["uniprot_position"].isin(donor_positions)]
    found = set(subset["uniprot_position"].dropna().astype(int))
    if found != donor_positions:
        return False, "apo_missing_gold_donor"
    if subset.groupby("uniprot_position")["pdb_resnum"].nunique().ne(1).any():
        return False, "apo_donor_mapping_ambiguous"
    for row in subset.itertuples(index=False):
        if AA3_TO1.get(str(row.pdb_resname).upper(), "?") != str(row.uniprot_resname).upper():
            return False, "apo_donor_mutation"
    return True, "ok"


def summarize_mespeus_matches(
    pairs: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    keys = pairs[["entry_key", "pdb_id", "metal", "metal_chain", "metal_residue_id"]].copy()
    mespeus = mespeus_rows_for_candidates(CFG.mespeus_archive, keys)
    if mespeus.empty:
        out = pairs.copy()
        out["mespeus_match_status"] = "missing"
        out["mespeus_site_key"] = ""
        return out, {}
    tagged = mespeus.merge(
        keys,
        on=["pdb_id", "metal", "metal_chain", "metal_residue_id"],
        how="left",
    )
    summary = (
        tagged.groupby("entry_key")
        .agg(
            mespeus_site_count=("mespeus_site_key", "nunique"),
            mespeus_site_key=(
                "mespeus_site_key",
                lambda values: ";".join(sorted(set(values))),
            ),
            mespeus_rmsd_max=("mespeus_rmsd", "max"),
            mespeus_coordination_number=("coordination_number", "max"),
            mespeus_donor_rows=("donor_atom", "size"),
        )
        .reset_index()
    )
    summary["mespeus_match_status"] = summary["mespeus_site_count"].map(
        lambda count: "unique" if count == 1 else "ambiguous"
    )
    out = pairs.merge(summary, on="entry_key", how="left")
    out["mespeus_match_status"] = out["mespeus_match_status"].fillna("missing")
    out["mespeus_site_key"] = out["mespeus_site_key"].fillna("")
    groups = {str(key): group for key, group in tagged.groupby("entry_key")}
    return out, groups


def evaluate_qc_one(payload: tuple[dict, list[dict], dict]) -> tuple[dict, list[dict]]:
    base, site_records, target_rules = payload
    base = dict(base)
    entry_key = str(base["entry_key"])
    base.update(
        {
            "site_context": "probable_biological",
            "metal_identity_confidence": "ambiguous",
            "common_coverage_status": "pending_afdb",
            "structure_qc_status": "pending",
        }
    )
    try:
        site_rows = pd.DataFrame(site_records)
        cif_path = CFG.mmcif_dir / f"{base['pdb_id']}.cif"
        evidence, donors = donor_atom_evidence(
            cif_path,
            site_rows,
            target_rules,
            base["metal"],
            base["metal_chain"],
            base["metal_residue_id"],
        )
        if not donors.empty:
            donors = donors.copy()
            donors["entry_key"] = entry_key
        base.update(evidence)
        validation = parse_validation(
            CFG.validation_dir / f"{base['pdb_id']}_validation.xml",
            base["metal_chain"],
            base["metal_residue_id"],
            base["metal"],
        )
        base.update(validation)
        base["density_status"] = density_status(validation.get("rscc"), validation.get("rsr"))
        holo_sifts = parse_sifts(CFG.sifts_dir / f"{base['pdb_id']}.xml.gz")
        mapping = (
            map_protein_donors(
                donors,
                holo_sifts,
                base["primary_uniprot_id"],
                base["metal_chain"],
            )
            if not donors.empty
            else {"mapping_status": "no_donors", "canonical_donor_signature": ""}
        )
        base.update(mapping)
        base["apo_donor_coverage_complete"] = False
        base["apo_donor_coverage_reason"] = "pending_coverage_selection"
        if evidence.get("cmm_parameter_supported") and validation.get("validation_status") == "ok":
            base["metal_identity_confidence"] = "structurally_supported"
        base["structure_qc_status"] = "evaluated"
        return base, donors.to_dict("records") if not donors.empty else []
    except Exception as exc:
        base.update(
            {
                "structure_qc_status": "failed",
                "structure_qc_error": f"{type(exc).__name__}: {exc}",
                "atom_match_status": "structure_error",
                "mapping_status": "not_evaluated",
            }
        )
        return base, []


def common_canonical_positions(
    holo_map: pd.DataFrame, apo_map: pd.DataFrame, afdb_position_set: set[int]
) -> set[int]:
    if (
        holo_map.empty
        or apo_map.empty
        or "uniprot_position" not in holo_map
        or "uniprot_position" not in apo_map
    ):
        return set()
    holo = set(pd.to_numeric(holo_map.uniprot_position, errors="coerce").dropna().astype(int))
    apo = set(pd.to_numeric(apo_map.uniprot_position, errors="coerce").dropna().astype(int))
    return holo & apo & set(map(int, afdb_position_set))


def afdb_model(uniprot_id: str) -> dict:
    accession = str(uniprot_id).split("-")[0]
    existing = sorted((CFG.raw / "alphafold_db").glob(f"AF-{accession}-F1*.cif"))
    if existing:
        return {"status": "ok", "path": str(existing[-1]), "entry_id": existing[-1].stem}
    try:
        payload = request_json(f"https://alphafold.ebi.ac.uk/api/prediction/{accession}")
    except NotFoundError:
        return {"status": "not_found", "path": "", "entry_id": ""}
    records = payload if isinstance(payload, list) else [payload]
    record = next(
        (
            item
            for item in records
            if str(item.get("uniprotAccession", "")).upper() == accession.upper()
        ),
        None,
    )
    if not record:
        return {"status": "not_found", "path": "", "entry_id": ""}
    url = record.get("cifUrl")
    entry = record.get("entryId", f"AF-{accession}-F1")
    if not url:
        return {"status": "not_found", "path": "", "entry_id": str(entry)}
    path = CFG.raw / "alphafold_db" / f"{safe_id(entry)}.cif"
    try:
        download_atomic(url, path)
    except NotFoundError:
        return {"status": "not_found", "path": "", "entry_id": str(entry)}
    return {"status": "ok", "path": str(path), "entry_id": str(entry)}


def afdb_positions(path: str | Path) -> set[int]:
    structure = gemmi.read_structure(str(path))
    chain = next(iter(structure[0]))
    return {
        int(residue.seqid.num)
        for residue in chain
        if residue.name.strip().upper() in AA3
    }


def sifts_chain_map(path: str | Path, chain: str, uniprot: str) -> pd.DataFrame:
    frame = parse_sifts(path)
    if frame.empty:
        return frame
    out = frame[
        frame["pdb_chain"].eq(str(chain))
        & frame["uniprot_id"].eq(str(uniprot).split("-")[0])
    ].copy()
    if "observed" in out:
        out = out[out["observed"].fillna(False)]
    return out


def _valid_pdb_files(paths: Iterable[Path]) -> bool:
    for path in paths:
        try:
            if not path.exists() or path.stat().st_size == 0 or not gemmi.read_pdb(str(path)):
                return False
        except Exception:
            return False
    return True


def _link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(FileNotFoundError):
        destination.unlink()
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _legacy_structure_paths(case_id: str) -> dict[str, dict[str, Path]]:
    root = CFG.processed / "structures"
    return {
        kind: {
            state: root / kind / f"{case_id}_{state}.pdb"
            for state in ["holo", "apo", "afdb"]
        }
        for kind in ["full", "common"]
    }


APO_FIELDS = [
    "apo_pdb_id",
    "apo_chain",
    "apo_assignment",
    "apo_resolution",
    "apo_experimental_method",
    "apo_mapped_percent",
    "apo_mapped_observed",
    "apo_unobserved",
    "apo_pocket_rmsd",
]


def scalar_number(value: object, default: float = np.nan) -> float:
    value = pd.to_numeric(value, errors="coerce")
    return default if pd.isna(value) else float(value)


def scalar_flag(value: object) -> bool:
    return False if value is None or pd.isna(value) else bool(value)


def scalar_text(value: object) -> str:
    return "" if value is None or pd.isna(value) else str(value).strip()


def holo_precoverage_eligible(row: dict) -> bool:
    return bool(
        row.get("donor_definition_status") == "complete"
        and scalar_number(row.get("holo_resolution")) <= CFG.core_resolution_max
        and row.get("atom_match_status") == "ok"
        and scalar_number(row.get("metal_occupancy")) >= CFG.min_atom_occupancy
        and scalar_number(row.get("min_protein_donor_occupancy")) >= CFG.min_atom_occupancy
        and not scalar_text(row.get("metal_altloc"))
        and not scalar_flag(row.get("has_protein_donor_altloc"))
        and scalar_number(row.get("target_chain_protein_donor_count"), 0)
        >= CFG.min_direct_protein_donors
        and scalar_number(row.get("symmetry_protein_donor_count"), 0) == 0
        and scalar_number(row.get("other_chain_protein_donor_count"), 0) == 0
        and row.get("mapping_status") == "complete"
    )


def select_apo_for_coverage(
    payload: tuple[dict, list[dict]],
) -> tuple[dict, dict, list[dict], str, str]:
    row, records = payload
    row = dict(row)
    donors = {
        int(position)
        for position in str(row.get("canonical_donor_signature", "")).split(";")
        if position
    }
    report = {
        "entry_key": row["entry_key"],
        "apo_selection_status": "failed",
        "apo_candidates_tested": 0,
        "apo_donor_coverage_complete": False,
        "apo_donor_coverage_reason": "no_eligible_apo",
    }
    if not donors:
        report["apo_donor_coverage_reason"] = "no_signature"
        return row, report, [], "excluded", "no_signature"
    candidates = pd.DataFrame(records)
    if candidates.empty:
        return row, report, [], "excluded", "no_eligible_apo"
    candidates = candidates[
        candidates["apo_assignment"].eq("A")
        & candidates["apo_experimental_method"].astype(str).str.upper().str.contains("X-RAY")
        & pd.to_numeric(candidates["apo_resolution"], errors="coerce").le(
            CFG.core_resolution_max
        )
        & ~candidates["apo_chain"].astype(str).str.contains(";", regex=False)
    ].copy()
    if candidates.empty:
        return row, report, [], "excluded", "no_eligible_apo_le_2_5"
    candidates = candidates.sort_values(
        [
            "apo_mapped_percent",
            "apo_unobserved",
            "apo_resolution",
            "apo_pocket_rmsd",
            "apo_pdb_id",
            "apo_chain",
        ],
        ascending=[False, True, True, True, True, True],
        na_position="last",
    ).drop_duplicates(["apo_pdb_id", "apo_chain"])
    assets = []
    last_reason = "no_donor_complete_apo"
    for rank, candidate in enumerate(candidates.itertuples(index=False), start=1):
        report["apo_candidates_tested"] = rank
        pdb_id = str(candidate.apo_pdb_id).lower()
        asset, status, message = download_asset(("sifts", pdb_id))
        assets.append(asset)
        if status in FAILURE_STATUSES:
            return row, report, assets, status, message
        if status == "not_found":
            last_reason = "apo_sifts_not_found"
            continue
        apo_sifts = parse_sifts(CFG.sifts_dir / f"{pdb_id}.xml.gz")
        covered, reason = mutation_free_donor_coverage(
            apo_sifts, row["primary_uniprot_id"], donors, str(candidate.apo_chain)
        )
        if not covered:
            last_reason = reason
            continue
        asset, status, message = download_asset(("cif", pdb_id))
        assets.append(asset)
        if status in FAILURE_STATUSES:
            return row, report, assets, status, message
        if status == "not_found":
            last_reason = "apo_cif_not_found"
            continue
        selected = candidate._asdict()
        row.update({field: selected.get(field) for field in APO_FIELDS})
        report.update(
            {
                "apo_selection_status": "complete",
                "apo_selection_rank": rank,
                "apo_donor_coverage_complete": True,
                "apo_donor_coverage_reason": "ok",
                **{f"selected_{field}": selected.get(field) for field in APO_FIELDS},
            }
        )
        row.update(report)
        return row, report, assets, "ok", ""
    report["apo_donor_coverage_reason"] = last_reason
    return row, report, assets, "excluded", last_reason


def coverage_one(payload: tuple[dict, dict, bool]) -> dict:
    row, af_model, allow_existing = payload
    base = {
        "entry_key": row["entry_key"],
        "common_coverage_status": "failed",
        "apo_selection_status": row.get("apo_selection_status", "complete"),
        "apo_selection_rank": row.get("apo_selection_rank", 1),
        "apo_candidates_tested": row.get("apo_candidates_tested", 1),
        "apo_donor_coverage_complete": row.get("apo_donor_coverage_complete", False),
        "apo_donor_coverage_reason": row.get("apo_donor_coverage_reason", "not_checked"),
        **{f"selected_{field}": row.get(field) for field in APO_FIELDS},
    }
    if row.get("mapping_status", "") != "complete":
        base["common_coverage_reason"] = "holo_mapping_incomplete"
        return base
    base["afdb_status"] = af_model.get("status", "unexpected_failed")
    base["afdb_path"] = af_model.get("path", "")
    if af_model.get("status") != "ok":
        base["common_coverage_reason"] = "afdb_unavailable"
        return base
    holo_map = sifts_chain_map(
        CFG.sifts_dir / f"{row['pdb_id']}.xml.gz",
        row["metal_chain"],
        row["primary_uniprot_id"],
    )
    apo_map = sifts_chain_map(
        CFG.sifts_dir / f"{row['apo_pdb_id']}.xml.gz",
        row["apo_chain"],
        row["primary_uniprot_id"],
    )
    common = common_canonical_positions(holo_map, apo_map, afdb_positions(af_model["path"]))
    donors = {
        int(position)
        for position in str(row.get("canonical_donor_signature", "")).split(";")
        if position
    }
    if not donors or not donors <= common:
        base["common_coverage_reason"] = "gold_donor_not_common"
        return base
    holo_auth = set(
        holo_map[holo_map["uniprot_position"].isin(common)]["pdb_resnum"].astype(str)
    )
    apo_auth = set(
        apo_map[apo_map["uniprot_position"].isin(common)]["pdb_resnum"].astype(str)
    )
    af_auth = {str(position) for position in common}
    case_id = stable_id("CASE", row["entry_key"])
    final_dir = CFG.structure_cache / case_id
    final_paths = {
        kind: {state: final_dir / kind / f"{state}.pdb" for state in ["holo", "apo", "afdb"]}
        for kind in ["full", "common"]
    }
    flat_paths = [path for group in final_paths.values() for path in group.values()]
    if allow_existing and _valid_pdb_files(flat_paths):
        return _coverage_success(base, case_id, common, final_paths)
    legacy = _legacy_structure_paths(case_id)
    legacy_flat = [path for group in legacy.values() for path in group.values()]
    if allow_existing and _valid_pdb_files(legacy_flat):
        temp_dir = CFG.work_dir / "coverage" / f"{case_id}_{os.getpid()}"
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        for kind in ["full", "common"]:
            for state in ["holo", "apo", "afdb"]:
                _link_or_copy(legacy[kind][state], temp_dir / kind / f"{state}.pdb")
        if final_dir.exists():
            shutil.rmtree(final_dir)
        temp_dir.replace(final_dir)
        return _coverage_success(base, case_id, common, final_paths)
    temp_dir = CFG.work_dir / "coverage" / f"{case_id}_{os.getpid()}"
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    sources = {
        "holo": CFG.mmcif_dir / f"{row['pdb_id']}.cif",
        "apo": CFG.mmcif_dir / f"{row['apo_pdb_id']}.cif",
        "afdb": Path(af_model["path"]),
    }
    af_chain = next(iter(gemmi.read_structure(str(af_model["path"]))[0])).name
    chains = {"holo": row["metal_chain"], "apo": row["apo_chain"], "afdb": af_chain}
    allowed = {"holo": holo_auth, "apo": apo_auth, "afdb": af_auth}
    try:
        for state in ["holo", "apo", "afdb"]:
            write_protein_pdb(sources[state], chains[state], temp_dir / "full" / f"{state}.pdb")
            write_protein_pdb(
                sources[state],
                chains[state],
                temp_dir / "common" / f"{state}.pdb",
                allowed[state],
            )
        generated = [
            temp_dir / kind / f"{state}.pdb"
            for kind in ["full", "common"]
            for state in ["holo", "apo", "afdb"]
        ]
        if not _valid_pdb_files(generated):
            raise ValueError("Generated structure set failed validation")
        if final_dir.exists():
            shutil.rmtree(final_dir)
        temp_dir.replace(final_dir)
    except Exception:
        with contextlib.suppress(Exception):
            shutil.rmtree(temp_dir)
        raise
    return _coverage_success(base, case_id, common, final_paths)


def _coverage_success(
    base: dict, case_id: str, common: set[int], paths: dict[str, dict[str, Path]]
) -> dict:
    base.update(
        {
            "common_coverage_status": "complete",
            "common_coverage_reason": "",
            "common_residue_count": len(common),
            "case_id": case_id,
            "holo_full_pdb": str(paths["full"]["holo"]),
            "apo_full_pdb": str(paths["full"]["apo"]),
            "afdb_full_pdb": str(paths["full"]["afdb"]),
            "holo_input_pdb": str(paths["common"]["holo"]),
            "apo_input_pdb": str(paths["common"]["apo"]),
            "afdb_input_pdb": str(paths["common"]["afdb"]),
        }
    )
    return base


def classify_qc(row: pd.Series) -> tuple[str, str]:
    hard = []
    if row.get("donor_definition_status") != "complete":
        hard.append("donor_definition")
    if scalar_number(row.get("holo_resolution"), np.inf) > CFG.core_resolution_max:
        hard.append("holo_resolution")
    if scalar_number(row.get("apo_resolution"), np.inf) > CFG.core_resolution_max:
        hard.append("apo_resolution")
    if row.get("atom_match_status") != "ok":
        hard.append("metal_atom")
    metal_occupancy = scalar_number(row.get("metal_occupancy"), -np.inf)
    if metal_occupancy < CFG.min_atom_occupancy:
        hard.append("metal_occupancy")
    if metal_occupancy > 1.0 + 1e-6:
        hard.append("metal_occupancy_above_one")
    if scalar_number(row.get("min_protein_donor_occupancy"), -np.inf) < CFG.min_atom_occupancy:
        hard.append("donor_occupancy")
    if scalar_number(row.get("min_direct_donor_distance"), np.inf) < 1.0:
        hard.append("atomic_overlap")
    if scalar_text(row.get("metal_altloc")) or scalar_flag(row.get("has_protein_donor_altloc")):
        hard.append("altloc")
    if scalar_number(row.get("target_chain_protein_donor_residue_count"), 0) < CFG.min_direct_protein_donors:
        hard.append("protein_donor_residues")
    if scalar_number(row.get("symmetry_protein_donor_count"), 0) > 0:
        hard.append("symmetry_coordination")
    if scalar_number(row.get("other_chain_protein_donor_count"), 0) > 0:
        hard.append("other_chain_coordination")
    if row.get("mapping_status") != "complete":
        hard.append("sifts_mapping")
    if hard:
        return "red", "|".join(hard)
    def normalized_status(value: object, missing: str = "amber") -> str:
        value = scalar_text(value).lower()
        return value if value in {"green", "amber", "red", "not_applicable"} else missing

    status_by_name = {
        "density": normalized_status(row.get("density_status")),
        "occupancy": normalized_status(row.get("occupancy_status")),
        "b_factor": normalized_status(row.get("b_factor_status")),
    }
    if scalar_flag(row.get("cmm_parameter_supported")):
        for key in ["bond_valence_status", "nvecsum_status"]:
            status_by_name[key.removesuffix("_status")] = normalized_status(row.get(key))
    warnings = [f"{name}_{status}" for name, status in status_by_name.items() if status in {"red", "amber"}]
    if (
        row.get("mespeus_match_status") == "unique"
        and scalar_number(row.get("mespeus_rmsd_max")) > CFG.mespeus_rmsd_warn
    ):
        warnings.append("mespeus_geometry_rmsd")
    if scalar_flag(row.get("has_donor_altloc")) and not scalar_flag(row.get("has_protein_donor_altloc")):
        warnings.append("nonprotein_donor_altloc")
    if scalar_number(row.get("symmetry_donor_count"), 0) > scalar_number(
        row.get("symmetry_protein_donor_count"), 0
    ):
        warnings.append("nonprotein_symmetry_donor")
    statuses = list(status_by_name.values())
    red_count = statuses.count("red")
    if row.get("density_status") == "red" and red_count >= 2:
        return "red", "density_plus_independent_outlier"
    if warnings:
        return "amber", "|".join(warnings)
    return "green", ""


def finalize_qc(observations: pd.DataFrame, coverage: pd.DataFrame) -> pd.DataFrame:
    coverage_owned = [
        "common_coverage_status",
        "common_coverage_reason",
        "apo_donor_coverage_complete",
        "apo_donor_coverage_reason",
        "apo_selection_status",
        "apo_selection_rank",
        "apo_candidates_tested",
    ]
    out = observations.drop(columns=coverage_owned, errors="ignore").merge(
        coverage, on="entry_key", how="left", validate="one_to_one"
    )
    for field in APO_FIELDS:
        selected = f"selected_{field}"
        if selected in out:
            replacement = out[selected]
            if replacement.dtype == object:
                use = replacement.fillna("").astype(str).ne("")
            else:
                use = replacement.notna()
            out.loc[use, field] = replacement.loc[use]
    tiers = []
    exclusions = []
    warnings = []
    for _, row in out.iterrows():
        qc_tier, qc_reason = classify_qc(row)
        if row.get("common_coverage_status") != "complete":
            coverage_reason = str(row.get("common_coverage_reason", "common_coverage"))
            combined = [reason for reason in [coverage_reason, qc_reason] if reason]
            tiers.append("red")
            exclusions.append("|".join(dict.fromkeys("|".join(combined).split("|"))))
            warnings.append("")
        else:
            tiers.append(qc_tier)
            exclusions.append(qc_reason if qc_tier == "red" else "")
            warnings.append(qc_reason if qc_tier == "amber" else "")
    out["qc_tier"] = tiers
    out["qc_warnings"] = warnings
    out["exclusion_reasons"] = exclusions
    return out


def add_site_ids(observations: pd.DataFrame) -> pd.DataFrame:
    out = observations.copy()
    if "canonical_donor_signature" not in out:
        out["canonical_donor_signature"] = ""
    out["canonical_donor_signature"] = out["canonical_donor_signature"].fillna("").astype(str)

    def make_site_id(row: pd.Series) -> str:
        signature = row.get("canonical_donor_signature", "")
        if signature and row.get("mapping_status") == "complete":
            return stable_id(
                "SITE", row.get("primary_uniprot_id", ""), row.get("metal", ""), signature
            )
        return stable_id("UNRESOLVED", row.get("entry_key", ""))

    out["site_id"] = out.apply(make_site_id, axis=1)
    out["site_family_id"] = out.apply(
        lambda row: stable_id(
            "FAMILY", row.get("primary_uniprot_id", ""), row.get("canonical_donor_signature", "")
        )
        if row.get("canonical_donor_signature", "") and row.get("mapping_status") == "complete"
        else "",
        axis=1,
    )
    out["near_duplicate_candidate"] = False
    resolved = out["canonical_donor_signature"].ne("") & out["mapping_status"].eq("complete")
    for _, group in out[resolved].groupby(
        ["primary_uniprot_id", "metal"]
    ):
        signatures = {
            index: set(map(int, row.canonical_donor_signature.split(";")))
            for index, row in group.iterrows()
        }
        indices = list(signatures)
        for offset, left in enumerate(indices):
            for right in indices[offset + 1 :]:
                a, b = signatures[left], signatures[right]
                if a != b and bool(a & b):
                    out.loc[[left, right], "near_duplicate_candidate"] = True
    return out


def rank_holo_observations(observations: pd.DataFrame) -> pd.DataFrame:
    out = observations.copy()
    qc_rank = {"green": 0, "amber": 1, "red": 2}
    evidence_rank = {
        "physiological_supported": 0,
        "probable_biological": 1,
        "experimentally_bound_exogenous": 2,
        "ambiguous": 3,
        "likely_artifactual": 4,
    }
    out["_qc_rank"] = out["qc_tier"].map(qc_rank).fillna(9)
    out["_context_rank"] = out.get(
        "site_context", pd.Series("probable_biological", index=out.index)
    ).map(evidence_rank).fillna(9)
    out["_density_rank"] = -pd.to_numeric(out.get("rscc"), errors="coerce").fillna(-1)
    out = out.sort_values(
        [
            "site_id",
            "_qc_rank",
            "_context_rank",
            "_density_rank",
            "holo_resolution",
            "entry_key",
        ],
        na_position="last",
    )
    out["observation_rank"] = out.groupby("site_id").cumcount() + 1
    out["is_representative_holo"] = out["observation_rank"].eq(1)
    return out.drop(columns=["_qc_rank", "_context_rank", "_density_rank"])


def prepare_uniprot_fasta(accessions: Iterable[str], out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for accession in sorted(
        {str(value).split("-")[0].upper() for value in accessions if str(value).strip()}
    ):
        source = CFG.raw / "uniprot" / f"{accession}.fasta"
        download_atomic(f"https://rest.uniprot.org/uniprotkb/{accession}.fasta", source)
        lines = source.read_text(encoding="utf-8").splitlines()
        sequence = "".join(line.strip() for line in lines if line and not line.startswith(">"))
        if not sequence:
            raise ValueError(f"Empty UniProt FASTA: {accession}")
        records.append(f">{accession}\n{sequence}\n")
    tmp = out_path.with_suffix(out_path.suffix + ".part")
    tmp.write_text("".join(records), encoding="utf-8")
    tmp.replace(out_path)
    return out_path


def assign_nr30_clusters(sites: pd.DataFrame, work_dir: Path, threads: int) -> pd.DataFrame:
    out = sites.copy()
    if out.empty:
        out["uniprot_accession"] = ""
        out["nr30_cluster_id"] = ""
        return out
    accessions = sorted(
        set(out["primary_uniprot_id"].astype(str).str.split("-").str[0].str.upper())
    )
    fasta = prepare_uniprot_fasta(accessions, work_dir / "qc_pass_sequences.fasta")
    output_prefix = work_dir / "mmseqs" / "qc_pass"
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    tmp = work_dir / "mmseqs_tmp"
    mmseqs_bin = Path(sys.executable).with_name("mmseqs")
    if not mmseqs_bin.exists():
        fallback = Path(shutil.which("mmseqs") or mmseqs_bin)
        mmseqs_bin = fallback if fallback.exists() else mmseqs_bin
    if not mmseqs_bin.exists():
        raise FileNotFoundError(f"MMseqs2 not found: {mmseqs_bin}")
    command = [
        str(mmseqs_bin),
        "easy-cluster",
        str(fasta),
        str(output_prefix),
        str(tmp),
        "--min-seq-id",
        str(CFG.mmseqs_identity),
        "-c",
        str(CFG.mmseqs_coverage),
        "--cov-mode",
        "0",
        "--threads",
        str(threads),
        "-v",
        "1",
    ]
    subprocess.run(command, check=True)
    pairs = pd.read_csv(
        Path(str(output_prefix) + "_cluster.tsv"),
        sep="\t",
        header=None,
        names=["nr30_representative_uniprot", "member_uniprot"],
        keep_default_na=False,
    )
    mapping = dict(
        zip(
            pairs["member_uniprot"].astype(str),
            pairs["nr30_representative_uniprot"].astype(str),
        )
    )
    out["uniprot_accession"] = (
        out["primary_uniprot_id"].astype(str).str.split("-").str[0].str.upper()
    )
    out["nr30_cluster_id"] = out["uniprot_accession"].map(mapping)
    if out["nr30_cluster_id"].isna().any():
        raise RuntimeError("MMseqs2 omitted one or more QC-pass UniProt sequences")
    return out


# ----------------------------- Stage execution -----------------------------


def _task_record(stage: str, item_id: str, fingerprint: str, status: str, message: str = "", payload: dict | None = None) -> dict:
    return {
        "stage": stage,
        "item_id": item_id,
        "fingerprint": fingerprint,
        "status": status,
        "message": message,
        "payload": payload or {},
    }


def _finish_expected(
    con: duckdb.DuckDBPyConnection,
    tracker: Progress,
    stage: str,
    fingerprint: str,
    expected_ids: list[str],
) -> None:
    records = task_records(con, stage, fingerprint, expected_ids)
    status_by_id = dict(zip(records.item_id.astype(str), records.status.astype(str))) if not records.empty else {}
    missing = [item_id for item_id in expected_ids if item_id not in status_by_id]
    failed = [
        item_id
        for item_id, status in status_by_id.items()
        if status in FAILURE_STATUSES
    ]
    if missing or failed:
        raise StageIncomplete(
            f"{stage} incomplete: missing={len(missing)}, failed={len(failed)}"
        )
    tracker.set_total(len(expected_ids))


def require_current_stage_complete(
    con: duckdb.DuckDBPyConnection, stage: str, expected_ids: list[str]
) -> None:
    fingerprint = stage_fingerprint(stage)
    records = task_records(con, stage, fingerprint, expected_ids)
    status_by_id = (
        dict(zip(records.item_id.astype(str), records.status.astype(str)))
        if not records.empty
        else {}
    )
    missing = [item_id for item_id in expected_ids if item_id not in status_by_id]
    invalid = [
        item_id
        for item_id, status in status_by_id.items()
        if status not in TERMINAL_STATUSES
    ]
    if missing or invalid:
        raise StageIncomplete(
            f"Current {stage} checkpoint incomplete: missing={len(missing)}, invalid={len(invalid)}, "
            f"fingerprint={fingerprint}"
        )


def run_candidates(
    con: duckdb.DuckDBPyConnection,
    tracker: Progress,
    scope: str,
    limit_per_metal: int,
    redo: str,
    workers: int,
    batch_size: int,
) -> None:
    metals = tuple(mespeus_member_map(CFG.mespeus_archive))
    fingerprint = stage_fingerprint("candidates")
    search_ids = [f"search:{metal}" for metal in metals]
    pending_search, counts = scheduled_items(
        con, "candidates", fingerprint, search_ids, redo
    )
    tracker.total = len(search_ids)
    tracker.counts.update(counts)
    if pending_search:
        with ThreadPoolExecutor(max_workers=min(workers, len(pending_search))) as pool:
            futures = {
                pool.submit(query_ahoj_metal, item_id.split(":", 1)[1]): item_id
                for item_id in pending_search
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="AHoJ searches"):
                item_id = futures[future]
                metal = item_id.split(":", 1)[1]
                try:
                    frame = future.result()
                    if table_exists(con, "ahoj_candidates"):
                        con.execute('DELETE FROM ahoj_candidates WHERE metal=?', [metal])
                    if not frame.empty:
                        upsert_dataframe(con, "ahoj_candidates", frame, ["entry_key"])
                    status_row = pd.DataFrame(
                        [{"metal": metal, "query_status": "ok", "candidate_count": len(frame), "source": "api"}]
                    )
                    upsert_dataframe(con, "ahoj_query_status", status_row, ["metal"])
                    task = _task_record("candidates", item_id, fingerprint, "ok")
                except RetryableRequestError as exc:
                    task = _task_record("candidates", item_id, fingerprint, "retryable_failed", str(exc))
                except Exception as exc:
                    task = _task_record("candidates", item_id, fingerprint, "unexpected_failed", f"{type(exc).__name__}: {exc}")
                write_task_items(con, [task])
                tracker.add(task["status"], task.get("message", ""))
                tracker.flush()
    candidates = select_candidate_scope(con, scope, limit_per_metal)
    pair_ids = [f"pair:{entry_key}" for entry_key in candidates["entry_key"].astype(str)]
    expected_ids = search_ids + pair_ids
    pending_pairs, pair_counts = scheduled_items(
        con, "candidates", fingerprint, pair_ids, redo
    )
    tracker.set_total(len(expected_ids))
    for key, value in pair_counts.items():
        tracker.counts[key] += value
    by_entry = candidates.set_index(candidates["entry_key"].astype(str)).to_dict("index")
    for offset in range(0, len(pending_pairs), batch_size):
        batch_ids = pending_pairs[offset : offset + batch_size]
        pair_rows: list[dict] = []
        apo_rows: list[dict] = []
        task_rows: list[dict] = []
        with ThreadPoolExecutor(max_workers=min(workers, max(1, len(batch_ids)))) as pool:
            futures = {
                pool.submit(fetch_ahoj_entry, {"entry_key": item_id.split(":", 1)[1], **by_entry[item_id.split(":", 1)[1]]}): item_id
                for item_id in batch_ids
            }
            for future in as_completed(futures):
                item_id = futures[future]
                entry_key = item_id.split(":", 1)[1]
                try:
                    pair, apo = future.result()
                    pair_rows.append(pair)
                    apo_rows.extend(apo)
                    status = "ok" if pair.get("pair_status") == "ok" else "excluded"
                    task_rows.append(_task_record("candidates", item_id, fingerprint, status))
                except RetryableRequestError as exc:
                    pair_rows.append({"entry_key": entry_key, **by_entry[entry_key], "pair_status": "request_failed", "message": str(exc)})
                    task_rows.append(_task_record("candidates", item_id, fingerprint, "retryable_failed", str(exc)))
                except Exception as exc:
                    message = f"{type(exc).__name__}: {exc}"
                    pair_rows.append({"entry_key": entry_key, **by_entry[entry_key], "pair_status": "request_failed", "message": message})
                    task_rows.append(_task_record("candidates", item_id, fingerprint, "unexpected_failed", message))
        if pair_rows:
            upsert_dataframe(con, "ahoj_pairs", pd.DataFrame(pair_rows), ["entry_key"])
        delete_table_keys(con, "ahoj_apo_candidates", "entry_key", [item.split(":", 1)[1] for item in batch_ids])
        if apo_rows:
            if table_exists(con, "ahoj_apo_candidates"):
                existing = read_table(con, "ahoj_apo_candidates")
                del existing
            upsert_dataframe(
                con,
                "ahoj_apo_candidates",
                pd.DataFrame(apo_rows).drop_duplicates(),
                ["entry_key", "apo_pdb_id", "apo_chain"],
            )
        write_task_items(con, task_rows)
        for task in task_rows:
            tracker.add(task["status"], task.get("message", ""))
        tracker.flush()
    _finish_expected(con, tracker, "candidates", fingerprint, expected_ids)


def _asset_spec(kind: str, pdb_id: str) -> tuple[Path, str]:
    pdb_id = pdb_id.lower()
    if kind == "cif":
        return CFG.mmcif_dir / f"{pdb_id}.cif", pdb_cif_url(pdb_id)
    if kind == "validation":
        return CFG.validation_dir / f"{pdb_id}_validation.xml", validation_url(pdb_id)
    if kind == "sifts":
        return CFG.sifts_dir / f"{pdb_id}.xml.gz", sifts_url(pdb_id)
    raise ValueError(kind)


def download_asset(payload: tuple[str, str]) -> tuple[dict, str, str]:
    kind, pdb_id = payload
    path, url = _asset_spec(kind, pdb_id)
    try:
        path, existed = download_atomic(url, path)
        row = {
            "asset_id": f"{kind}:{pdb_id.lower()}",
            "pdb_id": pdb_id.lower(),
            "kind": kind,
            "status": "cached" if existed else "downloaded",
            "path": str(path),
            "url": url,
            "size_bytes": path.stat().st_size,
            "sha256": file_sha256(path),
            "message": "",
        }
        return row, "ok", ""
    except NotFoundError as exc:
        row = {
            "asset_id": f"{kind}:{pdb_id.lower()}",
            "pdb_id": pdb_id.lower(),
            "kind": kind,
            "status": "not_found",
            "path": str(path),
            "url": url,
            "message": str(exc),
        }
        return row, "not_found", str(exc)
    except RetryableRequestError as exc:
        row = {
            "asset_id": f"{kind}:{pdb_id.lower()}",
            "pdb_id": pdb_id.lower(),
            "kind": kind,
            "status": "failed",
            "path": str(path),
            "url": url,
            "message": str(exc),
        }
        return row, "retryable_failed", str(exc)
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        row = {
            "asset_id": f"{kind}:{pdb_id.lower()}",
            "pdb_id": pdb_id.lower(),
            "kind": kind,
            "status": "failed",
            "path": str(path),
            "url": url,
            "message": message,
        }
        return row, "unexpected_failed", message


def run_assets(
    con: duckdb.DuckDBPyConnection,
    tracker: Progress,
    scope: str,
    limit_per_metal: int,
    redo: str,
    workers: int,
    batch_size: int,
) -> None:
    pairs = eligible_pairs_for_scope(con, scope, limit_per_metal)
    if pairs.empty:
        raise StageIncomplete("No eligible pairs are available for asset download")
    all_structures = sorted(
        set(pairs["pdb_id"].astype(str).str.lower())
        | set(pairs["apo_pdb_id"].astype(str).str.lower())
    )
    holo_structures = sorted(set(pairs["pdb_id"].astype(str).str.lower()))
    specs = (
        [("cif", pdb_id) for pdb_id in all_structures]
        + [("validation", pdb_id) for pdb_id in holo_structures]
        + [("sifts", pdb_id) for pdb_id in all_structures]
    )
    expected_ids = [f"{kind}:{pdb_id}" for kind, pdb_id in specs]
    fingerprint = stage_fingerprint("assets")
    pending_ids, counts = scheduled_items(con, "assets", fingerprint, expected_ids, redo)
    pending_set = set(pending_ids)
    pending_specs = [spec for spec in specs if f"{spec[0]}:{spec[1]}" in pending_set]
    tracker.total = len(expected_ids)
    tracker.counts.update(counts)
    for offset in range(0, len(pending_specs), batch_size):
        batch = pending_specs[offset : offset + batch_size]
        asset_rows = []
        tasks = []
        with ThreadPoolExecutor(max_workers=min(workers, max(1, len(batch)))) as pool:
            futures = {pool.submit(download_asset, spec): spec for spec in batch}
            for future in tqdm(as_completed(futures), total=len(futures), desc="assets", leave=False):
                row, status, message = future.result()
                asset_rows.append(row)
                tasks.append(
                    _task_record("assets", row["asset_id"], fingerprint, status, message)
                )
        upsert_dataframe(con, "asset_manifest", pd.DataFrame(asset_rows), ["asset_id"])
        write_task_items(con, tasks)
        for task in tasks:
            tracker.add(task["status"], task.get("message", ""))
        tracker.flush()
    _finish_expected(con, tracker, "assets", fingerprint, expected_ids)


def run_qc(
    con: duckdb.DuckDBPyConnection,
    tracker: Progress,
    scope: str,
    limit_per_metal: int,
    redo: str,
    workers: int,
    batch_size: int,
) -> None:
    pairs = eligible_pairs_for_scope(con, scope, limit_per_metal)
    if pairs.empty:
        raise StageIncomplete("No eligible pairs are available for QC")
    expected_ids = pairs["entry_key"].astype(str).tolist()
    fingerprint = stage_fingerprint("qc")
    pending_ids, counts = scheduled_items(con, "qc", fingerprint, expected_ids, redo)
    tracker.total = len(expected_ids)
    tracker.counts.update(counts)
    tracker.flush()
    if not pending_ids:
        _finish_expected(con, tracker, "qc", fingerprint, expected_ids)
        return
    pending_pairs = pairs[
        pairs["entry_key"].astype(str).isin(set(pending_ids))
    ].copy()
    pending_pairs, mespeus_groups = summarize_mespeus_matches(pending_pairs)
    target_rules = {
        metal: mespeus_target_rules(metal)
        for metal in sorted(set(pending_pairs["metal"].astype(str).str.upper()))
    }
    row_by_id = {
        str(row["entry_key"]): row
        for row in pending_pairs.to_dict("records")
    }
    for offset in range(0, len(pending_ids), batch_size):
        batch_ids = pending_ids[offset : offset + batch_size]
        observations = []
        donors = []
        tasks = []
        payloads = [
            (
                row_by_id[item_id],
                mespeus_groups.get(item_id, pd.DataFrame()).to_dict("records")
                if item_id in mespeus_groups
                else [],
                target_rules[str(row_by_id[item_id]["metal"]).upper()],
            )
            for item_id in batch_ids
        ]
        with ProcessPoolExecutor(max_workers=min(workers, max(1, len(payloads)))) as pool:
            futures = {
                pool.submit(evaluate_qc_one, payload): payload[0]["entry_key"]
                for payload in payloads
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="site QC", leave=False):
                item_id = str(futures[future])
                try:
                    observation, donor_rows = future.result()
                    observations.append(observation)
                    donors.extend(donor_rows)
                    if observation.get("structure_qc_status") == "failed":
                        tasks.append(
                            _task_record(
                                "qc",
                                item_id,
                                fingerprint,
                                "unexpected_failed",
                                str(observation.get("structure_qc_error", "structure QC failed")),
                            )
                        )
                    else:
                        tasks.append(_task_record("qc", item_id, fingerprint, "ok"))
                except Exception as exc:
                    message = f"{type(exc).__name__}: {exc}"
                    tasks.append(
                        _task_record("qc", item_id, fingerprint, "unexpected_failed", message)
                    )
        if observations:
            upsert_dataframe(
                con,
                "site_observations_precoverage",
                pd.DataFrame(observations),
                ["entry_key"],
            )
        delete_table_keys(con, "site_donor_atoms", "entry_key", batch_ids)
        if donors:
            donor_frame = pd.DataFrame(donors)
            if "donor_xyz" in donor_frame:
                donor_frame["donor_xyz"] = donor_frame["donor_xyz"].map(
                    lambda value: list(value) if isinstance(value, (list, tuple, np.ndarray)) else value
                )
            append_dataframe(con, "site_donor_atoms", donor_frame)
        write_task_items(con, tasks)
        for task in tasks:
            tracker.add(task["status"], task.get("message", ""))
        tracker.flush()
    _finish_expected(con, tracker, "qc", fingerprint, expected_ids)


def run_coverage(
    con: duckdb.DuckDBPyConnection,
    tracker: Progress,
    scope: str,
    limit_per_metal: int,
    redo: str,
    workers: int,
    batch_size: int,
) -> None:
    pairs = eligible_pairs_for_scope(con, scope, limit_per_metal)
    if pairs.empty:
        raise StageIncomplete("No eligible pairs are available for coverage")
    pair_ids = pairs["entry_key"].astype(str).tolist()
    require_current_stage_complete(con, "qc", pair_ids)
    observations = read_table(con, "site_observations_precoverage")
    expected_set = set(pairs["entry_key"].astype(str))
    observations = observations[
        observations["entry_key"].astype(str).isin(expected_set)
    ].copy()
    if len(observations) != len(expected_set):
        raise StageIncomplete(
            f"QC observations incomplete: expected={len(expected_set)}, observed={len(observations)}"
        )
    expected_ids = observations["entry_key"].astype(str).tolist()
    fingerprint = stage_fingerprint("coverage")
    pending_ids, counts = scheduled_items(con, "coverage", fingerprint, expected_ids, redo)
    tracker.total = len(expected_ids)
    tracker.counts.update(counts)
    row_by_id = {str(row["entry_key"]): row for row in observations.to_dict("records")}
    accessions = sorted(
        {
            str(row_by_id[item_id].get("primary_uniprot_id", "")).split("-")[0]
            for item_id in pending_ids
            if holo_precoverage_eligible(row_by_id[item_id])
        }
    )
    af_models: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=min(12, max(1, len(accessions)))) as pool:
        futures = {pool.submit(afdb_model, accession): accession for accession in accessions}
        for future in tqdm(as_completed(futures), total=len(futures), desc="AFDB", leave=False):
            accession = futures[future]
            try:
                af_models[accession] = future.result()
            except RetryableRequestError as exc:
                af_models[accession] = {"status": "retryable_failed", "path": "", "message": str(exc)}
            except Exception as exc:
                af_models[accession] = {
                    "status": "unexpected_failed",
                    "path": "",
                    "message": f"{type(exc).__name__}: {exc}",
                }
    existing_any = set()
    if table_exists(con, "stage_items") and pending_ids:
        ids_frame = pd.DataFrame({"item_id": pending_ids})
        con.register("_pending", ids_frame)
        try:
            existing_any = set(
                con.execute(
                    "SELECT DISTINCT s.item_id FROM stage_items s JOIN _pending p USING(item_id) WHERE s.stage='coverage'"
                ).fetchdf()["item_id"].astype(str)
            )
        finally:
            con.unregister("_pending")
    for offset in range(0, len(pending_ids), batch_size):
        batch_ids = pending_ids[offset : offset + batch_size]
        payloads = []
        precomputed_rows = []
        precomputed_tasks = []
        batch_frame = pd.DataFrame({"entry_key": batch_ids})
        con.register("_coverage_batch", batch_frame)
        try:
            apo_candidates = con.execute(
                "SELECT a.* FROM ahoj_apo_candidates a JOIN _coverage_batch b USING(entry_key)"
            ).fetchdf()
        finally:
            con.unregister("_coverage_batch")
        apo_groups = {
            str(entry_key): group.to_dict("records")
            for entry_key, group in apo_candidates.groupby("entry_key")
        } if not apo_candidates.empty else {}
        selection_payloads = [
            (row_by_id[item_id], apo_groups.get(item_id, []))
            for item_id in batch_ids
            if holo_precoverage_eligible(row_by_id[item_id])
        ]
        selections = {}
        asset_rows = []
        if selection_payloads:
            with ThreadPoolExecutor(max_workers=min(12, len(selection_payloads))) as pool:
                futures = {
                    pool.submit(select_apo_for_coverage, payload): str(payload[0]["entry_key"])
                    for payload in selection_payloads
                }
                for future in tqdm(
                    as_completed(futures), total=len(futures), desc="apo selection", leave=False
                ):
                    item_id = futures[future]
                    try:
                        selected_row, report, assets, status, message = future.result()
                        selections[item_id] = (selected_row, report, status, message)
                        asset_rows.extend(assets)
                    except Exception as exc:
                        selections[item_id] = (
                            row_by_id[item_id],
                            {"entry_key": item_id},
                            "unexpected_failed",
                            f"{type(exc).__name__}: {exc}",
                        )
        if asset_rows:
            upsert_dataframe(con, "asset_manifest", pd.DataFrame(asset_rows), ["asset_id"])
        for item_id in batch_ids:
            if not holo_precoverage_eligible(row_by_id[item_id]):
                precomputed_rows.append(
                    {
                        "entry_key": item_id,
                        "common_coverage_status": "failed",
                        "common_coverage_reason": "holo_qc_ineligible",
                        "apo_selection_status": "not_evaluated",
                    }
                )
                precomputed_tasks.append(
                    _task_record("coverage", item_id, fingerprint, "excluded", "holo_qc_ineligible")
                )
                continue
            row, selection_report, selection_status, selection_message = selections[item_id]
            if selection_status in FAILURE_STATUSES:
                precomputed_tasks.append(
                    _task_record(
                        "coverage", item_id, fingerprint, selection_status, selection_message
                    )
                )
                continue
            if selection_status != "ok":
                precomputed_rows.append(
                    {
                        **selection_report,
                        "common_coverage_status": "failed",
                        "common_coverage_reason": selection_message or "no_donor_complete_apo",
                    }
                )
                precomputed_tasks.append(
                    _task_record(
                        "coverage", item_id, fingerprint, "excluded", selection_message
                    )
                )
                continue
            accession = str(row.get("primary_uniprot_id", "")).split("-")[0]
            af_model = af_models.get(accession, {"status": "not_needed", "path": ""})
            if af_model.get("status") in FAILURE_STATUSES:
                message = af_model.get("message", "AFDB request failed")
                precomputed_tasks.append(
                    _task_record("coverage", item_id, fingerprint, af_model["status"], message)
                )
                continue
            payloads.append((row, af_model, item_id not in existing_any))
        results = list(precomputed_rows)
        tasks = list(precomputed_tasks)
        if payloads:
            with ProcessPoolExecutor(max_workers=min(workers, len(payloads))) as pool:
                futures = {
                    pool.submit(coverage_one, payload): str(payload[0]["entry_key"])
                    for payload in payloads
                }
                for future in tqdm(as_completed(futures), total=len(futures), desc="coverage", leave=False):
                    item_id = futures[future]
                    try:
                        result = future.result()
                        results.append(result)
                        if result.get("common_coverage_status") == "complete":
                            status = "ok"
                        elif result.get("afdb_status") == "not_found":
                            status = "not_found"
                        else:
                            status = "excluded"
                        tasks.append(_task_record("coverage", item_id, fingerprint, status))
                    except Exception as exc:
                        message = f"{type(exc).__name__}: {exc}"
                        tasks.append(
                            _task_record("coverage", item_id, fingerprint, "unexpected_failed", message)
                        )
        if results:
            upsert_dataframe(con, "common_coverage_report", pd.DataFrame(results), ["entry_key"])
        write_task_items(con, tasks)
        for task in tasks:
            tracker.add(task["status"], task.get("message", ""))
        tracker.flush()
    _finish_expected(con, tracker, "coverage", fingerprint, expected_ids)


def _zero_case_reason(row: pd.Series, query_status: pd.DataFrame) -> str:
    query = query_status.loc[query_status["metal"].eq(row.metal), "query_status"]
    if query.empty or query.iloc[0] != "ok":
        return "ahoj_query_failed"
    if row.ahoj_candidates == 0:
        return "zero_ahoj_candidate"
    if row.matched_pairs == 0:
        return "zero_eligible_matched_apo"
    if row.qc_pass_sites == 0:
        return "zero_qc_pass_site"
    if row.nr30_sites == 0:
        return "not_selected_as_nr30_representative"
    return ""


def _build_summary_tables(
    metals: tuple[str, ...],
    candidates: pd.DataFrame,
    pairs: pd.DataFrame,
    final_observations: pd.DataFrame,
    sites: pd.DataFrame,
    qc_pass: pd.DataFrame,
    nr30: pd.DataFrame,
    query_status: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metal_summary = pd.DataFrame({"metal": metals})
    tables = [
        ("ahoj_candidates", candidates),
        ("matched_pairs", pairs),
        (
            "mespeus_unique",
            final_observations[
                final_observations["mespeus_match_status"].eq("unique")
            ],
        ),
        ("canonical_sites", sites),
        ("qc_pass_sites", qc_pass),
        ("nr30_sites", nr30),
    ]
    for column, frame in tables:
        counts = (
            frame.groupby("metal").size().rename(column).reset_index()
            if not frame.empty
            else pd.DataFrame(columns=["metal", column])
        )
        metal_summary = metal_summary.merge(counts, on="metal", how="left")
    for column, _ in tables:
        metal_summary[column] = (
            pd.to_numeric(metal_summary[column], errors="coerce").fillna(0).astype(int)
        )
    metal_summary["zero_case_reason"] = metal_summary.apply(
        lambda row: _zero_case_reason(row, query_status), axis=1
    )
    attrition = metal_summary.melt(
        id_vars=["metal"],
        value_vars=[name for name, _ in tables],
        var_name="stage",
        value_name="remaining_count",
    )
    attrition["reason"] = ""
    rejected = sites[
        sites["exclusion_reasons"].astype(str).ne("")
    ][["metal", "exclusion_reasons"]].copy()
    if not rejected.empty:
        rejected = rejected.assign(
            reason=rejected["exclusion_reasons"].str.split("|")
        ).explode("reason")
        rejected = (
            rejected.groupby(["metal", "reason"])
            .size()
            .rename("excluded_count")
            .reset_index()
            .assign(stage="qc_exclusion", remaining_count=0)
        )
        attrition = pd.concat([attrition, rejected], ignore_index=True)
    return metal_summary, attrition


def _publish_structures(qc_pass: pd.DataFrame, publish_root: Path) -> pd.DataFrame:
    out = qc_pass.copy()
    path_columns = {
        "holo_full_pdb": ("full", "holo"),
        "apo_full_pdb": ("full", "apo"),
        "afdb_full_pdb": ("full", "afdb"),
        "holo_input_pdb": ("common", "holo"),
        "apo_input_pdb": ("common", "apo"),
        "afdb_input_pdb": ("common", "afdb"),
    }
    for index, row in out.iterrows():
        site_root = publish_root / "structures" / safe_id(row["site_id"])
        for column, (kind, state) in path_columns.items():
            source = Path(row[column])
            destination = site_root / kind / f"{state}.pdb"
            _link_or_copy(source, destination)
            out.at[index, column] = str(
                CFG.processed / destination.relative_to(publish_root)
            )
    return out


def _validate_final_tables(
    observations: pd.DataFrame,
    sites: pd.DataFrame,
    qc_pass: pd.DataFrame,
    nr30: pd.DataFrame,
    metals: tuple[str, ...],
    metal_summary: pd.DataFrame,
) -> None:
    if sites["site_id"].duplicated().any():
        raise AssertionError("Canonical site_id is not unique")
    if not set(qc_pass["site_id"]) <= set(sites["site_id"]):
        raise AssertionError("QC-pass is not a canonical-site subset")
    if set(metal_summary["metal"]) != set(metals):
        raise AssertionError("metal_summary does not contain the full MESPEUS universe")
    if not qc_pass.empty and not qc_pass["common_coverage_status"].eq("complete").all():
        raise AssertionError("QC-pass includes incomplete common coverage")
    if not qc_pass.empty and not qc_pass["qc_tier"].isin({"green", "amber"}).all():
        raise AssertionError("QC-pass includes red or unknown QC tiers")
    if not qc_pass.empty and not qc_pass["mapping_status"].eq("complete").all():
        raise AssertionError("QC-pass includes incomplete holo donor mapping")
    if not qc_pass.empty and qc_pass["canonical_donor_signature"].fillna("").eq("").any():
        raise AssertionError("QC-pass includes an empty donor signature")
    coordinate_columns = ["gold_metal_x", "gold_metal_y", "gold_metal_z"]
    if not qc_pass.empty and not np.isfinite(
        qc_pass[coordinate_columns].apply(pd.to_numeric, errors="coerce").to_numpy()
    ).all():
        raise AssertionError("QC-pass includes invalid holo gold coordinates")
    if not nr30.empty:
        representative_counts = nr30.groupby("nr30_cluster_id")["uniprot_accession"].nunique()
        if representative_counts.gt(1).any():
            raise AssertionError("NR30 cluster contains multiple representative sequences")
    if observations.empty and not sites.empty:
        raise AssertionError("Canonical sites exist without observations")


def _atomic_publish(publish_dir: Path) -> None:
    target = CFG.processed
    previous = CFG.work_dir / "previous_v1"
    if previous.exists():
        shutil.rmtree(previous)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.replace(previous)
    try:
        publish_dir.replace(target)
    except Exception:
        if previous.exists() and not target.exists():
            previous.replace(target)
        raise
    if previous.exists():
        shutil.rmtree(previous)


def run_finalize(
    con: duckdb.DuckDBPyConnection,
    tracker: Progress,
    scope: str,
    limit_per_metal: int,
    mmseqs_threads: int,
) -> None:
    metals = tuple(mespeus_member_map(CFG.mespeus_archive))
    candidates = select_candidate_scope(con, scope, limit_per_metal)
    pairs = eligible_pairs_for_scope(con, scope, limit_per_metal)
    expected = set(pairs["entry_key"].astype(str))
    expected_ids = sorted(expected)
    require_current_stage_complete(con, "qc", expected_ids)
    require_current_stage_complete(con, "coverage", expected_ids)
    observations = read_table(con, "site_observations_precoverage")
    observations = observations[
        observations["entry_key"].astype(str).isin(expected)
    ].copy()
    coverage = read_table(con, "common_coverage_report")
    coverage = coverage[coverage["entry_key"].astype(str).isin(expected)].copy()
    if len(observations) != len(expected) or len(coverage) != len(expected):
        raise StageIncomplete(
            f"Finalize inputs incomplete: pairs={len(expected)}, qc={len(observations)}, coverage={len(coverage)}"
        )
    donors = read_table(con, "site_donor_atoms")
    donors = donors[donors["entry_key"].astype(str).isin(expected)].copy()
    donors["donor_distance"] = pd.to_numeric(donors["donor_distance"], errors="coerce")
    donor_min = (
        donors.groupby("entry_key", as_index=False)["donor_distance"]
        .min()
        .rename(columns={"donor_distance": "min_direct_donor_distance"})
    )
    target_donors = donors.merge(
        observations[["entry_key", "metal_chain"]].drop_duplicates("entry_key"),
        on="entry_key",
        how="inner",
        validate="many_to_one",
    )
    target_donors = target_donors[
        target_donors["donor_class"].eq("protein")
        & target_donors["donor_chain"].astype(str).eq(target_donors["metal_chain"].astype(str))
        & pd.to_numeric(target_donors["symmetry_image_idx"], errors="coerce").fillna(0).eq(0)
    ].copy()
    target_donors["donor_residue_key"] = (
        target_donors["donor_chain"].astype(str)
        + ":"
        + target_donors["donor_residue_id"].astype(str)
    )
    donor_residues = (
        target_donors.groupby("entry_key", as_index=False)["donor_residue_key"]
        .nunique()
        .rename(columns={"donor_residue_key": "target_chain_protein_donor_residue_count"})
    )
    observations = observations.merge(donor_min, on="entry_key", how="left", validate="one_to_one")
    observations = observations.merge(donor_residues, on="entry_key", how="left", validate="one_to_one")
    observations["target_chain_protein_donor_residue_count"] = pd.to_numeric(
        observations["target_chain_protein_donor_residue_count"], errors="coerce"
    ).fillna(0).astype(int)
    tracker.set_total(5)
    final_observations = finalize_qc(observations, coverage)
    tracker.add("ok")
    tracker.flush()
    ranked = rank_holo_observations(add_site_ids(final_observations))
    ranked["qc_pass"] = ranked["qc_tier"].isin({"green", "amber"})
    sites = ranked[ranked["is_representative_holo"]].copy()
    qc_pass = sites[sites["qc_pass"]].copy()
    tracker.add("ok")
    tracker.flush()
    work = CFG.work_dir / "finalize"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    clustered = assign_nr30_clusters(qc_pass, work, mmseqs_threads)
    nr30 = clustered[
        clustered["uniprot_accession"].eq(clustered["nr30_cluster_id"])
    ].copy()
    if set(nr30.get("nr30_cluster_id", pd.Series(dtype=str))) != set(
        clustered.get("nr30_cluster_id", pd.Series(dtype=str))
    ):
        raise AssertionError("NR30 representative sequence missing")
    tracker.add("ok")
    tracker.flush()
    query_status = read_table(con, "ahoj_query_status")
    metal_summary, attrition = _build_summary_tables(
        metals,
        candidates,
        pairs,
        final_observations,
        sites,
        clustered,
        nr30,
        query_status,
    )
    _validate_final_tables(ranked, sites, clustered, nr30, metals, metal_summary)
    tracker.add("ok")
    tracker.flush()
    prefix = "smoke" if scope == "smoke" else "final"
    replace_table_df(con, f"{prefix}_site_observations", ranked)
    replace_table_df(con, f"{prefix}_canonical_sites", sites)
    replace_table_df(con, f"{prefix}_qc_pass", clustered)
    replace_table_df(con, f"{prefix}_nr30", nr30)
    replace_table_df(con, f"{prefix}_metal_summary", metal_summary)
    replace_table_df(con, f"{prefix}_attrition", attrition)
    if scope == "full":
        publish = work / "publish_v1"
        publish.mkdir(parents=True)
        published_qc = _publish_structures(clustered, publish)
        path_updates = published_qc.set_index("site_id")
        for frame in [ranked, sites, nr30]:
            for column in [
                "holo_full_pdb",
                "apo_full_pdb",
                "afdb_full_pdb",
                "holo_input_pdb",
                "apo_input_pdb",
                "afdb_input_pdb",
            ]:
                if column in frame:
                    frame[column] = frame.apply(
                        lambda row: path_updates.at[row["site_id"], column]
                        if row["site_id"] in path_updates.index
                        else row[column],
                        axis=1,
                    )
        clustered = published_qc
        atomic_dataframe_write(ranked, publish / "site_observations.parquet")
        atomic_dataframe_write(sites, publish / "all_canonical_sites.csv")
        atomic_dataframe_write(clustered, publish / "apometalbench_qc_pass.csv")
        atomic_dataframe_write(nr30, publish / "apometalbench_nr30.csv")
        atomic_dataframe_write(attrition, publish / "qc_attrition.csv")
        atomic_dataframe_write(metal_summary, publish / "metal_summary.csv")
        output_files = [
            "site_observations.parquet",
            "all_canonical_sites.csv",
            "apometalbench_qc_pass.csv",
            "apometalbench_nr30.csv",
            "qc_attrition.csv",
            "metal_summary.csv",
        ]
        manifest = {
            "dataset_name": "ApoMetalBench",
            "dataset_version": "v1",
            "generated_at": utc_now(),
            "pipeline_schema_version": SCHEMA_VERSION,
            "stage_versions": STAGE_VERSIONS,
            "mespeus_snapshot": CFG.mespeus_snapshot,
            "mespeus_sha256": CFG.mespeus_sha256,
            "metals": list(metals),
            "qc_pass_definition": "green and amber sites after hard structure, donor-residue, occupancy, mapping, and common-coverage filters; red sites excluded",
            "nr30_definition": "MMseqs2 30% identity, 60% coverage; all sites on representative sequences",
            "scientific_sanity_rules": {
                "minimum_target_chain_protein_donor_residues": CFG.min_direct_protein_donors,
                "occupancy_range_inclusive": [CFG.min_atom_occupancy, 1.0],
                "minimum_heavy_atom_donor_distance_angstrom": 1.0,
            },
            "csv_read_options": {
                "pandas_keep_default_na": False,
                "reason": "NA is the sodium element code and must not be parsed as a missing value",
            },
            "counts": {
                "observations": len(ranked),
                "canonical_sites": len(sites),
                "qc_pass_sites": len(clustered),
                "nr30_sites": len(nr30),
            },
            "files": {name: file_sha256(publish / name) for name in output_files},
        }
        atomic_json_write(manifest, publish / "dataset_manifest.json")
        _atomic_publish(publish)
    if work.exists():
        shutil.rmtree(work)
    tracker.add("ok")
    tracker.flush()


def show_status() -> None:
    if CFG.progress_path.exists():
        try:
            progress = json.loads(CFG.progress_path.read_text(encoding="utf-8"))
            print("CURRENT/LAST PROGRESS")
            print(json.dumps(progress, indent=2, ensure_ascii=False))
            pid = int(progress.get("pid", -1))
            if progress.get("status") == "running" and pid > 0:
                try:
                    os.kill(pid, 0)
                    print("DuckDB summary is deferred while the writer process is active.")
                    return
                except OSError:
                    pass
        except Exception as exc:
            print(f"Could not read progress.json: {exc}")
    if not CFG.db_path.exists():
        print("Pipeline database does not exist. Run a pipeline stage first.")
        return
    con = duckdb.connect(str(CFG.db_path), read_only=True)
    try:
        runs = con.execute(
            """
            SELECT stage, scope, status, expected_count, processed_count, ok_count,
                   excluded_count, failed_count, started_at, finished_at, message
            FROM stage_runs ORDER BY started_at DESC LIMIT 10
            """
        ).fetchdf()
        print("\nRECENT STAGE RUNS")
        print(runs.to_string(index=False))
        if table_exists(con, "stage_items"):
            failures = con.execute(
                """
                SELECT stage, status, count(*) AS count
                FROM stage_items
                WHERE status IN ('retryable_failed','unexpected_failed')
                GROUP BY stage, status ORDER BY stage, status
                """
            ).fetchdf()
            if not failures.empty:
                print("\nUNRESOLVED FAILURES")
                print(failures.to_string(index=False))
    finally:
        con.close()


def validate_args(args: argparse.Namespace) -> None:
    if getattr(args, "scope", None) == "full":
        if not getattr(args, "confirm_full_run", False):
            raise SystemExit("Full run rejected: add --confirm-full-run explicitly")
        if getattr(args, "limit_per_metal", None) is not None:
            raise SystemExit("--limit-per-metal is only valid for smoke scope")
    elif getattr(args, "scope", None) == "smoke":
        if getattr(args, "limit_per_metal", None) is None:
            args.limit_per_metal = 1
        if args.limit_per_metal < 1:
            raise SystemExit("Smoke scope requires --limit-per-metal >= 1")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ApoMetalBench staged and resumable dataset-building pipeline"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("status", help="Show live or most recent stage status")
    run = subparsers.add_parser("run", help="Run exactly one pipeline stage")
    run.add_argument("stage", choices=list(RUN_STAGES))
    run.add_argument("--scope", choices=["smoke", "full"], default="smoke")
    run.add_argument("--limit-per-metal", type=int)
    run.add_argument("--confirm-full-run", action="store_true")
    run.add_argument("--redo", choices=["none", "failed", "all"], default="none")
    run.add_argument("--workers", type=int)
    run.add_argument("--batch-size", type=int, default=200)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    ensure_dirs()
    if args.command == "status":
        show_status()
        return 0
    validate_args(args)
    defaults = {"candidates": 8, "assets": 16, "qc": 12, "coverage": 8, "finalize": 24}
    workers = args.workers or defaults[args.stage]
    limit = args.limit_per_metal if args.scope == "smoke" else 0
    with stage_session(args.stage, args.scope) as (con, tracker):
        if args.stage == "candidates":
            run_candidates(con, tracker, args.scope, limit, args.redo, workers, args.batch_size)
        elif args.stage == "assets":
            run_assets(con, tracker, args.scope, limit, args.redo, workers, args.batch_size)
        elif args.stage == "qc":
            run_qc(con, tracker, args.scope, limit, args.redo, workers, args.batch_size)
        elif args.stage == "coverage":
            run_coverage(con, tracker, args.scope, limit, args.redo, workers, args.batch_size)
        elif args.stage == "finalize":
            run_finalize(con, tracker, args.scope, limit, workers)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted; committed batches remain reusable.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        if os.getenv("APOMETAL_TRACEBACK", "0") == "1":
            traceback.print_exc()
        raise SystemExit(1)
