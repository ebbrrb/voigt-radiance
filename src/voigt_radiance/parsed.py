"""Owned, immutable PAR columns and bounded local-file ingestion.

Loading is deliberately separate from physical preparation and benchmark time.
This is a bounded in-memory interface, not a database-scale streaming runner.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from collections.abc import Mapping

import numpy as np

from ._vendor.physical.par_parser import _parse_par_record
from .resources import array_identity


PAR_FIELDS = ("iso", "vo", "s_ref_ht", "gamma_air", "gamma_self", "e_lower", "n_air", "pshift")
DEFAULT_MAX_RECORDS = 100_000
DEFAULT_MAX_BYTES = 32 * 1024 * 1024


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _immutable_array(value, dtype):
    # A read-only owning ndarray can have WRITEABLE re-enabled. A private bytes
    # owner prevents that, as well as aliasing the caller's original buffer.
    array = np.ascontiguousarray(value, dtype=dtype)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _json_snapshot(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


@dataclass(frozen=True, init=False)
class ParsedLineTable:
    """Validated one-molecule columns with stable, unique source row IDs.

    ``line_ids`` are zero-based original source rows, never post-filter indices.
    For programmatic inputs callers assign unique int64 IDs and describe their
    origin in provenance. Arrays and metadata are copied on construction; arrays
    cannot be made writable, and metadata access returns a defensive JSON copy.
    No sorting by strength or silent prefix selection is performed here.
    """
    molecule_id: int
    columns: Mapping
    line_ids: np.ndarray
    _provenance_json: str = field(repr=False)
    _identity_json: str = field(repr=False)

    def __init__(self, molecule_id, columns, line_ids, *, provenance=None):
        molecule = _integer(molecule_id, "molecule_id", 1)
        if not isinstance(columns, Mapping) or set(columns) != set(PAR_FIELDS):
            raise ValueError(f"columns must contain exactly {PAR_FIELDS}")
        raw_ids = np.asarray(line_ids)
        if raw_ids.ndim != 1 or raw_ids.dtype.kind not in "iu":
            raise ValueError("line_ids must be one-dimensional nonnegative int64 source row IDs")
        if np.any(raw_ids < 0) or np.any(raw_ids > np.iinfo(np.int64).max):
            raise ValueError("line_ids must fit nonnegative int64")
        if np.unique(raw_ids).size != raw_ids.size:
            raise ValueError("line_ids must be unique original source row IDs")
        owned = {}
        for name in PAR_FIELDS:
            raw = np.asarray(columns[name])
            if raw.ndim != 1 or raw.shape != raw_ids.shape or raw.dtype.kind not in "fiu":
                raise ValueError(f"{name} must be a real numeric vector with the line_ids shape")
            if not np.all(np.isfinite(raw)):
                raise ValueError(f"{name} must be finite")
            if name == "iso":
                if np.any(raw < 1) or np.any(raw > np.iinfo(np.int16).max) or np.any(raw != np.floor(raw)):
                    raise ValueError("iso must contain positive integer int16 isotope IDs")
            elif name in ("vo", "s_ref_ht", "gamma_air", "gamma_self") and np.any(raw < 0):
                raise ValueError(f"{name} must be nonnegative")
            with np.errstate(over="ignore"):
                owned[name] = _immutable_array(raw, "<i2" if name == "iso" else "<f8")
            if not np.all(np.isfinite(owned[name])):
                raise ValueError(f"{name} cannot be represented as finite float64")
        ids = _immutable_array(raw_ids, "<i8")
        provenance_json = _json_snapshot({} if provenance is None else provenance)
        identity = dict(molecule_id=molecule, line_ids=array_identity(ids),
                        columns={name: array_identity(owned[name]) for name in PAR_FIELDS},
                        provenance_sha256=hashlib.sha256(provenance_json.encode("utf-8")).hexdigest())
        object.__setattr__(self, "molecule_id", molecule)
        object.__setattr__(self, "columns", MappingProxyType(owned))
        object.__setattr__(self, "line_ids", ids)
        object.__setattr__(self, "_provenance_json", provenance_json)
        object.__setattr__(self, "_identity_json", _json_snapshot(identity))

    def __len__(self):
        return self.line_ids.size

    @property
    def provenance(self):
        return json.loads(self._provenance_json)

    @property
    def identity(self):
        return json.loads(self._identity_json)

    def select_line_ids(self, line_ids):
        """Select explicit original IDs in the requested order; reject missing IDs.

        This operation is outside physical timing. A future top-N experiment
        must calculate S(T), then pass its explicitly chosen IDs here.
        """
        chosen = np.asarray(line_ids)
        if chosen.ndim != 1 or chosen.dtype.kind not in "iu" or np.any(chosen < 0) or np.any(chosen > np.iinfo(np.int64).max):
            raise ValueError("selection requires one-dimensional nonnegative int64 line_ids")
        if np.unique(chosen).size != chosen.size:
            raise ValueError("selected line_ids must be unique")
        order = np.argsort(self.line_ids, kind="stable")
        positions = np.searchsorted(self.line_ids[order], chosen)
        if np.any(positions >= len(self)) or not np.array_equal(self.line_ids[order[positions]], chosen):
            raise ValueError("selected line_ids include IDs absent from this table")
        indices = order[positions]
        provenance = dict(parent_identity=self.identity, parent_provenance=self.provenance,
                          selection="explicit original line IDs; no automatic top-N or prefix")
        return ParsedLineTable(self.molecule_id, {name: self.columns[name][indices] for name in PAR_FIELDS},
                               self.line_ids[indices], provenance=provenance)


class PARBudgetExceeded(ValueError):
    """The requested complete source cannot be ingested within explicit limits."""
    def __init__(self, message, provenance):
        super().__init__(message)
        self.provenance = provenance


def load_parsed_par(path, *, molecule_id, first_row=0, record_bytes=None,
                    max_records=DEFAULT_MAX_RECORDS, max_bytes=DEFAULT_MAX_BYTES,
                    require_complete=True):
    """Read strict PAR records into owned memory without exceeding either budget.

    By default an unfinished source raises PARBudgetExceeded. Explicit
    ``require_complete=False`` permits a clearly labelled bounded fragment.
    ``first_row > 0`` requires a declared fixed stride (160/161/162 bytes); each
    frame is verified while reading. The digest covers only bytes actually read,
    never the unscanned database. All scanned records are parsed strictly before
    the molecule filter. No intensity or window filter is applied by this loader.
    """
    molecule = _integer(molecule_id, "molecule_id", 1)
    first_row = _integer(first_row, "first_row")
    max_records = _integer(max_records, "max_records", 1)
    max_bytes = _integer(max_bytes, "max_bytes", 1)
    if type(require_complete) is not bool:
        raise ValueError("require_complete must be bool")
    if record_bytes is not None:
        record_bytes = _integer(record_bytes, "record_bytes", 160)
        if record_bytes not in (160, 161, 162):
            raise ValueError("record_bytes must be 160, 161 (LF), or 162 (CRLF)")
    if first_row and record_bytes is None:
        raise ValueError("first_row requires an explicit verified fixed record_bytes stride")
    source = Path(path).resolve()
    initial = source.stat()
    first_byte = first_row * (record_bytes or 0)
    if first_byte > initial.st_size:
        raise ValueError("first_row lies beyond the source file")
    columns = {name: [] for name in PAR_FIELDS}
    line_ids = []
    scanned = bytes_read = 0
    digest = hashlib.sha256()
    stopped_by = "end_of_file"
    with source.open("rb", buffering=0) as stream:
        stream.seek(first_byte)
        while first_byte + bytes_read < initial.st_size:
            if scanned >= max_records:
                stopped_by = "max_records"
                break
            remaining = max_bytes - bytes_read
            # Fail closed before reading or accumulating a partial record.
            required = record_bytes or min(162, initial.st_size - first_byte - bytes_read)
            if remaining < required:
                stopped_by = "max_bytes"
                break
            raw = stream.read(record_bytes) if record_bytes else stream.readline(min(163, remaining))
            if not raw:
                raise RuntimeError("PAR source ended before its initial stat size")
            digest.update(raw)
            bytes_read += len(raw)
            expected_ending = {160: b"", 161: b"\n", 162: b"\r\n"}.get(record_bytes)
            if record_bytes is not None and (len(raw) != record_bytes or raw[160:] != expected_ending):
                raise ValueError(f"PAR fixed stride/line ending mismatch at source row {first_row + scanned}")
            row = raw.removesuffix(b"\n").removesuffix(b"\r")
            if len(row) != 160:
                raise ValueError(f"PAR requires 160-byte records, source row {first_row + scanned}")
            try:
                row.decode("ascii")
                parsed = _parse_par_record(row)
            except (ValueError, UnicodeDecodeError) as error:
                raise ValueError(f"Invalid PAR source row {first_row + scanned}: {error}") from error
            if int(row[:2]) == molecule:
                line_ids.append(first_row + scanned)
                for name in PAR_FIELDS:
                    columns[name].append(parsed[name])
            scanned += 1
    final = source.stat()
    if (initial.st_size, initial.st_mtime_ns, initial.st_ino) != (final.st_size, final.st_mtime_ns, final.st_ino):
        raise RuntimeError("PAR source changed during bounded ingestion")
    reached_eof = first_byte + bytes_read == initial.st_size
    complete_source = first_byte == 0 and reached_eof
    provenance = dict(schema=1, source_path=str(source), source_stat=dict(bytes=initial.st_size, mtime_ns=initial.st_mtime_ns),
        source_integrity="stat stability plus SHA-256 of read range only; no database authenticity claim",
        full_source_sha256=digest.hexdigest() if complete_source else None,
        read_range=dict(first_row=first_row, stop_row_exclusive=first_row + scanned,
                        first_byte=first_byte, stop_byte_exclusive=first_byte + bytes_read,
                        bytes_read=bytes_read, sha256=digest.hexdigest(), record_bytes=record_bytes),
        rows_scanned=scanned, matching_molecule_rows=len(line_ids), reached_eof=reached_eof,
        complete_source_file=complete_source, stopped_by="end_of_file" if reached_eof else stopped_by,
        limits=dict(max_records=max_records, max_bytes=max_bytes),
        selection="all matching molecules within explicitly read range; no top-N or full-window completeness claim")
    if require_complete and not complete_source:
        raise PARBudgetExceeded("Complete PAR ingestion not achieved within the declared range/budgets", provenance)
    arrays = {name: np.asarray(columns[name], dtype=np.int16 if name == "iso" else np.float64) for name in PAR_FIELDS}
    return ParsedLineTable(molecule, arrays, np.asarray(line_ids, dtype=np.int64), provenance=provenance)
