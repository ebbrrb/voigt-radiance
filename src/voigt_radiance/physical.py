"""Local HITRAN/HITEMP PAR to optical-depth features using bound research code.

No database download or OpenCL initialization is performed on import. HITRAN
line intensities already contain terrestrial isotope abundance: the default
natural-mixture path does not multiply abundance a second time. A caller may
provide explicit isotope fractions, in which case intensity is multiplied by
fraction / database abundance, with a complete mapping required.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
import time
import numpy as np

from .raw import compute_prepared, validate_features, line_halfwidths
from .resources import file_identity, array_identity
from .parsed import ParsedLineTable, _immutable_array
from ._vendor.physical.par_parser import _parse_par_record
from ._vendor.physical.linestrength import prepare_lines_for_both


@dataclass(frozen=True)
class PhysicalPreparation:
    features: np.ndarray
    metadata: dict
    line_ids: np.ndarray | None = None


class HAPIPartitionProvider:
    """Explicit HAPI TIPS version, isotopologue mass and natural abundance."""
    def __init__(self, module=None, *, tips_version=2021):
        self.module = importlib.import_module("hapi") if module is None else module
        self.tips_version = int(tips_version)
        if isinstance(tips_version, (bool, np.bool_)) or self.tips_version != tips_version:
            raise ValueError("TIPS version must be an explicit integer publication year")
        if self.tips_version not in (2011, 2017, 2021, 2025):
            raise ValueError("TIPS version must be an explicit supported publication year")
        self.cache = {}

    def values(self, molecule, isotope, temperature):
        key = (int(molecule), int(isotope), float(temperature))
        if key not in self.cache:
            try:
                q = self.module.partitionSum(key[0], key[1], [296., key[2]], version=self.tips_version)
            except Exception as error:
                raise RuntimeError(f"HAPI failed for explicitly requested TIPS-{self.tips_version}, molecule {key[0]}, isotope {key[1]}, T={key[2]} K: {error}. No TIPS version fallback was applied.") from error
            q = np.asarray(q, dtype=np.float64)
            mass = float(self.module.molecularMass(key[0], key[1]))
            abundance = float(self.module.abundance(key[0], key[1]))
            if q.shape != (2,) or not np.all(np.isfinite(q)) or np.any(q <= 0.) or not np.isfinite(mass) or mass <= 0. or not 0. < abundance <= 1.:
                raise ValueError("Partition sums, isotopologue mass and abundance must be finite and physically valid")
            self.cache[key] = (float(q[0]/q[1]), mass, abundance)
        return self.cache[key]

    def identity(self):
        location = getattr(self.module, "__file__", None)
        sources = set()
        for name in ("partitionSum", "molecularMass", "abundance"):
            function = getattr(self.module, name, None)
            implementation = inspect.getsourcefile(function) if inspect.isfunction(function) else None
            if implementation and Path(implementation).is_file():
                sources.add(str(Path(implementation).resolve()))
        return dict(provider="HAPI", version=str(getattr(self.module, "__version__", getattr(self.module, "HAPI_VERSION", "unknown"))),
                    tips_version=self.tips_version, module=str(location or "supplied module"),
                    source_identity=file_identity(location) if location and Path(location).is_file() else None,
                    callable_implementation_sources={path: file_identity(path) for path in sorted(sources)})


def _positive_scalar(value, name, *, zero=False):
    if isinstance(value, (bool, np.bool_)) or np.ndim(value) != 0:
        raise ValueError(f"{name} must be one real scalar")
    number = float(value)
    if not np.isfinite(number) or (number < 0. if zero else number <= 0.):
        raise ValueError(f"{name} must be finite and {'nonnegative' if zero else 'positive'}")
    return number


def prepare_par(path, *, molecule_id, temperature_k, pressure_atm, mole_fraction,
                path_length_cm, start, end, isotope_mode="all_sum", target_isotope=1,
                wing_mode="relative", wing_halfwidth_mult=50., wing_abs_cm=50.,
                partition_provider=None, tips_version=2021, isotope_fractions=None,
                chunk_records=4096):
    """Prepare a strict local PAR stream with pressure-shift-aware selection.

    Units: T [K], pressure [atm], mole fraction [mol/mol], L [cm], centers and
    both HWHMs [cm^-1], integrated optical-depth area [cm^-1]. Air + self Voigt
    only, using HAPI-compatible legacy CGS constants exactly as the current
    research path. No line mixing, continuum, weak-line cutoff or renormalized
    wings. Both population and evaluation use the requested support convention.
    This does not assert that a supplied local line source is complete/authentic.
    """
    begun = time.perf_counter()
    molecule = int(molecule_id)
    if isinstance(molecule_id, (bool, np.bool_)) or molecule != molecule_id or molecule <= 0:
        raise ValueError("molecule_id must be a positive HITRAN integer")
    temperature = _positive_scalar(temperature_k, "temperature_k")
    pressure = _positive_scalar(pressure_atm, "pressure_atm", zero=True)
    fraction = _positive_scalar(mole_fraction, "mole_fraction", zero=True)
    length = _positive_scalar(path_length_cm, "path_length_cm", zero=True)
    if fraction > 1.:
        raise ValueError("mole_fraction must be in [0,1]")
    if isotope_mode not in ("single", "all_sum"):
        raise ValueError("isotope_mode must be single or all_sum")
    isotope = int(target_isotope)
    if isinstance(target_isotope, (bool, np.bool_)) or isotope != target_isotope or isotope <= 0:
        raise ValueError("target_isotope must be a positive integer")
    if type(chunk_records) is not int or chunk_records < 1:
        raise ValueError("chunk_records must be a positive integer")
    if not np.isfinite(start) or not np.isfinite(end) or end <= start or start < 0:
        raise ValueError("PAR band must be finite, nonnegative and increasing")
    # Validate support before reading any source.
    line_halfwidths(np.empty((0, 4)), wing_mode, wing_halfwidth_mult, wing_abs_cm)
    source = Path(path).resolve()
    initial = source.stat()
    digest = hashlib.sha256()
    provider = HAPIPartitionProvider(tips_version=tips_version) if partition_provider is None else partition_provider
    if not callable(getattr(provider, "values", None)) or not callable(getattr(provider, "identity", None)):
        raise ValueError("partition_provider requires values() and identity()")
    fractions = None
    if isotope_fractions is not None:
        fractions = {}
        for key, value in isotope_fractions.items():
            iid = int(key)
            exact = (str(iid) == key) if isinstance(key, str) else (iid == key and not isinstance(key, (bool, np.bool_)))
            if not exact or iid <= 0 or iid in fractions:
                raise ValueError("isotope_fractions keys must be distinct positive integer isotope IDs")
            fractions[iid] = float(value)
        if not fractions or any(not np.isfinite(v) or not 0. <= v <= 1. for v in fractions.values()) or abs(sum(fractions.values())-1.) > 1.e-12:
            raise ValueError("isotope_fractions must be a complete normalized isotope distribution")
    cfg = SimpleNamespace(temperature_k=temperature, pressure_atm=pressure, x_gas=fraction,
        physics_semantics="hapi", isotope_mode=isotope_mode, target_iso=isotope,
        v_start=float(start), v_end=float(end), line_population_buffer_cm=float(wing_abs_cm),
        gaas_window_mode=wing_mode, pyref_window_mode=wing_mode,
        gaas_window_halfwidth_mult=float(wing_halfwidth_mult), pyref_window_halfwidth_mult=float(wing_halfwidth_mult),
        gaas_window_cm=float(wing_abs_cm), wing_eval=float(wing_abs_cm))
    prepared, selected_rows, blocks = [], [], []
    records = []
    rows_scanned = matching_rows = bytes_read = 0
    isotope_metadata = {}

    def flush():
        nonlocal matching_rows
        if not records:
            return
        parsed = {name: np.asarray([record[name] for _, record in records], dtype=np.int16 if name == "iso" else np.float64)
                  for name in ("iso", "vo", "s_ref_ht", "gamma_air", "gamma_self", "e_lower", "n_air", "pshift")}
        ids = [isotope] if isotope_mode == "single" else np.unique(parsed["iso"]).tolist()
        q, masses = {}, {}
        for iid in ids:
            ratio, mass, natural = provider.values(molecule, iid, temperature)
            if not np.all(np.isfinite([ratio, mass, natural])) or ratio <= 0. or mass <= 0. or not 0. < natural <= 1.:
                raise ValueError("Declared partition provider returned invalid isotope data")
            q[iid], masses[iid] = ratio, mass
            isotope_metadata[str(iid)] = dict(q296_over_qT=ratio, isotopologue_mass_u=mass, database_abundance=natural)
            if fractions is not None:
                if iid not in fractions:
                    raise ValueError(f"isotope_fractions missing isotope {iid}")
                parsed["s_ref_ht"][parsed["iso"] == iid] *= fractions[iid]/natural
        cfg.isotopologue_mass = masses[isotope] if isotope_mode == "single" else None
        cfg.isotopologue_mass_by_iso = masses
        try:
            lines = prepare_lines_for_both(parsed, cfg, q[isotope] if isotope_mode == "single" else q)
        except ValueError as error:
            if str(error).startswith("No lines with population/profile support overlapping"):
                blocks.append(dict(parsed_rows=len(records), selected_rows=0))
                records.clear()
                return
            raise
        features = np.column_stack([lines["s_t"] * pressure * fraction * length,
                                    lines["vo"], lines["fwhm_d"]/2., lines["fwhm_c"]/2.])
        prepared.append(validate_features(features))
        selected_rows.extend(records[int(index)][0] for index in lines["source_row_index"])
        blocks.append(dict(parsed_rows=len(records), selected_rows=int(features.shape[0])))
        records.clear()

    with source.open("rb") as stream:
        for raw in stream:
            digest.update(raw)
            bytes_read += len(raw)
            row = raw.rstrip(b"\r\n")
            if len(row) != 160:
                raise ValueError(f"PAR requires 160-byte records, row {rows_scanned}")
            parsed = _parse_par_record(row)
            mid = int(row[:2])
            if mid == molecule:
                records.append((rows_scanned, parsed))
                matching_rows += 1
                if len(records) == chunk_records:
                    flush()
            rows_scanned += 1
        flush()
    final = source.stat()
    if (initial.st_size, initial.st_mtime_ns) != (final.st_size, final.st_mtime_ns) or bytes_read != initial.st_size:
        raise RuntimeError("PAR source changed during physical preparation")
    features = np.concatenate(prepared) if prepared else np.empty((0, 4), dtype=np.float64)
    metadata = dict(schema=1, source=dict(path=str(source), bytes=bytes_read, sha256=digest.hexdigest()),
        rows_scanned=rows_scanned, matching_molecule_rows=matching_rows, selected_rows=int(features.shape[0]),
        selected_source_row_indices=selected_rows, blocks=blocks, molecule_id=molecule,
        temperature_k=temperature, pressure_atm=pressure, mole_fraction=fraction, path_length_cm=length,
        isotope_mode=isotope_mode, target_isotope=isotope, isotopes=isotope_metadata,
        partition=provider.identity(), physics_semantics="hapi", strength_constant_set="hapi_1.1.1.0_cgs",
        isotope_intensity_convention="database natural abundance already in S_ref; no second multiplication" if fractions is None else "S_ref times requested fraction/database abundance",
        isotope_fractions=fractions, units=dict(integratedArea="cm^-1 integrated optical depth", transWavenum="cm^-1", gammaD="cm^-1 Gaussian HWHM", gamma0="cm^-1 Lorentz HWHM"),
        pressure_shift="delta_air * P * (1-X), applied before support-aware selection",
        self_broadening_exponent="n_air fallback; standard PAR has no n_self", doppler_center="unshifted database center",
        support=dict(wing_mode=wing_mode, wing_halfwidth_mult=float(wing_halfwidth_mult), wing_abs_cm=float(wing_abs_cm)),
        scope="Local strict PAR, explicit TIPS/isotope, air+self LTE Voigt; no continuum, line mixing, intensity threshold, source authenticity or full-population qualification",
        preparation_wall_s=time.perf_counter()-begun)
    return PhysicalPreparation(features, metadata)


def compute_par(path, *, molecule_id, temperature_k, pressure_atm, mole_fraction,
                path_length_cm, start, end, step, backend="gpu-atomic", workers=1,
                cpu_pool=None, **preparation_options):
    """Complete local physical preparation through host optical-depth output."""
    begun = time.perf_counter()
    prepared = prepare_par(path, molecule_id=molecule_id, temperature_k=temperature_k,
        pressure_atm=pressure_atm, mole_fraction=mole_fraction, path_length_cm=path_length_cm,
        start=start, end=end, **preparation_options)
    wing = prepared.metadata["support"]
    result = compute_prepared(prepared.features, start=start, end=end, step=step, backend=backend,
                              workers=workers, cpu_pool=cpu_pool, **wing)
    result.metadata.update(physical_preparation=prepared.metadata,
        scope="Local PAR to prepared integrated optical-depth Voigt; explicit isotope/TIPS and physical state; no instrument, continuum or line mixing",
        physical_end_to_end_wall_s=time.perf_counter()-begun,
        physical_timing_scope="Local source open/read/hash/parse, isotope/TIPS, preparation, compute through completed host tau; excludes file output")
    return result


class BoundPartitionProvider:
    """An already loaded provider with an in-memory provenance snapshot.

    Binding can import HAPI and hash provider sources, so callers should do it
    before benchmark calls. ``values`` must operate in memory; custom providers
    remain responsible for honouring that contract. Binding preserves the
    supplied provider, including historical bundled providers, without changing
    its TIPS implementation or substituting a publication year.
    """
    def __init__(self, provider):
        if not callable(getattr(provider, "values", None)) or not callable(getattr(provider, "identity", None)):
            raise ValueError("partition_provider requires values() and identity()")
        self._provider = provider
        self._identity_json = json.dumps(provider.identity(), sort_keys=True, allow_nan=False)

    def values(self, molecule, isotope, temperature):
        return self._provider.values(molecule, isotope, temperature)

    def identity(self):
        return json.loads(self._identity_json)


def bind_partition_provider(partition_provider=None, *, tips_version=2021):
    """Complete provider import/source-identity IO before in-memory preparation."""
    if isinstance(partition_provider, BoundPartitionProvider):
        return partition_provider
    provider = HAPIPartitionProvider(tips_version=tips_version) if partition_provider is None else partition_provider
    return BoundPartitionProvider(provider)


def prepare_parsed(table, *, temperature_k, pressure_atm, mole_fraction,
                   path_length_cm, start, end, molecule_id=None,
                   isotope_mode="all_sum", target_isotope=1, wing_mode="relative",
                   wing_halfwidth_mult=50., wing_abs_cm=50., partition_provider=None,
                   tips_version=2021, isotope_fractions=None, chunk_records=4096):
    """Prepare an immutable ParsedLineTable using the original physical arithmetic.

    No PAR path is opened, parsed or rehashed. Provider binding/identity work is
    separately measured before ``physical_preparation_s``. Pass a provider from
    bind_partition_provider for an entirely in-memory physical call. Selection
    retains the existing conservative continuous-band support mask, including
    the requested end; it is not an exact actual-grid intersection or top-N.
    Original line IDs are returned as ``PhysicalPreparation.line_ids``.
    """
    public_start = time.perf_counter()
    if not isinstance(table, ParsedLineTable):
        raise TypeError("table must be a validated ParsedLineTable")
    binding_start = time.perf_counter()
    provider = bind_partition_provider(partition_provider, tips_version=tips_version)
    binding_s = time.perf_counter() - binding_start
    begun = time.perf_counter()
    molecule = table.molecule_id
    if molecule_id is not None and (isinstance(molecule_id, (bool, np.bool_)) or molecule_id != molecule):
        raise ValueError("molecule_id must match the ParsedLineTable")
    temperature = _positive_scalar(temperature_k, "temperature_k")
    pressure = _positive_scalar(pressure_atm, "pressure_atm", zero=True)
    fraction = _positive_scalar(mole_fraction, "mole_fraction", zero=True)
    length = _positive_scalar(path_length_cm, "path_length_cm", zero=True)
    if fraction > 1.:
        raise ValueError("mole_fraction must be in [0,1]")
    if isotope_mode not in ("single", "all_sum"):
        raise ValueError("isotope_mode must be single or all_sum")
    isotope = int(target_isotope)
    if isinstance(target_isotope, (bool, np.bool_)) or isotope != target_isotope or isotope <= 0:
        raise ValueError("target_isotope must be a positive integer")
    if type(chunk_records) is not int or chunk_records < 1:
        raise ValueError("chunk_records must be a positive integer")
    if not np.isfinite(start) or not np.isfinite(end) or end <= start or start < 0:
        raise ValueError("PAR band must be finite, nonnegative and increasing")
    line_halfwidths(np.empty((0, 4)), wing_mode, wing_halfwidth_mult, wing_abs_cm)
    fractions = None
    if isotope_fractions is not None:
        fractions = {}
        for key, value in isotope_fractions.items():
            iid = int(key)
            exact = (str(iid) == key) if isinstance(key, str) else (iid == key and not isinstance(key, (bool, np.bool_)))
            if not exact or iid <= 0 or iid in fractions:
                raise ValueError("isotope_fractions keys must be distinct positive integer isotope IDs")
            fractions[iid] = float(value)
        if not fractions or any(not np.isfinite(v) or not 0. <= v <= 1. for v in fractions.values()) or abs(sum(fractions.values()) - 1.) > 1.e-12:
            raise ValueError("isotope_fractions must be a complete normalized isotope distribution")
    cfg = SimpleNamespace(temperature_k=temperature, pressure_atm=pressure, x_gas=fraction,
        physics_semantics="hapi", isotope_mode=isotope_mode, target_iso=isotope,
        v_start=float(start), v_end=float(end), line_population_buffer_cm=float(wing_abs_cm),
        gaas_window_mode=wing_mode, pyref_window_mode=wing_mode,
        gaas_window_halfwidth_mult=float(wing_halfwidth_mult), pyref_window_halfwidth_mult=float(wing_halfwidth_mult),
        gaas_window_cm=float(wing_abs_cm), wing_eval=float(wing_abs_cm))
    prepared, selected_ids, blocks = [], [], []
    isotope_metadata = {}
    for first in range(0, len(table), chunk_records):
        stop = min(first + chunk_records, len(table))
        parsed = {name: values[first:stop] for name, values in table.columns.items()}
        # Never modify shared S_ref. Repeated states/fractions must start from
        # the same original natural-abundance intensities.
        if fractions is not None:
            parsed["s_ref_ht"] = parsed["s_ref_ht"].copy()
        ids = [isotope] if isotope_mode == "single" else np.unique(parsed["iso"]).tolist()
        q, masses = {}, {}
        for iid in ids:
            ratio, mass, natural = provider.values(molecule, iid, temperature)
            if not np.all(np.isfinite([ratio, mass, natural])) or ratio <= 0. or mass <= 0. or not 0. < natural <= 1.:
                raise ValueError("Declared partition provider returned invalid isotope data")
            q[iid], masses[iid] = ratio, mass
            isotope_metadata[str(iid)] = dict(q296_over_qT=float(ratio), isotopologue_mass_u=float(mass), database_abundance=float(natural))
            if fractions is not None:
                if iid not in fractions:
                    raise ValueError(f"isotope_fractions missing isotope {iid}")
                parsed["s_ref_ht"][parsed["iso"] == iid] *= fractions[iid] / natural
        cfg.isotopologue_mass = masses[isotope] if isotope_mode == "single" else None
        cfg.isotopologue_mass_by_iso = masses
        try:
            lines = prepare_lines_for_both(parsed, cfg, q[isotope] if isotope_mode == "single" else q)
        except ValueError as error:
            if str(error).startswith("No lines with population/profile support overlapping"):
                blocks.append(dict(parsed_rows=stop - first, selected_rows=0))
                continue
            raise
        features = np.column_stack([lines["s_t"] * pressure * fraction * length,
                                    lines["vo"], lines["fwhm_d"] / 2., lines["fwhm_c"] / 2.])
        prepared.append(validate_features(features))
        selected_ids.append(table.line_ids[first:stop][lines["source_row_index"]])
        blocks.append(dict(parsed_rows=stop - first, selected_rows=int(features.shape[0])))
    features = _immutable_array(np.concatenate(prepared) if prepared else np.empty((0, 4)), "<f8")
    line_ids = _immutable_array(np.concatenate(selected_ids) if selected_ids else np.empty(0, dtype=np.int64), "<i8")
    preparation_s = time.perf_counter() - begun
    audit_start = time.perf_counter()
    metadata = dict(schema=2, input_kind="immutable_parsed_memory", parsed_input=table.identity,
        source=table.provenance, matching_molecule_rows=len(table), selected_rows=int(features.shape[0]),
        selected_line_ids=array_identity(line_ids), line_id_contract="original zero-based source rows; never renumbered after selection",
        blocks=blocks, molecule_id=molecule, temperature_k=temperature, pressure_atm=pressure,
        mole_fraction=fraction, path_length_cm=length, isotope_mode=isotope_mode, target_isotope=isotope,
        isotopes=isotope_metadata, partition=provider.identity(), physics_semantics="hapi",
        strength_constant_set="hapi_1.1.1.0_cgs",
        isotope_intensity_convention="database natural abundance already in S_ref; no second multiplication" if fractions is None else "S_ref times requested fraction/database abundance",
        isotope_fractions=fractions, units=dict(integratedArea="cm^-1 integrated optical depth", transWavenum="cm^-1", gammaD="cm^-1 Gaussian HWHM", gamma0="cm^-1 Lorentz HWHM"),
        pressure_shift="delta_air * P * (1-X), applied before support-aware selection",
        self_broadening_exponent="n_air fallback; standard PAR has no n_self", doppler_center="unshifted database center",
        support=dict(wing_mode=wing_mode, wing_halfwidth_mult=float(wing_halfwidth_mult), wing_abs_cm=float(wing_abs_cm)),
        population_selection="legacy conservative continuous-band support overlap, including requested end; no intensity cutoff or top-N",
        scope="Parsed memory, explicit TIPS/isotope, air+self LTE Voigt; no continuum, line mixing, source authenticity or full-population qualification",
        physical_preparation_s=preparation_s, provider_binding_wall_s=binding_s,
        timing_scope="state validation, in-memory provider values, S(T)/width/shift, conservative selection, feature assembly; excludes provider binding and audit")
    metadata["physical_audit_wall_s"] = time.perf_counter() - audit_start
    metadata["preparation_wall_s"] = time.perf_counter() - public_start
    return PhysicalPreparation(features, metadata, line_ids)


def compute_parsed(table, *, temperature_k, pressure_atm, mole_fraction,
                   path_length_cm, start, end, step, backend="gpu-atomic", workers=1,
                   cpu_pool=None, **preparation_options):
    """Parsed memory to host tau with directly measured, IO-free t_e2e segments.

    ``t_e2e_s`` is the sum of this call's physical_preparation_s and raw
    t_compute_s; no independent-call subtraction is used. Public wall time also
    includes separately recorded provider binding and source/provenance audit.
    First-call eligibility and startup limitations come from compute_prepared.
    """
    begun = time.perf_counter()
    prepared = prepare_parsed(table, temperature_k=temperature_k, pressure_atm=pressure_atm,
        mole_fraction=mole_fraction, path_length_cm=path_length_cm, start=start, end=end,
        **preparation_options)
    result = compute_prepared(prepared.features, start=start, end=end, step=step,
        backend=backend, workers=workers, cpu_pool=cpu_pool, **prepared.metadata["support"])
    result.metadata.update(physical_preparation=prepared.metadata,
        scope="Parsed memory to host optical depth; conservative physical population; no instrument, continuum or line mixing",
        t_e2e_s=prepared.metadata["physical_preparation_s"] + result.metadata["t_compute_s"],
        physical_end_to_end_wall_s=time.perf_counter() - begun,
        physical_timing_scope="sum of directly measured physical_preparation_s and t_compute_s in this call; excludes file IO, provider binding, audits, t_startup_s and teardown")
    return result
