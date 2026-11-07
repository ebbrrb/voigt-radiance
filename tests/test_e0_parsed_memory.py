"""CPU-only synthetic PAR checks; no local scientific input is read."""
import hashlib
from pathlib import Path

import numpy as np
import pytest

from voigt_radiance import (ParsedLineTable, load_parsed_par, PARBudgetExceeded,
    prepare_par, prepare_parsed, compute_parsed, bind_partition_provider)
from voigt_radiance import physical, raw


class SyntheticProvider:
    def __init__(self):
        self.identity_calls = 0

    def values(self, molecule, isotope, temperature):
        return 296. / temperature, {1: 43.98983, 2: 44.99318}[isotope], {1: .99, 2: .01}[isotope]

    def identity(self):
        self.identity_calls += 1
        return {"provider": "synthetic analytic provider; not experimental TIPS", "tips_version": None}


def synthetic_record(center, *, isotope=1, molecule=2, intensity=1.e-20, shift=0.):
    line = (f"{molecule:2d}{isotope}{center:12.6f}{intensity:10.3E}{1.:10.3E}"
            f"{.07:5.3f}{.09:5.3f}{100.:10.4f}{.7:4.2f}{shift:8.5f}")
    return (line.ljust(160) + "\n").encode("ascii")


def state(**overrides):
    values = dict(temperature_k=900., pressure_atm=1., mole_fraction=.03, path_length_cm=10.,
                  start=2099., end=2101., wing_mode="absolute", wing_abs_cm=.1)
    values.update(overrides)
    return values


def sample(tmp_path):
    path = tmp_path / "synthetic_only.par"
    path.write_bytes(synthetic_record(2000.) + synthetic_record(2100., isotope=1) +
                     synthetic_record(2100., isotope=2) + synthetic_record(2101.15, shift=-.1))
    return path, load_parsed_par(path, molecule_id=2)


@pytest.mark.parametrize("temperature", [296., 900., 1500.])
@pytest.mark.parametrize("mode", ["absolute", "relative", "hybrid"])
def test_synthetic_legacy_and_memory_arithmetic_exact_parity(tmp_path, temperature, mode):
    path, table = sample(tmp_path)
    options = state(temperature_k=temperature, wing_mode=mode, chunk_records=2,
                    partition_provider=SyntheticProvider())
    old = prepare_par(path, molecule_id=2, **options)
    new = prepare_parsed(table, **options)
    np.testing.assert_array_equal(old.features, new.features)
    np.testing.assert_array_equal(old.metadata["selected_source_row_indices"], new.line_ids)
    for key in ("partition", "physics_semantics", "isotopes", "pressure_shift", "doppler_center", "isotope_intensity_convention"):
        assert old.metadata[key] == new.metadata[key]


def test_repeated_states_and_fractions_do_not_mutate_parsed_input(tmp_path):
    path, table = sample(tmp_path)
    before = {name: values.copy() for name, values in table.columns.items()}
    provider = bind_partition_provider(SyntheticProvider())
    initial = prepare_parsed(table, **state(partition_provider=provider))
    for temperature in (900., 296., 1500., 900.):
        custom = dict(partition_provider=provider, isotope_fractions={1: .5, 2: .5}, temperature_k=temperature)
        new = prepare_parsed(table, **state(**custom))
        old = prepare_par(path, molecule_id=2, **state(**custom))
        np.testing.assert_array_equal(new.features, old.features)
    again = prepare_parsed(table, **state(partition_provider=provider))
    np.testing.assert_array_equal(initial.features, again.features)
    for name, values in before.items():
        np.testing.assert_array_equal(table.columns[name], values)


def test_owned_arrays_metadata_and_original_ids(tmp_path):
    _, original = sample(tmp_path)
    columns = {name: values.copy() for name, values in original.columns.items()}
    ids = np.array([10, 200, 350, 900])
    provenance = {"nested": {"declared": "synthetic"}}
    table = ParsedLineTable(2, columns, ids, provenance=provenance)
    columns["vo"][:] = 0
    ids[:] = 0
    provenance["nested"]["declared"] = "modified"
    assert table.columns["vo"][1] == 2100.
    assert table.provenance["nested"]["declared"] == "synthetic"
    table.provenance["nested"]["declared"] = "also modified"
    assert table.provenance["nested"]["declared"] == "synthetic"
    for array in (*table.columns.values(), table.line_ids):
        with pytest.raises(ValueError):
            array.setflags(write=True)
    chosen = table.select_line_ids(np.array([900, 200]))
    np.testing.assert_array_equal(chosen.line_ids, [900, 200])
    prepared = prepare_parsed(chosen, **state(partition_provider=SyntheticProvider()))
    np.testing.assert_array_equal(prepared.line_ids, [900, 200])
    for array in (prepared.features, prepared.line_ids):
        with pytest.raises(ValueError):
            array.setflags(write=True)
    for invalid in (np.array([999]), np.array([200, 200]), np.array([-1]), np.array([.5])):
        with pytest.raises(ValueError):
            table.select_line_ids(invalid)


@pytest.mark.parametrize("field,value", [("iso", 1.5), ("iso", 0), ("vo", -1),
    ("s_ref_ht", -1), ("gamma_air", -1), ("gamma_self", -1), ("pshift", np.inf), ("n_air", np.nan)])
def test_array_field_validation(tmp_path, field, value):
    _, table = sample(tmp_path)
    columns = {name: values.astype(float).copy() for name, values in table.columns.items()}
    columns[field][0] = value
    with pytest.raises(ValueError):
        ParsedLineTable(2, columns, table.line_ids)


def test_bad_shapes_ids_and_missing_fields(tmp_path):
    _, table = sample(tmp_path)
    for ids in (np.array([0, 1, 1, 3]), np.array([-1, 1, 2, 3]), np.arange(4.)+.5,
                np.array([0, 1, 2, 2**63], dtype=np.uint64)):
        with pytest.raises(ValueError):
            ParsedLineTable(2, table.columns, ids)
    columns = dict(table.columns)
    columns["vo"] = np.zeros((4, 1))
    with pytest.raises(ValueError):
        ParsedLineTable(2, columns, table.line_ids)
    del columns["vo"]
    with pytest.raises(ValueError):
        ParsedLineTable(2, columns, table.line_ids)


def test_bounded_fragment_preserves_byte_range_digest_and_source_ids(tmp_path):
    path, _ = sample(tmp_path)
    table = load_parsed_par(path, molecule_id=2, first_row=1, record_bytes=161,
                            max_records=2, max_bytes=322, require_complete=False)
    np.testing.assert_array_equal(table.line_ids, [1, 2])
    data = path.read_bytes()[161:483]
    source = table.provenance
    assert source["read_range"] == dict(first_row=1, stop_row_exclusive=3, first_byte=161,
        stop_byte_exclusive=483, bytes_read=322, sha256=hashlib.sha256(data).hexdigest(), record_bytes=161)
    assert source["full_source_sha256"] is None and source["complete_source_file"] is False
    with pytest.raises(PARBudgetExceeded) as exc:
        load_parsed_par(path, molecule_id=2, record_bytes=161, max_records=2, max_bytes=322)
    assert exc.value.provenance["read_range"]["bytes_read"] == 322
    limited = load_parsed_par(path, molecule_id=2, record_bytes=161, max_records=4,
                              max_bytes=160, require_complete=False)
    assert len(limited) == 0 and limited.provenance["read_range"]["bytes_read"] == 0


def test_strict_parser_and_scan_budget_before_filter(tmp_path):
    path = tmp_path / "synthetic_mixed.par"
    data = synthetic_record(2100., molecule=6) + synthetic_record(2100., molecule=2)
    path.write_bytes(data)
    table = load_parsed_par(path, molecule_id=2, record_bytes=161, max_records=1, require_complete=False)
    assert len(table) == 0 and table.provenance["rows_scanned"] == 1
    with pytest.raises(ValueError, match="requires an explicit"):
        load_parsed_par(path, molecule_id=2, first_row=1)
    with pytest.raises(ValueError, match="stride/line ending"):
        load_parsed_par(path, molecule_id=2, record_bytes=162)
    path.write_bytes(b"short\n")
    with pytest.raises(ValueError, match="160-byte"):
        load_parsed_par(path, molecule_id=2)


def test_single_isotope_zero_path_and_empty_memory_parity(tmp_path):
    path, table = sample(tmp_path)
    opts = state(partition_provider=SyntheticProvider(), isotope_mode="single", path_length_cm=0.)
    new = prepare_parsed(table, **opts)
    old = prepare_par(path, molecule_id=2, **opts)
    np.testing.assert_array_equal(new.features, old.features)
    empty = ParsedLineTable(2, {name: values[:0] for name, values in table.columns.items()}, np.empty(0, dtype=np.int64))
    result = prepare_parsed(empty, **opts)
    assert result.features.shape == (0, 4) and result.line_ids.size == 0


def test_prebound_preparation_and_compute_do_not_open_input_or_provider(tmp_path, monkeypatch):
    _, table = sample(tmp_path)
    provider = SyntheticProvider()
    bound = bind_partition_provider(provider)
    assert provider.identity_calls == 1
    prebound_sources = raw.source_identity()
    def forbid(*args, **kwargs):
        raise AssertionError(f"Unexpected source/provider IO inside memory preparation: {args}")
    # raw source_identity is a documented, separate audit. Replace only that
    # audit to prove the physical memory path itself requires no filesystem IO.
    with monkeypatch.context() as guarded:
        guarded.setattr(raw, "source_identity", lambda: prebound_sources)
        guarded.setattr(Path, "open", forbid)
        guarded.setattr(Path, "stat", forbid)
        guarded.setattr(physical, "file_identity", forbid)
        guarded.setattr(provider, "identity", forbid)
        prepared = prepare_parsed(table, **state(partition_provider=bound))
        result = compute_parsed(table, step=.01, backend="cpu", **state(partition_provider=bound))
    assert result.metadata["physical_preparation"]["selected_line_ids"] == prepared.metadata["selected_line_ids"]
    assert result.metadata["t_e2e_s"] == result.metadata["t_compute_s"] + result.metadata["physical_preparation"]["physical_preparation_s"]
    assert result.metadata["physical_end_to_end_wall_s"] >= result.metadata["t_e2e_s"] >= 0
    assert np.isfinite(result.values).all() and np.max(result.values) > 0
