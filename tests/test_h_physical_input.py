"""Physical-input contracts; independent state formula and research parity."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
from voigt_radiance.physical import prepare_par, HAPIPartitionProvider


class DeclaredProvider:
    def values(self, molecule, isotope, temperature):
        return (296./temperature, {1: 27.994915, 2: 28.99827}[isotope], {1: .99, 2: .01}[isotope])

    def identity(self):
        return {"provider": "test declared analytic Q proportional to T", "tips_version": None}


def test_provider_identity_binds_callable_implementation_not_only_importer():
    import hashlib
    module = SimpleNamespace(__file__=str(Path(__file__).resolve()), HAPI_VERSION="test",
        partitionSum=lambda *args, **kwargs: [1., 1.], molecularMass=lambda *args: 28., abundance=lambda *args: 1.)
    identity = HAPIPartitionProvider(module=module).identity()
    path = str(Path(__file__).resolve())
    assert identity["callable_implementation_sources"][path]["sha256"] == hashlib.sha256(Path(path).read_bytes()).hexdigest()
    for version in (True, 2021.5):
        with pytest.raises(ValueError, match="integer publication year"):
            HAPIPartitionProvider(module=module, tips_version=version)


def record(center, *, isotope=1, molecule=5, intensity=1.e-20, shift=0.):
    text = (f"{molecule:2d}{isotope}{center:12.6f}{intensity:10.3E}{1.:10.3E}"
            f"{.07:5.3f}{.09:5.3f}{100.:10.4f}{.7:4.2f}{shift:8.5f}")
    return (text.ljust(160)+"\n").encode("ascii")


def options(**extra):
    return dict(molecule_id=5, temperature_k=900., pressure_atm=1., mole_fraction=.03,
                path_length_cm=10., start=2099., end=2101., wing_mode="absolute", wing_abs_cm=.1,
                partition_provider=DeclaredProvider(), **extra)




def test_natural_abundance_not_double_counted_and_custom_fraction(tmp_path):
    path = tmp_path / "mixture.par"
    path.write_bytes(record(2100., isotope=1)+record(2100., isotope=2))
    normal = prepare_par(path, **options())
    custom = prepare_par(path, isotope_fractions={1: .5, 2: .5}, **options())
    np.testing.assert_allclose(custom.features[:, 0]/normal.features[:, 0], [.5/.99, .5/.01], rtol=2.e-15)
    with pytest.raises(ValueError, match="missing"):
        prepare_par(path, isotope_fractions={1: 1.}, **options())
    for mapping in ({1.5: 1.}, {True: 1.}, {"1": .5, 1: .5}):
        with pytest.raises(ValueError, match="distinct positive integer"):
            prepare_par(path, isotope_fractions=mapping, **options())
    with pytest.raises(ValueError, match="target_isotope"):
        prepare_par(path, target_isotope=True, **options())


def test_zero_path_empty_population_and_single_isotope(tmp_path):
    path = tmp_path / "zero.par"
    path.write_bytes(record(2100., isotope=1)+record(2100., isotope=2))
    arguments = options()
    arguments["path_length_cm"] = 0.
    result = prepare_par(path, isotope_mode="single", **arguments)
    assert result.features.shape == (1, 4) and result.features[0, 0] == 0.
    path.write_bytes(record(5000.))
    empty = prepare_par(path, **options())
    assert empty.features.shape == (0, 4)


def test_strict_parse_and_state_validation(tmp_path):
    path = tmp_path / "bad.par"
    path.write_bytes(b"short\n")
    with pytest.raises(ValueError, match="160-byte"):
        prepare_par(path, **options())
    path.write_bytes(record(2100.))
    for name, value in [("mole_fraction", 1.1), ("pressure_atm", -1.), ("temperature_k", 0.), ("path_length_cm", np.nan)]:
        arguments = options()
        arguments[name] = value
        with pytest.raises(ValueError):
            prepare_par(path, **arguments)


def test_provider_requires_explicit_tips_and_valid_mass():
    class Module:
        __version__ = "declared"
        def partitionSum(self, m, i, temperatures, *, version):
            assert version == 2021
            return [296., 900.]
        def molecularMass(self, m, i):
            return 27.994915
        def abundance(self, m, i):
            return .99
    provider = HAPIPartitionProvider(Module())
    assert provider.values(5, 1, 900.) == (296./900., 27.994915, .99)
    assert provider.identity()["tips_version"] == 2021
    class OldModule(Module):
        def partitionSum(self, *args, **kwargs):
            raise Exception("only TIPS 2011/2017 available")
    with pytest.raises(RuntimeError, match="No TIPS version fallback"):
        HAPIPartitionProvider(OldModule()).values(5, 1, 900.)
