from math import isfinite

def _parse_par_record(row: bytes) -> dict:
    """Validate the eight numeric/identity fields used by the current reader.

    This is a production parser, not the independent raw-record reference.
    Signed lower energies, temperature exponents and shifts remain permitted.
    """
    if len(row) < 67:
        raise ValueError("short_record")
    try:
        molecule = int(row[:2].decode("ascii"))
        isotope = _decode_hitran_local_isotopologue_code(molecule, row[2:3])
        if molecule <= 0:
            raise ValueError("nonpositive molecule")
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError("invalid_identity") from exc
    values = {"iso": isotope}
    for name, start, stop in (("vo", 3, 15), ("s_ref_ht", 15, 25),
            ("gamma_air", 35, 40), ("gamma_self", 40, 45),
            ("e_lower", 45, 55), ("n_air", 55, 59), ("pshift", 59, 67)):
        try:
            value = float(row[start:stop].decode("ascii"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError(f"invalid_{name}") from exc
        if not isfinite(value):
            raise ValueError(f"nonfinite_{name}")
        if name in {"vo", "s_ref_ht", "gamma_air", "gamma_self"} and value < 0:
            raise ValueError(f"negative_{name}")
        values[name] = value
    return values

def _decode_hitran_local_isotopologue_code(
    molecule_id: int, raw_code: bytes | str
) -> int:
    """Decode the one-character HITRAN/HITEMP local isotope field.

    CO2 uses ``0``, ``A`` and ``B`` for logical local isotope IDs 10, 11
    and 12.  Treating ``0`` as integer zero or silently dropping letters
    corrupts the line population and its partition-function mapping.
    """

    if isinstance(raw_code, bytes):
        try:
            code = raw_code.decode("ascii")
        except UnicodeDecodeError as exc:
            raise ValueError("HITRAN local isotope code must be ASCII") from exc
    else:
        code = str(raw_code)
    code = code.strip()
    if len(code) != 1:
        raise ValueError(f"invalid HITRAN local isotope code: {code!r}")
    if code in "123456789":
        return int(code)
    molecule = int(molecule_id)
    if molecule != 2:
        raise ValueError(
            "extended HITRAN local isotope codes are only registered here for "
            f"CO2 (molecule 2), got molecule={molecule}, code={code!r}"
        )
    if code == "0":
        return 10
    if "A" <= code <= "Z":
        return 11 + ord(code) - ord("A")
    raise ValueError(f"unknown HITRAN local isotope code: {code!r}")
