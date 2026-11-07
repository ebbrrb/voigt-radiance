import numpy as np

try:
    from .grid import canonical_wavenumber_grid
    from .windowing import effective_line_center_buffer_cm, resolve_gaas_window_config, resolve_pyref_window_config, window_halfwidths
except ImportError:  # ``spectral`` directory placed directly on sys.path.
    from core.grid import canonical_wavenumber_grid
    from core.windowing import effective_line_center_buffer_cm, resolve_gaas_window_config, resolve_pyref_window_config, window_halfwidths


HITRAN_TREF_K = 296.0
HITRAN_C2_CM_K = 1.4388028496642257
HAPI_ATM_IN_CGS_PRESSURE = 9.869233e-7
HAPI_BOLTZMANN_CGS = 1.380648813e-16
HAPI_ATOMIC_MASS_G = 1.66053873e-24
HAPI_LIGHT_SPEED_CM_S = 2.99792458e10

PHYSICS_SEMANTICS_ALIASES = {
    "legacy": "gaas_paper",
    "paper": "gaas_paper",
    "gaas": "gaas_paper",
    "hitran": "hapi",
    "hitran_hapi": "hapi",
}


def compute_grid(v_start: float, v_end: float, dv: float) -> np.ndarray:
    """Compatibility wrapper for the shared canonical GAAS grid."""

    return canonical_wavenumber_grid(v_start, v_end, dv)


def line_strength_qrat(s_ref_ht: np.ndarray, e_low: np.ndarray, t: float, vo: np.ndarray, q_ratio: float) -> np.ndarray:
    # Same temperature-dependent line strength model used in the MATLAB path.
    h = 6.626068e-34
    k = 1.3806504e-23
    c = 2.99792458e10
    t0 = 296.0

    s_ref = s_ref_ht * 7.33951932e21 / t0
    boltz = (1.0 - np.exp(-h * c * vo / (k * t))) / (1.0 - np.exp(-h * c * vo / (k * t0)))
    return s_ref * q_ratio * (t0 / t) * boltz * np.exp(-((h * c * e_low) / k) * (1.0 / t - 1.0 / t0))


def line_strength_hapi_qrat(
    s_ref_ht: np.ndarray,
    e_low: np.ndarray,
    t: float,
    unshifted_vo: np.ndarray,
    q_ratio: float | np.ndarray,
) -> np.ndarray:
    """HAPI-compatible intensity times number density per atmosphere.

    The returned value deliberately excludes pressure, absorber fraction and
    path length so it remains compatible with the existing downstream
    ``s_t * P * X * L`` interface.
    """

    temperature = float(t)
    if not np.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be finite and positive")
    nu = np.asarray(unshifted_vo, dtype=np.float64)
    lower_energy = np.asarray(e_low, dtype=np.float64)
    reference_strength = np.asarray(s_ref_ht, dtype=np.float64)
    partition_ratio = np.asarray(q_ratio, dtype=np.float64)
    number_density_per_atm = 1.0 / HAPI_ATM_IN_CGS_PRESSURE / (HAPI_BOLTZMANN_CGS * temperature)

    # At the HITRAN reference temperature both temperature-correction factors
    # are exactly one.  Keep the generic path for non-finite/zero line data and
    # unusual broadcast shapes so its historical NaN and broadcasting behavior
    # is unchanged outside the physical line-list contract.
    reference_shapes_match = (
        nu.shape == lower_energy.shape == reference_strength.shape
        and (partition_ratio.ndim == 0 or partition_ratio.shape == reference_strength.shape)
    )
    if (
        temperature == HITRAN_TREF_K
        and reference_shapes_match
        and np.all(np.isfinite(nu))
        and np.all(nu != 0.0)
        and np.all(np.isfinite(lower_energy))
    ):
        return (reference_strength * partition_ratio) * number_density_per_atm

    stimulated = (-np.expm1(-HITRAN_C2_CM_K * nu / temperature)) / (
        -np.expm1(-HITRAN_C2_CM_K * nu / HITRAN_TREF_K)
    )
    intensity = (
        reference_strength
        * partition_ratio
        * np.exp(-HITRAN_C2_CM_K * lower_energy * (1.0 / temperature - 1.0 / HITRAN_TREF_K))
        * stimulated
    )
    return intensity * number_density_per_atm


def _resolve_physics_semantics(cfg) -> str:
    mode = str(getattr(cfg, "physics_semantics", "gaas_paper")).strip().lower()
    mode = PHYSICS_SEMANTICS_ALIASES.get(mode, mode)
    if mode not in {"gaas_paper", "hapi"}:
        raise ValueError(f"Unsupported physics_semantics: {mode}")
    return mode


def _required_isotopologue_mass(cfg) -> float:
    mass = getattr(cfg, "isotopologue_mass", None)
    if mass is None:
        raise ValueError(
            "physics_semantics=hapi requires cfg.isotopologue_mass in unified atomic mass units; "
            "an average molecular weight is not an accuracy-safe substitute"
        )
    mass = float(mass)
    if not np.isfinite(mass) or mass <= 0.0:
        raise ValueError("cfg.isotopologue_mass must be finite and positive")
    return mass


def _resolve_isotope_mode(cfg) -> str:
    mode = str(getattr(cfg, "isotope_mode", "single")).strip().lower()
    if mode not in {"single", "all_sum"}:
        raise ValueError(f"Unsupported isotope_mode: {mode}")
    return mode


def _selected_isotopologue_values(
    selected: np.ndarray,
    values_by_iso,
    *,
    field_name: str,
) -> tuple[np.ndarray, dict[int, float]]:
    """Validate a mapping and return values for sorted selected isotope IDs.

    HITRAN line intensity temperature scaling and Doppler widths are
    isotopologue-specific.  Treating a mixed-isotope population with the
    target isotope's partition sum or mass creates a deterministic physics
    bias, so the all-isotopologue path requires a complete explicit mapping.
    The caller computes the line-to-isotope index once and reuses it for every
    isotopologue-dependent quantity.
    """

    if values_by_iso is None or not hasattr(values_by_iso, "items"):
        raise ValueError(
            f"HAPI all_sum requires cfg.{field_name} with one finite positive value "
            "for every selected isotopologue"
        )
    normalized: dict[int, float] = {}
    for key, value in values_by_iso.items():
        iso_id = int(key)
        number = float(value)
        if not np.isfinite(number) or number <= 0.0:
            raise ValueError(f"cfg.{field_name}[{iso_id}] must be finite and positive")
        normalized[iso_id] = number

    selected_array = np.asarray(selected)
    missing = [int(iso_id) for iso_id in selected_array if int(iso_id) not in normalized]
    if missing:
        raise ValueError(f"cfg.{field_name} is missing selected isotopologues: {missing}")
    selected_values = np.asarray(
        [normalized[int(iso_id)] for iso_id in selected_array],
        dtype=np.float64,
    )
    return selected_values, {
        int(iso_id): normalized[int(iso_id)] for iso_id in selected_array
    }


def _pressure_shift_scale(cfg, physics_semantics: str) -> float:
    """Return the multiplier that maps HITRAN ``delta_air`` to cm-1.

    Both supported physics paths apply the shift before deciding whether a
    line belongs to the requested population.  The legacy GAAS-paper path
    additionally applies its historical temperature exponent; HAPI does not.
    Keeping this calculation in one place prevents selection and preparation
    from drifting at a population boundary.
    """

    scale = float(cfg.pressure_atm) * (1.0 - float(cfg.x_gas))
    if physics_semantics == "gaas_paper":
        scale *= (HITRAN_TREF_K / float(cfg.temperature_k)) ** 1.1
    return float(scale)


def _pressure_shifted_line_centers(
    parsed: dict,
    cfg,
    physics_semantics: str,
) -> np.ndarray:
    unshifted = np.asarray(parsed["vo"], dtype=np.float64)
    delta_air = np.asarray(parsed["pshift"], dtype=np.float64)
    if delta_air.shape != unshifted.shape:
        raise ValueError("parsed vo/pshift arrays must have identical shapes")
    return unshifted + delta_air * _pressure_shift_scale(cfg, physics_semantics)


def population_halfwidths(parsed: dict, cfg, physics_semantics: str, shifted_centers: np.ndarray) -> np.ndarray:
    """Conservative population support for BOTH configured Voigt backends.

    The population buffer is a minimum, not permission to discard a line whose
    actual profile support reaches the output band. This does not enlarge any
    kernel's line window or certify omitted far wings.
    """
    temperature = float(cfg.temperature_k)
    pressure = float(cfg.pressure_atm)
    fraction = float(cfg.x_gas)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if not np.isfinite(pressure) or pressure < 0 or not np.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("pressure must be finite and nonnegative, and x_gas must be in [0, 1]")
    gaas = resolve_gaas_window_config(cfg)
    pyref = resolve_pyref_window_config(cfg)
    centers = np.asarray(shifted_centers, dtype=np.float64)
    radius = np.full(centers.shape, effective_line_center_buffer_cm(cfg), dtype=np.float64)
    if all(mode == "absolute" for mode, _, _ in (gaas, pyref)):
        return np.maximum(radius, max(gaas[2], pyref[2]))
    exponent = np.asarray(parsed["n_air"], dtype=np.float64)
    air = np.asarray(parsed["gamma_air"], dtype=np.float64) * (296.0 / temperature) ** exponent
    self_exponent = exponent if physics_semantics == "hapi" else 0.5
    own = np.asarray(parsed["gamma_self"], dtype=np.float64) * (296.0 / temperature) ** self_exponent
    gl = pressure * (fraction * own + (1.0 - fraction) * air)
    if physics_semantics == "hapi":
        if _resolve_isotope_mode(cfg) == "single":
            mass = _required_isotopologue_mass(cfg)
        else:
            ids, inverse = np.unique(np.asarray(parsed["iso"], dtype=np.int16), return_inverse=True)
            masses, _ = _selected_isotopologue_values(ids, getattr(cfg, "isotopologue_mass_by_iso", None), field_name="isotopologue_mass_by_iso")
            mass = masses[inverse]
        gd = np.sqrt(2.0 * HAPI_BOLTZMANN_CGS * temperature * np.log(2.0) /
                     (mass * HAPI_ATOMIC_MASS_G) / HAPI_LIGHT_SPEED_CM_S**2) * np.asarray(parsed["vo"], dtype=np.float64)
    else:
        gd = centers * 7.1623e-7 * np.sqrt(temperature / float(cfg.molecular_weight)) / 2.0
    widths = np.maximum(gd, gl)
    if not np.all(np.isfinite(widths)) or np.any(widths < 0):
        raise ValueError("Population line widths must be finite and nonnegative")
    for mode, mult, absolute in (gaas, pyref):
        radius = np.maximum(radius, window_halfwidths(widths, mode, mult, absolute))
    # Selection is conservative by one ULP; execution retains exact window rules.
    return np.nextafter(radius, np.inf)


def _build_line_selection_mask(
    parsed: dict,
    cfg,
    physics_semantics: str,
) -> tuple[np.ndarray, str, np.ndarray]:
    shifted_centers = _pressure_shifted_line_centers(parsed, cfg, physics_semantics)
    isotope_mode = _resolve_isotope_mode(cfg)
    eligible = np.ones(shifted_centers.shape, dtype=bool)
    if isotope_mode == "single":
        if "iso" not in parsed:
            raise KeyError("Parsed cache missing 'iso'. Rebuild cache with --force-rebuild-cache.")
        target_iso = int(getattr(cfg, "target_iso", 1))
        eligible &= np.asarray(parsed["iso"], dtype=np.int32) == target_iso

    selection = slice(None) if bool(np.all(eligible)) else eligible
    selected = {key: np.asarray(parsed[key])[selection]
                for key in ("vo", "iso", "n_air", "gamma_air", "gamma_self") if key in parsed}
    radius = population_halfwidths(selected, cfg, physics_semantics, shifted_centers[selection])
    mask = eligible.copy()
    mask[eligible] = ((shifted_centers[eligible] + radius >= float(cfg.v_start)) &
                      (shifted_centers[eligible] - radius <= float(cfg.v_end)))

    if not np.any(mask):
        target_iso = int(getattr(cfg, "target_iso", 1))
        raise ValueError(
            f"No lines with population/profile support overlapping [{cfg.v_start:g}, {cfg.v_end:g}] "
            f"with isotope_mode={isotope_mode}, target_iso={target_iso}."
        )
    return mask, isotope_mode, shifted_centers


def prepare_lines_for_both(parsed: dict, cfg, q_ratio: float | dict[int, float]) -> dict:
    # Shared pre-processing for both GAAS and Python reference paths.
    t0 = 296.0
    n_self = 0.5
    m_shift = 1.1

    physics_semantics = _resolve_physics_semantics(cfg)

    mask, isotope_mode, shifted_centers = _build_line_selection_mask(
        parsed,
        cfg,
        physics_semantics,
    )
    # Band-limited caches normally already contain exactly the requested line
    # population.  A full boolean mask needlessly copied every parsed column;
    # use a full slice (and therefore views) when every line is selected.
    selection = slice(None) if bool(np.all(mask)) else mask
    vo_ = parsed["vo"][selection]
    s_ref_ht = parsed["s_ref_ht"][selection]
    gamma_air = parsed["gamma_air"][selection]
    gamma_self = parsed["gamma_self"][selection]
    e_lower = parsed["e_lower"][selection]
    pshift = parsed["pshift"][selection]
    n_air = parsed["n_air"][selection]
    # This is the same final centre array used to build the population mask.
    # In particular, a line is never discarded on raw ``vo`` before its
    # pressure shift is applied.
    vo = shifted_centers[selection]
    if "iso" in parsed:
        iso = np.asarray(parsed["iso"][selection], dtype=np.int16)
    else:
        iso = np.full(vo_.shape, int(getattr(cfg, "target_iso", 1)), dtype=np.int16)
    selected_iso_ids = np.unique(iso).astype(np.int16)

    if physics_semantics == "gaas_paper":
        s_t = line_strength_qrat(s_ref_ht, e_lower, cfg.temperature_k, vo, q_ratio)
        gamma_self_t = gamma_self * (t0 / cfg.temperature_k) ** n_self
        gamma_air_t = gamma_air * (t0 / cfg.temperature_k) ** n_air
        fwhm_d = vo * 7.1623e-7 * np.sqrt(cfg.temperature_k / cfg.molecular_weight)
        n_self_default = np.full_like(vo, n_self, dtype=np.float64)
        m_shift_default = np.full_like(vo, m_shift, dtype=np.float64)
        isotopologue_mass_used = float(cfg.molecular_weight)
        strength_constant_set = "gaas_paper_legacy"
    else:
        if isotope_mode == "single":
            isotopologue_mass_used = _required_isotopologue_mass(cfg)
            mass_for_line = float(isotopologue_mass_used)
            q_ratio_for_line = float(q_ratio)
            q_ratio_by_iso = {int(getattr(cfg, "target_iso", 1)): float(q_ratio_for_line)}
            isotopologue_mass_by_iso = {
                int(getattr(cfg, "target_iso", 1)): float(isotopologue_mass_used)
            }
        else:
            # Compute the sorted isotope population and line mapping only once;
            # both partition ratios and Doppler coefficients reuse it.
            line_to_selected_iso = np.searchsorted(selected_iso_ids, iso)
            q_ratio_by_selected_iso, q_ratio_by_iso = _selected_isotopologue_values(
                selected_iso_ids,
                q_ratio,
                field_name="q_ratio_by_iso",
            )
            mass_by_selected_iso, isotopologue_mass_by_iso = _selected_isotopologue_values(
                selected_iso_ids,
                getattr(cfg, "isotopologue_mass_by_iso", None),
                field_name="isotopologue_mass_by_iso",
            )
            q_ratio_for_line = q_ratio_by_selected_iso[line_to_selected_iso]
            isotopologue_mass_used = float("nan")
        # HAPI applies the database air shift directly at the requested air
        # partial pressure; delta_air has no default temperature exponent.
        # HITRAN intensity and Doppler width use the unshifted line center.
        s_t = line_strength_hapi_qrat(
            s_ref_ht,
            e_lower,
            cfg.temperature_k,
            vo_,
            q_ratio_for_line,
        )
        # Standard .par records do not carry n_self. HAPI falls back to n_air.
        temperature = float(cfg.temperature_k)
        if temperature == HITRAN_TREF_K:
            # Preserve the old independent output arrays while skipping two
            # elementwise powers whose base is exactly one.
            gamma_self_t = np.asarray(gamma_self, dtype=np.float64).copy()
            gamma_air_t = np.asarray(gamma_air, dtype=np.float64).copy()
        else:
            temperature_power = (t0 / temperature) ** n_air
            gamma_self_t = gamma_self * temperature_power
            gamma_air_t = gamma_air * temperature_power

        doppler_prefactor = (
            2.0
            * HAPI_BOLTZMANN_CGS
            * temperature
            * np.log(2.0)
        )
        if isotope_mode == "single":
            gamma_d_hwhm = (
                np.sqrt(
                    doppler_prefactor
                    / (mass_for_line * HAPI_ATOMIC_MASS_G)
                    / (HAPI_LIGHT_SPEED_CM_S * HAPI_LIGHT_SPEED_CM_S)
                )
                * vo_
            )
        else:
            doppler_coefficient_by_iso = np.sqrt(
                doppler_prefactor
                / (mass_by_selected_iso * HAPI_ATOMIC_MASS_G)
                / (HAPI_LIGHT_SPEED_CM_S * HAPI_LIGHT_SPEED_CM_S)
            )
            gamma_d_hwhm = doppler_coefficient_by_iso[line_to_selected_iso] * vo_
        fwhm_d = 2.0 * gamma_d_hwhm
        n_self_default = np.asarray(n_air, dtype=np.float64).copy()
        m_shift_default = np.zeros_like(vo, dtype=np.float64)
        strength_constant_set = "hapi_1.1.1.0_cgs"

    fwhm_c = 2.0 * cfg.pressure_atm * (cfg.x_gas * gamma_self_t + (1.0 - cfg.x_gas) * gamma_air_t)

    return {
        "vo_ref": vo_,
        "source_row_index": np.flatnonzero(mask),
        "vo": vo,
        "s_t": s_t,
        "gamma_self_t": gamma_self_t,
        "gamma_air_t": gamma_air_t,
        "fwhm_d": fwhm_d,
        "fwhm_c": fwhm_c,
        # Keep raw/reference line parameters for author-style HTP parameter generation.
        "s_ref_ht": s_ref_ht,
        "e_lower": e_lower,
        "gamma_air_ref": gamma_air,
        "gamma_self_ref": gamma_self,
        "n_air_ref": n_air,
        "pshift_ref": pshift,
        "iso": iso,
        "isotope_mode": isotope_mode,
        "physics_semantics": physics_semantics,
        "isotopologue_mass_used": isotopologue_mass_used,
        "isotopologue_mass_by_iso": (
            isotopologue_mass_by_iso if physics_semantics == "hapi" else {}
        ),
        "q_ratio_by_iso": q_ratio_by_iso if physics_semantics == "hapi" else {},
        "strength_constant_set": strength_constant_set,
        "selected_iso_ids": selected_iso_ids,
        "n_self_ref_default": n_self_default,
        "m_shift_ref_default": m_shift_default,
    }
