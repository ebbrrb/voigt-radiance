import numpy as np


WINDOW_MODE_ALIASES = {
    "gaas_like": "relative",
}


def normalize_window_mode(mode: str | None, default: str) -> str:
    text = default if mode is None else str(mode).strip().lower()
    text = WINDOW_MODE_ALIASES.get(text, text)
    if text not in {"relative", "absolute", "hybrid"}:
        raise ValueError(f"Unsupported window mode: {text}")
    return text


def validate_window_config(mode: str, halfwidth_mult: float, abs_cm: float) -> None:
    if mode in {"relative", "hybrid"} and halfwidth_mult <= 0.0:
        raise ValueError("halfwidth multiplier must be > 0 for relative/hybrid window modes.")
    if mode in {"absolute", "hybrid"} and abs_cm <= 0.0:
        raise ValueError("absolute window must be > 0 cm^-1 for absolute/hybrid window modes.")


def resolve_gaas_window_config(cfg) -> tuple[str, float, float]:
    mode = normalize_window_mode(getattr(cfg, "gaas_window_mode", "relative"), "relative")
    halfwidth_mult = float(getattr(cfg, "gaas_window_halfwidth_mult", 50.0))
    abs_cm = float(getattr(cfg, "gaas_window_cm", 50.0))
    validate_window_config(mode, halfwidth_mult, abs_cm)
    return mode, halfwidth_mult, abs_cm


def resolve_pyref_window_config(cfg) -> tuple[str, float, float]:
    mode = normalize_window_mode(getattr(cfg, "pyref_window_mode", "absolute"), "absolute")
    halfwidth_mult = float(getattr(cfg, "pyref_window_halfwidth_mult", 50.0))
    abs_cm = float(getattr(cfg, "wing_eval", 50.0))
    validate_window_config(mode, halfwidth_mult, abs_cm)
    return mode, halfwidth_mult, abs_cm


def window_halfwidths(
    relative_halfwidth: np.ndarray,
    mode: str,
    halfwidth_mult: float,
    abs_cm: float,
    line_halfwidth_cm: np.ndarray | None = None,
) -> np.ndarray:
    rel = float(halfwidth_mult) * np.asarray(relative_halfwidth, dtype=np.float64)
    if line_halfwidth_cm is not None:
        line = np.asarray(line_halfwidth_cm, dtype=np.float64)
        if line.shape != rel.shape:
            raise ValueError("line_halfwidth_cm must have the same shape as relative_halfwidth.")
        if np.any(line <= 0.0):
            raise ValueError("line_halfwidth_cm values must be > 0.")
        return line
    if mode == "relative":
        return rel
    if mode == "absolute":
        return np.full_like(rel, float(abs_cm), dtype=np.float64)
    if mode == "hybrid":
        return np.maximum(rel, float(abs_cm))
    raise ValueError(f"Unsupported window mode: {mode}")


def effective_line_center_buffer_cm(cfg) -> float:
    # Minimum population padding only. It is not an upper bound on relative
    # wings or pressure shifts; production loading and preparation additionally
    # account for actual support via core.population / core.linestrength.
    explicit_buffer = getattr(cfg, "line_population_buffer_cm", None)
    if explicit_buffer is not None:
        explicit_buffer = float(explicit_buffer)
        if not np.isfinite(explicit_buffer) or explicit_buffer <= 0.0:
            raise ValueError("line_population_buffer_cm must be finite and > 0 when provided.")
        return explicit_buffer

    buffer_cm = 4.0

    gaas_mode, _gaas_mult, gaas_abs_cm = resolve_gaas_window_config(cfg)
    pyref_mode, _pyref_mult, pyref_abs_cm = resolve_pyref_window_config(cfg)

    if gaas_mode in {"relative", "hybrid"} or pyref_mode in {"relative", "hybrid"}:
        buffer_cm = max(buffer_cm, 50.0)
    if gaas_mode in {"absolute", "hybrid"}:
        buffer_cm = max(buffer_cm, gaas_abs_cm)
    if pyref_mode in {"absolute", "hybrid"}:
        buffer_cm = max(buffer_cm, pyref_abs_cm)

    return float(buffer_cm)


def describe_window(mode: str, halfwidth_mult: float, abs_cm: float) -> str:
    if mode == "relative":
        return f"mode=relative, halfwidth_mult={halfwidth_mult:g}"
    if mode == "absolute":
        return f"mode=absolute, abs_cm={abs_cm:g}"
    return f"mode=hybrid, halfwidth_mult={halfwidth_mult:g}, abs_cm={abs_cm:g}"


def resolve_certified_truncation_policy(cfg):
    """Return the optional certified-tail policy carried by a config object.

    Certified truncation is deliberately orthogonal to the legacy
    relative/absolute/hybrid modes.  Those modes provide a minimum execution
    window; the certificate may expand individual lines beyond it.  Keeping
    the switch separate also prevents a historical ``50 HWHM`` result from
    being silently relabelled as accuracy bounded.
    """

    enabled = bool(
        getattr(
            cfg,
            "gaas_certified_truncation",
            getattr(cfg, "certified_truncation_enabled", False),
        )
    )
    if not enabled:
        return None
    try:
        from .certified_truncation import CertifiedTruncationPolicy
    except ImportError:  # ``spectral`` directory placed directly on sys.path.
        from core.certified_truncation import CertifiedTruncationPolicy

    max_halfwidth = getattr(cfg, "gaas_certified_max_halfwidth_cm", None)
    return CertifiedTruncationPolicy(
        abs_tolerance=float(getattr(cfg, "gaas_certified_abs_tolerance", 1.0e-10)),
        rel_tolerance=float(getattr(cfg, "gaas_certified_rel_tolerance", 0.0)),
        min_halfwidth_mult=float(getattr(cfg, "gaas_certified_min_halfwidth_mult", 0.0)),
        min_abs_halfwidth_cm=float(getattr(cfg, "gaas_certified_min_abs_halfwidth_cm", 0.0)),
        safety_factor=float(getattr(cfg, "gaas_certified_safety_factor", 1.05)),
        expansion_factor=float(getattr(cfg, "gaas_certified_expansion_factor", 2.0)),
        max_expansions=int(getattr(cfg, "gaas_certified_max_expansions", 48)),
        max_halfwidth_cm=None if max_halfwidth is None else float(max_halfwidth),
        fallback=str(getattr(cfg, "gaas_certified_fallback", "full_grid")),
    )


def build_certified_window_plan(
    cfg,
    area: np.ndarray,
    center_cm: np.ndarray,
    gamma_d_hwhm_cm: np.ndarray,
    gamma_l_hwhm_cm: np.ndarray,
    *,
    grid_start_cm: float,
    grid_end_cm: float,
    reference_scale: float = 0.0,
):
    """Build certified per-line windows on top of a config's base mode.

    ``None`` is returned when the optional policy is disabled.  The returned
    plan is independent of OpenCL and its ``halfwidth_cm`` array can be passed
    to a persistent runner's line-specific metadata interface.
    """

    policy = resolve_certified_truncation_policy(cfg)
    if policy is None:
        return None
    try:
        from .certified_truncation import build_certified_truncation_plan
    except ImportError:  # ``spectral`` directory placed directly on sys.path.
        from core.certified_truncation import build_certified_truncation_plan

    mode, halfwidth_mult, abs_cm = resolve_gaas_window_config(cfg)
    base = window_halfwidths(
        np.maximum(
            np.asarray(gamma_d_hwhm_cm, dtype=np.float64),
            np.asarray(gamma_l_hwhm_cm, dtype=np.float64),
        ),
        mode,
        halfwidth_mult,
        abs_cm,
    )
    return build_certified_truncation_plan(
        np.asarray(area, dtype=np.float64),
        np.asarray(center_cm, dtype=np.float64),
        np.asarray(gamma_d_hwhm_cm, dtype=np.float64),
        np.asarray(gamma_l_hwhm_cm, dtype=np.float64),
        grid_start_cm=float(grid_start_cm),
        grid_end_cm=float(grid_end_cm),
        policy=policy,
        reference_scale=float(reference_scale),
        base_halfwidth_cm=base,
    )
