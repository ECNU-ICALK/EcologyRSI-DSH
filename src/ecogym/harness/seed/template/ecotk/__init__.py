"""Small helpers for forecasting submissions. They ship with the submission; edit them freely."""

from .features import (
    baseline_anchor_lag,
    cell_baseline_anchor_lag,
    direct_target,
    lag,
    phase_aligned_control_delta,
    phase_aligned_control_delta_step,
    profile,
    safe_past_series,
    safe_past_value,
    seasonal,
    time_of_day,
)
from .models import (
    ProjectedRidge,
    Ridge,
    apply_sign_preserving_blend,
    calibrate_artifact_residuals,
    select_skill_blend_weights,
    solve_projected_ridge,
)

try:
    from .backtest import synthetic_smoke
except ImportError:  # pragma: no cover - host environments without pandas

    def synthetic_smoke(*_args, **_kwargs):
        raise ImportError("ecotk.synthetic_smoke requires pandas (available inside the sandbox runtime)")

__all__ = [
    "ProjectedRidge",
    "Ridge",
    "apply_sign_preserving_blend",
    "baseline_anchor_lag",
    "calibrate_artifact_residuals",
    "cell_baseline_anchor_lag",
    "direct_target",
    "lag",
    "phase_aligned_control_delta",
    "phase_aligned_control_delta_step",
    "profile",
    "safe_past_series",
    "safe_past_value",
    "seasonal",
    "select_skill_blend_weights",
    "solve_projected_ridge",
    "synthetic_smoke",
    "time_of_day",
]
