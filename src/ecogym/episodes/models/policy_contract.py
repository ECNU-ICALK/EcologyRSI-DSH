"""Single source of truth for Mode B compiled policy proofs and pretrained capability contracts.

Strictly self-contained (Python stdlib + NumPy only; zero ``ecogym.*`` runtime imports) so it can
be imported identically from:
- Host acquisition & broker code (``ecogym.episodes.models.acquire``, ``broker``, ``catalog``)
- Isolated ``model-python`` resident workers (``worker_main.py``)

Domain-agnostic and external-framework-name-pure by construction: contains zero domain-specific
identifiers and zero forbidden external framework literals.
"""

from __future__ import annotations

import contextlib
import copy
import importlib
import importlib.metadata
import importlib.util
import math
import re
import sys
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    from . import tabular_features as _tf
except ImportError:  # standalone isolated model-python worker
    import tabular_features as _tf  # type: ignore[import-not-found,no-redef]

COMPILED_POLICY_PROOF_VERSION = 1
OOD_PRE_TO_UQ_DROP_THRESHOLD = 0.08
OOD_OVERFIT_MAX_BLEND_W = 0.25
SEVERE_OOD_PRE_TO_UQ_DROP_THRESHOLD = 0.10
SEVERE_OOD_REL_DROP_RATIO = 0.35
SEVERE_OOD_REL_PRE_FLOOR = 0.15
SEVERE_OOD_MIN_EFFECTIVE_BLEND_GAIN = 0.015

_VER_TOKEN_RE = re.compile(r"\d+")
_SPEC_CLAUSE_RE = re.compile(r"^\s*(==|!=|>=|<=|~=|>(?!=)|<(?!=))\s*([0-9][A-Za-z0-9._+-]*)\s*$")
_PEP508_SPLIT_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)"
    r"(?:\[(?P<extras>[^\]]*)\])?"
    r"(?P<specifiers>.*)$"
)


def parse_version_tuple(version_str: str | None) -> tuple[int, ...] | None:
    """Parse a version string (e.g. ``'2.2.2'``, ``'3.0.0rc1'``) into a comparable integer tuple."""

    if not version_str:
        return None
    parts = [int(tok) for tok in _VER_TOKEN_RE.findall(str(version_str))[:4]]
    return tuple(parts) if parts else None


def _pad_ver_pair(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    width = max(len(a), len(b))
    return a + (0,) * (width - len(a)), b + (0,) * (width - len(b))


def version_satisfies_spec(
    installed_version: str | None,
    requirement_spec: str,
    *,
    recorded_version: str | None = None,
) -> bool:
    """Return True when ``installed_version`` satisfies all version clauses in ``requirement_spec``.

    Also verifies ``installed_version >= recorded_version`` when ``recorded_version`` is provided
    and ``requirement_spec`` has no explicit upper bound blocking an upgrade check.
    """

    inst = parse_version_tuple(installed_version)
    if inst is None:
        return False
    raw = str(requirement_spec or "").strip()
    m = _PEP508_SPLIT_RE.match(raw)
    spec_str = (m.group("specifiers") if m else "").strip()
    has_explicit_clause = False
    if spec_str:
        for clause in spec_str.split(","):
            clause = clause.strip()
            if not clause:
                continue
            cm = _SPEC_CLAUSE_RE.match(clause)
            if cm is None:
                return False
            has_explicit_clause = True
            op, rhs_raw = cm.group(1), cm.group(2)
            rhs = parse_version_tuple(rhs_raw)
            if rhs is None:
                return False
            ia, rb = _pad_ver_pair(inst, rhs)
            if op == "==":
                if ia != rb:
                    return False
            elif op == "!=":
                if ia == rb:
                    return False
            elif op == ">=":
                if ia < rb:
                    return False
            elif op == "<=":
                if ia > rb:
                    return False
            elif op == ">":
                if ia <= rb:
                    return False
            elif op == "<":
                if ia >= rb:
                    return False
            elif op == "~=":
                if ia < rb:
                    return False
                prefix_len = max(1, len(rhs) - 1)
                if ia[:prefix_len] != rb[:prefix_len]:
                    return False
    if recorded_version and not has_explicit_clause:
        rec = parse_version_tuple(recorded_version)
        if rec is not None:
            ia, rb = _pad_ver_pair(inst, rec)
            if ia < rb:
                return False
    return True


# ---------------------------------------------------------------------------
# 1. CompiledPolicyProof — strictly disjoint from TrainRequest / config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompiledPolicyProof:
    """Immutable proof produced ONLY by the fitted estimator describing actually compiled causal constraints.

    Unlike request ``config`` (which records what the caller *asked* for), ``CompiledPolicyProof``
    records ONLY masking/monotonicity structures verified inside the actual fitted model tensors,
    feature slices (``kept_cols``), or native tree constraints.
    """

    enforced: bool
    policy_requested: bool
    trainer: str
    mechanism: str = "none"
    masked_policy_requested: bool = False
    masked_policy_compiled: bool = False
    signed_policy_requested: bool = False
    signed_policy_compiled: bool = False
    n_input_features: int | None = None
    kept_cols_dropped_count: int = 0
    compiled_input_mask_zeros: int = 0
    compiled_monotone_targets: tuple[str, ...] = ()
    compiled_masked_targets: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()
    version: int = COMPILED_POLICY_PROOF_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": int(self.version),
            "enforced": bool(self.enforced),
            "policy_requested": bool(self.policy_requested),
            "trainer": str(self.trainer),
            "mechanism": str(self.mechanism),
            "masked_policy_requested": bool(self.masked_policy_requested),
            "masked_policy_compiled": bool(self.masked_policy_compiled),
            "signed_policy_requested": bool(self.signed_policy_requested),
            "signed_policy_compiled": bool(self.signed_policy_compiled),
            "n_input_features": int(self.n_input_features) if self.n_input_features is not None else None,
            "kept_cols_dropped_count": int(self.kept_cols_dropped_count),
            "compiled_input_mask_zeros": int(self.compiled_input_mask_zeros),
            "compiled_monotone_targets": list(self.compiled_monotone_targets),
            "compiled_masked_targets": list(self.compiled_masked_targets),
            "reasons": list(self.reasons),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> CompiledPolicyProof | None:
        if not isinstance(data, Mapping) or "enforced" not in data:
            return None
        raw_nif = data.get("n_input_features")
        nif = int(raw_nif) if isinstance(raw_nif, (int, np.integer)) and not isinstance(raw_nif, bool) else None
        return cls(
            enforced=bool(data.get("enforced", False)),
            policy_requested=bool(data.get("policy_requested", False)),
            trainer=str(data.get("trainer") or ""),
            mechanism=str(data.get("mechanism") or "none"),
            masked_policy_requested=bool(data.get("masked_policy_requested", False)),
            masked_policy_compiled=bool(data.get("masked_policy_compiled", False)),
            signed_policy_requested=bool(data.get("signed_policy_requested", False)),
            signed_policy_compiled=bool(data.get("signed_policy_compiled", False)),
            n_input_features=nif,
            kept_cols_dropped_count=int(data.get("kept_cols_dropped_count") or 0),
            compiled_input_mask_zeros=int(data.get("compiled_input_mask_zeros") or 0),
            compiled_monotone_targets=tuple(str(x) for x in (data.get("compiled_monotone_targets") or ())),
            compiled_masked_targets=tuple(str(x) for x in (data.get("compiled_masked_targets") or ())),
            reasons=tuple(str(x) for x in (data.get("reasons") or ())),
            version=int(data.get("version") or COMPILED_POLICY_PROOF_VERSION),
        )


def _str_list(raw: Any) -> list[str]:
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return [str(t) for t in raw if str(t).strip()]
    return []


def _count_zero_mask_entries(arr_obj: Any) -> int:
    if arr_obj is None:
        return 0
    try:
        arr = np.asarray(arr_obj, dtype=np.float64)
        if arr.size == 0:
            return 0
        return int(np.sum(arr <= 0.5))
    except (TypeError, ValueError):
        return 0


def _nz_2d_rows(raw_arr: Any) -> list[bool] | None:
    if raw_arr is None:
        return None
    try:
        arr = np.asarray(raw_arr, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.size == 0:
        return []
    if arr.ndim == 1:
        return [bool(np.any(arr != 0.0))]
    if arr.ndim == 2:
        return [bool(np.any(arr[i, :] != 0.0)) for i in range(arr.shape[0])]
    return None


def _nz_monotone_signs(raw_arr: Any) -> list[bool] | None:
    if raw_arr is None:
        return None
    try:
        arr = np.asarray(raw_arr, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.size == 0:
        return []
    if arr.ndim == 1:
        return [bool(np.any(arr != 0.0))]
    if arr.ndim == 2:
        # TabM stores monotone_signs as (in_features, n_outputs).
        return [bool(np.any(arr[:, k] != 0.0)) for k in range(arr.shape[1])]
    return None


def _row_zero_flags(raw_arr: Any) -> list[bool] | None:
    if raw_arr is None:
        return None
    try:
        arr = np.asarray(raw_arr, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 2 or arr.size == 0:
        return None
    return [bool(np.any(arr[i, :] <= 0.5)) for i in range(arr.shape[0])]


def _check_per_output_flags(
    per_out_flags: Sequence[bool],
    names: Sequence[str],
    required_targets: Sequence[str],
    *,
    wildcard_required: bool,
    explicit_targets: Sequence[str],
) -> bool:
    if not per_out_flags:
        return False
    if len(per_out_flags) == 1:
        if len(explicit_targets) > 1:
            return False
        return bool(per_out_flags[0])
    if len(names) == len(per_out_flags):
        name_to_idx = {str(nm): idx for idx, nm in enumerate(names)}
        for t_req in required_targets:
            if t_req == "*":
                if not all(per_out_flags):
                    return False
            elif t_req not in name_to_idx or not per_out_flags[name_to_idx[t_req]]:
                return False
        return True
    if wildcard_required or len(explicit_targets) == len(per_out_flags):
        return all(per_out_flags)
    return len(per_out_flags) >= len(required_targets) and (
        sum(1 for flag in per_out_flags if flag) >= len(required_targets)
    )


def build_tabular_policy_proof(
    request_config: Mapping[str, Any],
    *,
    trainer: str,
    entry_obj: Mapping[str, Any] | None = None,
    is_constant: bool = False,
    n_input_features: int | None = None,
) -> CompiledPolicyProof:
    """Produce a truthful ``CompiledPolicyProof`` strictly from the fitted tabular estimator ``entry_obj``.

    NEVER inspects echoed request keys (such as ``config['per_target_masked_indices']`` or
    ``config['per_target_input_masks']``) as proof of compilation.
    """

    norm_pol, norm_cm = _tf.normalize_action_policy(
        request_config.get("action_policy"), request_config.get("control_mask")
    )
    if not norm_pol and not norm_cm:
        return CompiledPolicyProof(
            enforced=False,
            policy_requested=False,
            trainer=str(trainer),
            mechanism="none",
            n_input_features=n_input_features,
        )

    oh_names = (
        _str_list(request_config.get("target_onehot_names"))
        or _str_list(request_config.get("shared_targets"))
    )
    known_targets = oh_names or _str_list(request_config.get("trained_targets"))

    wildcard_signed = any(mode in ("positive", "negative") for mode in (norm_pol.get("*") or {}).values())
    explicit_signed_targets = [
        str(t)
        for t, t_map in norm_pol.items()
        if str(t) != "*" and any(mode in ("positive", "negative") for mode in t_map.values())
    ]
    if wildcard_signed and known_targets:
        required_signed_targets = list(dict.fromkeys([*known_targets, *explicit_signed_targets]))
    elif explicit_signed_targets:
        required_signed_targets = list(dict.fromkeys(explicit_signed_targets))
    elif wildcard_signed:
        required_signed_targets = ["*"]
    else:
        required_signed_targets = []

    wildcard_masked = ("*" in norm_cm) or any(
        mode == "masked" for mode in (norm_pol.get("*") or {}).values()
    )
    explicit_masked_targets = list(
        dict.fromkeys(
            [
                *(str(t) for t in norm_cm if str(t) != "*"),
                *(
                    str(t)
                    for t, t_map in norm_pol.items()
                    if str(t) != "*" and any(mode == "masked" for mode in t_map.values())
                ),
            ]
        )
    )
    if wildcard_masked and known_targets:
        required_masked_targets = list(dict.fromkeys([*known_targets, *explicit_masked_targets]))
    elif explicit_masked_targets:
        required_masked_targets = list(dict.fromkeys(explicit_masked_targets))
    elif wildcard_masked:
        required_masked_targets = ["*"]
    else:
        required_masked_targets = []

    has_signed_pol = bool(required_signed_targets)
    has_masked_pol = bool(required_masked_targets)
    if not has_signed_pol and not has_masked_pol:
        return CompiledPolicyProof(
            enforced=False,
            policy_requested=False,
            trainer=str(trainer),
            mechanism="none",
            n_input_features=n_input_features,
        )

    raw_req_pt_masked = request_config.get("per_target_masked_indices")
    req_pt_masked: dict[str, set[int]] = {}
    if isinstance(raw_req_pt_masked, Mapping):
        for tk, cols_v in raw_req_pt_masked.items():
            if isinstance(cols_v, Sequence) and not isinstance(cols_v, (str, bytes)):
                req_pt_masked[str(tk)] = {int(c) for c in cols_v}
    raw_req_pt_imasks = request_config.get("per_target_input_masks")
    if raw_req_pt_imasks is not None and oh_names:
        with contextlib.suppress(TypeError, ValueError):
            im_arr_req = np.asarray(raw_req_pt_imasks, dtype=np.float64)
            if im_arr_req.ndim == 2 and im_arr_req.shape[0] == len(oh_names):
                for ti, t_nm in enumerate(oh_names):
                    z_cols = {int(j) for j in range(im_arr_req.shape[1]) if im_arr_req[ti, j] <= 0.5}
                    if z_cols:
                        req_pt_masked.setdefault(t_nm, set()).update(z_cols)

    def _required_masked_indices_for(target_name: str) -> set[int]:
        out_set = set(req_pt_masked.get(target_name) or ())
        if "*" in req_pt_masked:
            out_set |= req_pt_masked["*"]
        return out_set

    raw_req_pt_signs = request_config.get("per_target_monotone_signs")
    req_pt_signs: dict[str, dict[int, int]] = {}
    if isinstance(raw_req_pt_signs, Mapping):
        for tk, s_map in raw_req_pt_signs.items():
            if isinstance(s_map, Mapping):
                parsed_s: dict[int, int] = {}
                for k_col, v_sgn in s_map.items():
                    with contextlib.suppress(TypeError, ValueError):
                        fv = float(v_sgn)
                        if fv != 0.0:
                            parsed_s[int(k_col)] = 1 if fv > 0.0 else -1
                if parsed_s:
                    req_pt_signs[str(tk)] = parsed_s
    elif raw_req_pt_signs is not None and oh_names:
        with contextlib.suppress(TypeError, ValueError):
            ps_arr_req = np.asarray(raw_req_pt_signs, dtype=np.float64)
            if ps_arr_req.ndim == 2 and ps_arr_req.shape[0] == len(oh_names):
                for ti, t_nm in enumerate(oh_names):
                    parsed_s = {
                        int(j): (1 if ps_arr_req[ti, j] > 0.0 else -1)
                        for j in range(ps_arr_req.shape[1])
                        if ps_arr_req[ti, j] != 0.0
                    }
                    if parsed_s:
                        req_pt_signs[t_nm] = parsed_s

    def _required_signs_for(target_name: str) -> dict[int, int]:
        out_map: dict[int, int] = {}
        if "*" in req_pt_signs:
            out_map.update(req_pt_signs["*"])
        if target_name in req_pt_signs:
            out_map.update(req_pt_signs[target_name])
        return out_map

    ent = entry_obj if isinstance(entry_obj, Mapping) else {}
    ekind = str(ent.get("kind") or trainer or "")

    # Extract compiled structures ONLY from actual fitted estimator output (`ent`), NEVER request_config.
    arch_c = ent.get("arch_cfg") if isinstance(ent.get("arch_cfg"), Mapping) else None
    sub_models = (
        list(ent.get("models") or ())
        if ekind == "pytorch_tabm_multi" and isinstance(ent.get("models"), Sequence)
        else None
    )
    col_archs: list[Mapping[str, Any] | None] | None = None
    if sub_models is not None:
        col_archs = [
            (m.get("arch_cfg") if isinstance(m, Mapping) and isinstance(m.get("arch_cfg"), Mapping) else None)
            for m in sub_models
        ]
    elif isinstance(ent.get("col_arch_cfgs"), Sequence) and not isinstance(ent.get("col_arch_cfgs"), (str, bytes)):
        col_archs = [ac if isinstance(ac, Mapping) else None for ac in ent["col_arch_cfgs"]]

    is_pooled_onehot = bool(
        len(oh_names) >= 2
        or (
            isinstance(request_config.get("target_onehot_indices"), Sequence)
            and not isinstance(request_config.get("target_onehot_indices"), (str, bytes))
            and len(request_config.get("target_onehot_indices") or ()) >= 2
        )
    )
    is_pooled_onehot_non_tabm = bool(
        ekind in ("lightgbm", "xgboost", "catboost", "sk_multi", "builtin_ridge_mlp")
        and is_pooled_onehot
    )

    kept_cols_raw = ent.get("kept_cols")
    kept_cols_dropped = 0
    has_kept_cols_mask = False
    kc_seqs: list[list[int]] = []
    kc_per_out_flags: list[bool] | None = None
    kc_masked_targets: list[str] = []
    if isinstance(kept_cols_raw, Sequence) and not isinstance(kept_cols_raw, (str, bytes)) and len(kept_cols_raw) > 0:
        kc_seqs = [
            [int(c) for c in kc]
            for kc in kept_cols_raw
            if isinstance(kc, Sequence) and not isinstance(kc, (str, bytes))
        ]
        if kc_seqs:
            if n_input_features is not None and n_input_features > 0:
                kept_cols_dropped = sum(max(0, int(n_input_features) - len(kc)) for kc in kc_seqs)
            if len(kc_seqs) == 1:
                kept_set_0 = set(kc_seqs[0])
                dropped_0 = bool(
                    n_input_features is not None and n_input_features > 0 and len(kc_seqs[0]) < n_input_features
                )
                if is_pooled_onehot or len(explicit_masked_targets) >= 2:
                    # Single-output pooled model drops identical columns for every target row:
                    # only certify if per_target_masked_indices is provided and EVERY required target's
                    # masked indices are non-empty and strictly absent from kept_cols[0].
                    targets_to_verify = [t for t in required_masked_targets if t != "*"] or list(known_targets)
                    if req_pt_masked and targets_to_verify:
                        ok_targets: list[str] = []
                        all_ok = True
                        for t_req in targets_to_verify:
                            req_idx = _required_masked_indices_for(t_req)
                            if req_idx and req_idx.isdisjoint(kept_set_0) and (
                                n_input_features is None or dropped_0
                            ):
                                ok_targets.append(t_req)
                            else:
                                all_ok = False
                        kc_masked_targets = ok_targets
                        has_kept_cols_mask = all_ok
                    else:
                        has_kept_cols_mask = False
                else:
                    t_single = (
                        explicit_masked_targets[0]
                        if len(explicit_masked_targets) == 1
                        else (known_targets[0] if len(known_targets) == 1 else "*")
                    )
                    req_idx = _required_masked_indices_for(t_single)
                    if req_idx:
                        ok_0 = req_idx.isdisjoint(kept_set_0) and (n_input_features is None or dropped_0)
                    else:
                        # Fail closed when n_input_features is unknown and no required indices can be verified.
                        ok_0 = dropped_0
                    has_kept_cols_mask = ok_0
                    if ok_0:
                        kc_masked_targets = [t_single] if t_single != "*" else list(known_targets or ["*"])
            else:
                kc_flags: list[bool] = []
                for idx, kc_i in enumerate(kc_seqs):
                    kept_set_i = set(kc_i)
                    dropped_i = bool(
                        n_input_features is not None and n_input_features > 0 and len(kc_i) < n_input_features
                    )
                    t_i = known_targets[idx] if idx < len(known_targets) else ""
                    req_idx_i = _required_masked_indices_for(t_i) if t_i else set()
                    if req_idx_i:
                        ok_i = req_idx_i.isdisjoint(kept_set_i) and (n_input_features is None or dropped_i)
                    else:
                        ok_i = dropped_i
                    kc_flags.append(ok_i)
                    if ok_i and t_i:
                        kc_masked_targets.append(t_i)
                kc_per_out_flags = kc_flags
                has_kept_cols_mask = _check_per_output_flags(
                    kc_flags,
                    known_targets,
                    required_masked_targets,
                    wildcard_required=wildcard_masked,
                    explicit_targets=explicit_masked_targets,
                )

    mask_zeros = 0
    compiled_masked_targets: list[str] = list(kc_masked_targets)
    pt_mask_satisfies = False
    col_mask_flags: list[bool] | None = None
    if arch_c is not None:
        raw_static = arch_c.get("input_mask")
        raw_pt = arch_c.get("per_target_input_masks")
        z_static = _count_zero_mask_entries(raw_static)
        z_pt = _count_zero_mask_entries(raw_pt)
        mask_zeros += z_static + z_pt
        if z_pt > 0:
            try:
                pt_arr: np.ndarray | None = np.asarray(raw_pt, dtype=np.float64)
            except (TypeError, ValueError):
                pt_arr = None
            if pt_arr is not None and pt_arr.ndim == 2 and pt_arr.size > 0:
                if z_static > 0 and raw_static is not None:
                    with contextlib.suppress(TypeError, ValueError):
                        st_arr = np.asarray(raw_static, dtype=np.float64).reshape(-1)
                        if st_arr.shape[0] == pt_arr.shape[1]:
                            pt_arr = np.minimum(pt_arr, st_arr[None, :])
                row_flags = [bool(np.any(pt_arr[i, :] <= 0.5)) for i in range(pt_arr.shape[0])]
                names_for_pt = oh_names if (oh_names and len(oh_names) == len(row_flags)) else known_targets
                if names_for_pt and len(names_for_pt) == len(row_flags):
                    compiled_masked_targets.extend(
                        t for t, fl in zip(names_for_pt, row_flags, strict=True) if fl
                    )
                pt_mask_satisfies = _check_per_output_flags(
                    row_flags,
                    names_for_pt,
                    required_masked_targets,
                    wildcard_required=wildcard_masked,
                    explicit_targets=explicit_masked_targets,
                )
        elif z_static > 0:
            if is_pooled_onehot or len(explicit_masked_targets) >= 2:
                st_arr = np.asarray(raw_static, dtype=np.float64).reshape(-1)
                zero_idx_set = {int(j) for j in range(st_arr.shape[0]) if st_arr[j] <= 0.5}
                targets_to_verify = [t for t in required_masked_targets if t != "*"] or list(known_targets)
                if req_pt_masked and targets_to_verify:
                    ok_targets_st = [
                        t
                        for t in targets_to_verify
                        if _required_masked_indices_for(t) and _required_masked_indices_for(t).issubset(zero_idx_set)
                    ]
                    compiled_masked_targets.extend(ok_targets_st)
                    pt_mask_satisfies = len(ok_targets_st) == len(targets_to_verify)
                elif wildcard_masked and not explicit_masked_targets:
                    pt_mask_satisfies = True
                    compiled_masked_targets.extend(known_targets or ["*"])
                else:
                    pt_mask_satisfies = False
            else:
                pt_mask_satisfies = True
                compiled_masked_targets.extend(known_targets or ["*"])

    if col_archs is not None and len(col_archs) > 0:
        cm_flags: list[bool] = []
        for idx, ac in enumerate(col_archs):
            if not isinstance(ac, Mapping):
                cm_flags.append(False)
                continue
            z_s = _count_zero_mask_entries(ac.get("input_mask"))
            z_p = _count_zero_mask_entries(ac.get("per_target_input_masks"))
            mask_zeros += z_s + z_p
            ok_c = z_s > 0
            if not ok_c and z_p > 0:
                rf_c = _row_zero_flags(ac.get("per_target_input_masks"))
                ok_c = bool(rf_c and all(rf_c))
            cm_flags.append(ok_c)
            if ok_c and idx < len(known_targets):
                compiled_masked_targets.append(known_targets[idx])
        col_mask_flags = cm_flags
        pt_mask_satisfies = pt_mask_satisfies or _check_per_output_flags(
            cm_flags,
            known_targets,
            required_masked_targets,
            wildcard_required=wildcard_masked,
            explicit_targets=explicit_masked_targets,
        )

    combined_per_out_satisfies = False
    if (
        kc_per_out_flags is not None
        and col_mask_flags is not None
        and len(kc_per_out_flags) == len(col_mask_flags)
    ):
        combined_flags = [a or b for a, b in zip(kc_per_out_flags, col_mask_flags, strict=True)]
        combined_per_out_satisfies = _check_per_output_flags(
            combined_flags,
            known_targets,
            required_masked_targets,
            wildcard_required=wildcard_masked,
            explicit_targets=explicit_masked_targets,
        )

    masked_compiled = bool(
        is_constant or has_kept_cols_mask or pt_mask_satisfies or combined_per_out_satisfies
    )
    if is_constant and not compiled_masked_targets:
        compiled_masked_targets = list(known_targets or ["*"])

    # Detect asymmetric or conflicting per-target signed policies on pooled one-hot non-TabM models
    # so conflicting (+1 vs -1) or partially unconstrained columns stay fail-closed with an exact reason.
    has_asymmetric_sign_policy = False
    if has_signed_pol and is_pooled_onehot:
        all_sign_targets = list(
            dict.fromkeys([*oh_names, *known_targets, *[t for t in required_signed_targets if t != "*"]])
        )
        if len(all_sign_targets) >= 2:
            all_signed_cols = sorted(
                {c_idx for s_map in req_pt_signs.values() for c_idx in s_map}
            )
            for c_idx in all_signed_cols:
                unmasked_signs = {
                    _required_signs_for(t_nm).get(c_idx, 0)
                    for t_nm in all_sign_targets
                    if c_idx not in _required_masked_indices_for(t_nm)
                }
                if len(unmasked_signs) > 1:
                    has_asymmetric_sign_policy = True
                    break
            if not has_asymmetric_sign_policy:
                signed_action_cols = sorted(
                    {
                        str(col_nm)
                        for t_map in norm_pol.values()
                        for col_nm, mode in t_map.items()
                        if mode in ("positive", "negative")
                    }
                )
                for col_nm in signed_action_cols:
                    unmasked_modes: set[str] = set()
                    for t_nm in all_sign_targets:
                        mode_t = _tf.resolve_action_mode(
                            t_nm,
                            col_nm,
                            action_policy=norm_pol,
                            control_mask=norm_cm,
                            control_blind=False,
                            is_action_col=True,
                        )
                        if mode_t != "masked":
                            unmasked_modes.add(mode_t)
                    if len(unmasked_modes) > 1:
                        has_asymmetric_sign_policy = True
                        break

    # Verify compiled signed monotonicity strictly from fitted estimator structures.
    signed_compiled = False
    compiled_mono_targets: list[str] = []
    if has_signed_pol:
        if arch_c is not None and arch_c.get("per_target_monotone_signs") is not None:
            pt_flags = _nz_2d_rows(arch_c.get("per_target_monotone_signs"))
            if pt_flags is not None:
                if oh_names and len(oh_names) == len(pt_flags):
                    compiled_mono_targets = [t for t, fl in zip(oh_names, pt_flags, strict=True) if fl]
                signed_compiled = _check_per_output_flags(
                    pt_flags,
                    oh_names,
                    required_signed_targets,
                    wildcard_required=wildcard_signed,
                    explicit_targets=explicit_signed_targets,
                )
        elif arch_c is not None and arch_c.get("monotone_signs") is not None:
            ms_flags = _nz_monotone_signs(arch_c.get("monotone_signs"))
            if ms_flags is not None:
                if known_targets and len(known_targets) == len(ms_flags):
                    compiled_mono_targets = [t for t, fl in zip(known_targets, ms_flags, strict=True) if fl]
                elif any(ms_flags):
                    compiled_mono_targets = [known_targets[0]] if len(known_targets) == 1 else ["*"]
                signed_compiled = _check_per_output_flags(
                    ms_flags,
                    known_targets,
                    required_signed_targets,
                    wildcard_required=wildcard_signed,
                    explicit_targets=explicit_signed_targets,
                )
        elif col_archs is not None and len(col_archs) > 0:
            col_flags: list[bool] = []
            for idx, ac in enumerate(col_archs):
                if not isinstance(ac, Mapping):
                    col_flags.append(False)
                    continue
                ms_f = _nz_monotone_signs(ac.get("monotone_signs"))
                pt_f = _nz_2d_rows(ac.get("per_target_monotone_signs"))
                ok_c = bool((ms_f and any(ms_f)) or (pt_f and any(pt_f)))
                col_flags.append(ok_c)
                if ok_c and idx < len(known_targets):
                    compiled_mono_targets.append(known_targets[idx])
            signed_compiled = _check_per_output_flags(
                col_flags,
                known_targets,
                required_signed_targets,
                wildcard_required=wildcard_signed,
                explicit_targets=explicit_signed_targets,
            )
        elif ent.get("monotone_constraints") is not None:
            raw_mcons = ent["monotone_constraints"]
            if is_pooled_onehot and len(raw_mcons) == 1:
                mvec_0 = [round(float(v)) for v in (raw_mcons[0] or ())]
                compiled_sign_by_orig_col: dict[int, int] | None = None
                if kc_seqs:
                    kept_0 = kc_seqs[0]
                    if len(kept_0) == len(mvec_0):
                        compiled_sign_by_orig_col = {
                            int(orig_j): int(mvec_0[pos]) for pos, orig_j in enumerate(kept_0)
                        }
                elif n_input_features is None or len(mvec_0) == n_input_features:
                    compiled_sign_by_orig_col = {pos: int(mvec_0[pos]) for pos in range(len(mvec_0))}

                targets_to_verify_s = [t for t in required_signed_targets if t != "*"] or list(
                    oh_names or known_targets
                )
                if (
                    compiled_sign_by_orig_col is not None
                    and not has_asymmetric_sign_policy
                    and req_pt_signs
                    and targets_to_verify_s
                ):
                    ok_mono_targets: list[str] = []
                    all_ok_s = True
                    for t_req in targets_to_verify_s:
                        t_signs = _required_signs_for(t_req)
                        t_masked = _required_masked_indices_for(t_req)
                        req_items = [
                            (feat_idx, req_sgn)
                            for feat_idx, req_sgn in t_signs.items()
                            if feat_idx not in t_masked
                        ]
                        if req_items and all(
                            compiled_sign_by_orig_col.get(feat_idx, 0) == req_sgn
                            for feat_idx, req_sgn in req_items
                        ):
                            ok_mono_targets.append(t_req)
                        else:
                            all_ok_s = False
                    compiled_mono_targets = ok_mono_targets
                    signed_compiled = all_ok_s
                else:
                    signed_compiled = False
            else:
                mcon_flags = [
                    bool(any(float(v) != 0.0 for v in (mvec or ())))
                    for mvec in raw_mcons
                ]
                if known_targets and len(known_targets) == len(mcon_flags):
                    compiled_mono_targets = [t for t, fl in zip(known_targets, mcon_flags, strict=True) if fl]
                elif any(mcon_flags):
                    compiled_mono_targets = [known_targets[0]] if len(known_targets) == 1 else ["*"]
                signed_compiled = _check_per_output_flags(
                    mcon_flags,
                    known_targets,
                    required_signed_targets,
                    wildcard_required=wildcard_signed,
                    explicit_targets=explicit_signed_targets,
                )

    reasons: list[str] = []
    if has_masked_pol and not masked_compiled:
        reasons.append("pooled_multi_target_gbdt_unmasked" if is_pooled_onehot_non_tabm else "missing_compiled_mask")
    if has_signed_pol and not signed_compiled:
        if is_pooled_onehot_non_tabm:
            reasons.append(
                "pooled_multi_target_gbdt_asymmetric_sign"
                if has_asymmetric_sign_policy
                else "pooled_multi_target_gbdt_unsigned"
            )
        else:
            reasons.append("incomplete_target_monotonicity")

    enforced = (not has_masked_pol or masked_compiled) and (not has_signed_pol or signed_compiled)

    if not enforced:
        mechanism = "none"
    elif is_constant:
        mechanism = "constant_output"
    elif ekind in ("pytorch_tabm", "pytorch_tabm_multi"):
        if pt_mask_satisfies and signed_compiled:
            mechanism = "tabm_per_target_mask_and_monotone"
        elif signed_compiled:
            mechanism = "tabm_monotone_head"
        elif has_kept_cols_mask and not pt_mask_satisfies:
            mechanism = "column_drop"
        else:
            mechanism = "tabm_input_mask"
    elif has_kept_cols_mask and signed_compiled:
        mechanism = "column_drop_and_monotone"
    elif has_kept_cols_mask:
        mechanism = "column_drop"
    elif signed_compiled:
        mechanism = "monotone_constraints"
    else:
        mechanism = "none"

    return CompiledPolicyProof(
        enforced=bool(enforced),
        policy_requested=True,
        trainer=str(trainer),
        mechanism=mechanism,
        masked_policy_requested=bool(has_masked_pol),
        masked_policy_compiled=bool(masked_compiled),
        signed_policy_requested=bool(has_signed_pol),
        signed_policy_compiled=bool(signed_compiled),
        n_input_features=n_input_features,
        kept_cols_dropped_count=int(kept_cols_dropped),
        compiled_input_mask_zeros=int(mask_zeros),
        compiled_monotone_targets=tuple(dict.fromkeys(compiled_mono_targets)),
        compiled_masked_targets=tuple(dict.fromkeys(compiled_masked_targets)),
        reasons=tuple(reasons),
    )


def control_blind_enforces_action_policy(
    action_policy: Mapping[str, Any] | None,
    control_mask: Mapping[str, Any] | None = None,
    *,
    control_blind: bool = False,
    action_columns: Collection[str] | None = None,
) -> bool:
    """True when ``control_blind=True`` strictly enforces every rule in ``action_policy``/``control_mask``.

    A control-blind model completely removes/zeros all action-role future channels. Therefore it
    strictly enforces any policy consisting purely of ``masked``/``neutral``/``zero`` (or ``free``)
    rules over action columns (or wildcard ``"*"``), while NEVER claiming enforcement when any
    signed ``positive``/``negative`` rule or non-action column mask is requested.
    """

    if not control_blind:
        return False
    norm_pol, norm_cm = _tf.normalize_action_policy(action_policy, control_mask)
    if not norm_pol and not norm_cm:
        return False
    act_set = {str(c).strip() for c in action_columns if str(c).strip()} if action_columns is not None else None
    has_any_mask_rule = False
    for t_map in norm_pol.values():
        if not isinstance(t_map, Mapping):
            continue
        for col_name, mode in t_map.items():
            if mode in ("positive", "negative"):
                return False
            if mode == "masked":
                if act_set is not None:
                    if col_name == "*":
                        if not act_set:
                            return False
                    elif col_name not in act_set:
                        return False
                has_any_mask_rule = True
    for allowed in norm_cm.values():
        # control_mask lists allowed action cols; control_blind masks all actions so it enforces
        # empty allowed lists (full mask) and never contradicts masking rules when no signed rules exist.
        if allowed:
            return False
        has_any_mask_rule = True
    return has_any_mask_rule


def build_sequence_policy_proof(
    request_config: Mapping[str, Any],
    *,
    trainer: str,
    policy_requested: bool,
    compiled_ok: bool,
    n_fut: int,
    has_compiled_monotonicity: bool,
    control_head_active: bool = True,
    targets: Sequence[str] = (),
    blinded_future_indices: Sequence[int] = (),
    partition_proofs: Sequence[CompiledPolicyProof] | None = None,
    control_blind: bool = False,
    action_columns: Collection[str] | None = None,
) -> CompiledPolicyProof:
    """Produce a truthful ``CompiledPolicyProof`` from a fitted sequence estimator or partitioned ensemble."""

    if partition_proofs is not None:
        p_list = list(partition_proofs)
        any_req = any(p.policy_requested for p in p_list) or bool(policy_requested)
        all_enf = bool(p_list) and all(p.enforced for p in p_list) if any_req else False
        reasons: list[str] = []
        if any_req and not all_enf:
            for idx, pr in enumerate(p_list):
                if not pr.enforced:
                    reasons.extend(f"part[{idx}]:{r}" for r in (pr.reasons or ("not_enforced",)))
        return CompiledPolicyProof(
            enforced=bool(all_enf),
            policy_requested=bool(any_req),
            trainer=str(trainer),
            mechanism="seq_partitioned" if all_enf else "none",
            masked_policy_requested=any(p.masked_policy_requested for p in p_list),
            masked_policy_compiled=bool(p_list) and all(p.masked_policy_compiled for p in p_list),
            signed_policy_requested=any(p.signed_policy_requested for p in p_list),
            signed_policy_compiled=bool(p_list) and all(p.signed_policy_compiled for p in p_list),
            compiled_input_mask_zeros=sum(p.compiled_input_mask_zeros for p in p_list),
            compiled_monotone_targets=tuple(
                dict.fromkeys(t for p in p_list for t in p.compiled_monotone_targets)
            ),
            compiled_masked_targets=tuple(
                dict.fromkeys(t for p in p_list for t in p.compiled_masked_targets)
            ),
            reasons=tuple(dict.fromkeys(reasons)),
        )

    if not policy_requested:
        return CompiledPolicyProof(
            enforced=False,
            policy_requested=False,
            trainer=str(trainer),
            mechanism="none",
        )

    norm_pol, norm_cm = _tf.normalize_action_policy(
        request_config.get("action_policy"), request_config.get("control_mask")
    )
    has_signed = any(
        mode in ("positive", "negative")
        for t_map in norm_pol.values()
        for mode in t_map.values()
    )
    has_masked = bool(norm_cm) or any(
        mode == "masked"
        for t_map in norm_pol.values()
        for mode in t_map.values()
    )
    t_tuple = tuple(str(t) for t in targets if str(t).strip())
    if control_blind and control_blind_enforces_action_policy(
        norm_pol, norm_cm, control_blind=True, action_columns=action_columns
    ):
        return CompiledPolicyProof(
            enforced=True,
            policy_requested=True,
            trainer=str(trainer),
            mechanism="control_blind_mask",
            masked_policy_requested=True,
            masked_policy_compiled=True,
            signed_policy_requested=False,
            signed_policy_compiled=False,
            compiled_input_mask_zeros=max(len(blinded_future_indices), len(action_columns or ())),
            compiled_monotone_targets=(),
            compiled_masked_targets=t_tuple,
            reasons=(),
        )
    reasons_s: list[str] = []
    if n_fut <= 0:
        reasons_s.append("no_future_channels")
    if not compiled_ok:
        reasons_s.append("policy_not_compilable")
    if not has_compiled_monotonicity:
        reasons_s.append("missing_compiled_monotonicity")
    if not control_head_active:
        reasons_s.append("control_head_inactive")
    enforced = bool(compiled_ok and n_fut > 0 and has_compiled_monotonicity and control_head_active)
    mech = (
        ("builtin_seq_head" if trainer == "builtin_ridge_mlp" else "seq_future_head")
        if enforced
        else "none"
    )
    return CompiledPolicyProof(
        enforced=enforced,
        policy_requested=True,
        trainer=str(trainer),
        mechanism=mech,
        masked_policy_requested=bool(has_masked),
        masked_policy_compiled=bool(enforced and has_masked),
        signed_policy_requested=bool(has_signed),
        signed_policy_compiled=bool(enforced and has_signed),
        compiled_input_mask_zeros=len(blinded_future_indices),
        compiled_monotone_targets=t_tuple if (enforced and has_signed) else (),
        compiled_masked_targets=t_tuple if (enforced and has_masked) else (),
        reasons=tuple(reasons_s),
    )


def extract_compiled_policy_proof(container: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Extract serialized ``compiled_policy_proof`` from an artifact manifest or worker result."""

    if not isinstance(container, Mapping):
        return None
    top = container.get("compiled_policy_proof")
    if isinstance(top, Mapping) and "enforced" in top:
        return dict(top)
    metrics = container.get("metrics")
    if isinstance(metrics, Mapping):
        nested = metrics.get("compiled_policy_proof")
        if isinstance(nested, Mapping) and "enforced" in nested:
            return dict(nested)
    return None


def extract_compiled_policy_enforced(container: Mapping[str, Any] | None) -> bool | None:
    """Return authoritative ``enforced`` bool from ``compiled_policy_proof``, else legacy fallback."""

    if not isinstance(container, Mapping):
        return None
    proof = extract_compiled_policy_proof(container)
    if proof is not None and isinstance(proof.get("enforced"), bool):
        return bool(proof["enforced"])
    metrics = container.get("metrics") if isinstance(container.get("metrics"), Mapping) else {}
    cfg = container.get("config") if isinstance(container.get("config"), Mapping) else {}
    for src in (metrics, cfg, container):
        val = src.get("action_policy_enforced")
        if isinstance(val, bool):
            return val
    return None


def _opt_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def evaluate_artifact_inference_safety(
    *,
    action_policy_enforced: bool | None,
    control_blind: bool | None,
    blend_uq_gain: float | None = None,
    probe_passed: bool | None = None,
    blend_probe_safe: bool | None = None,
    standalone_action_probes_na: bool = False,
    tasks_have_probes: bool = False,
    calibration_pre_mean: float | None = None,
    calibration_uq_mean: float | None = None,
    blend_w: float | None = None,
    blend_weight_curve: Sequence[Mapping[str, Any]] | None = None,
    has_action_policy: bool | None = None,
    require_positive_gain_when_missing: bool = True,
    pre_to_uq_drop_threshold: float = OOD_PRE_TO_UQ_DROP_THRESHOLD,
    ood_max_blend_w: float = OOD_OVERFIT_MAX_BLEND_W,
    blend_stepdown_reason: str | None = None,
    pre_uq_sign_inversion: bool | None = None,
    online_adapted_uq_gain: float | None = None,
    online_adapted_pre_mean: float | None = None,
    online_adapted_uq_mean: float | None = None,
    severe_ood_drop_threshold: float = SEVERE_OOD_PRE_TO_UQ_DROP_THRESHOLD,
    severe_ood_rel_drop_ratio: float = SEVERE_OOD_REL_DROP_RATIO,
    severe_ood_rel_pre_floor: float = SEVERE_OOD_REL_PRE_FLOOR,
    severe_ood_min_blend_gain: float = SEVERE_OOD_MIN_EFFECTIVE_BLEND_GAIN,
) -> dict[str, Any]:
    """Single source of truth for Mode B artifact inference safety (shared by ``evolver.py`` and ``broker.py``).

    Evaluates OOD overfit cap (``recommended_blend_w <= 0.25`` when ``pre - uq > 0.08``) FIRST, then
    computes ``effective_blend_uq_gain`` at the capped operating weight (from ``blend_weight_curve`` over
    ``w <= cap`` when the uncapped weight exceeded ``cap``), and enforces a scale-invariant severe-OOD
    guard before deciding ``safe_for_inference``.
    """

    pre_f = _opt_finite_float(calibration_pre_mean)
    uq_f = _opt_finite_float(calibration_uq_mean)
    raw_pre_to_uq_drop = float(pre_f - uq_f) if (pre_f is not None and uq_f is not None) else None
    pre_to_uq_drop = round(raw_pre_to_uq_drop, 4) if raw_pre_to_uq_drop is not None else None
    ood_overfit = bool(
        raw_pre_to_uq_drop is not None and raw_pre_to_uq_drop > float(pre_to_uq_drop_threshold) + 1e-12
    )
    raw_bw = _opt_finite_float(blend_w)
    buq_f = _opt_finite_float(blend_uq_gain)
    cap_w: float | None = float(ood_max_blend_w) if ood_overfit else None

    # Parse valid positive-weight rows from blend_weight_curve.
    curve_rows: list[tuple[float, float]] = []
    if isinstance(blend_weight_curve, Sequence) and not isinstance(blend_weight_curve, (str, bytes)):
        for row in blend_weight_curve:
            if not isinstance(row, Mapping):
                continue
            rw = _opt_finite_float(row.get("w"))
            rg = _opt_finite_float(row.get("uq_gain") if "uq_gain" in row else row.get("blend_uq_gain"))
            if rw is not None and rw > 0.0 and rg is not None:
                curve_rows.append((rw, rg))

    # 1) Compute OOD-capped recommended_blend_w and effective_blend_uq_gain FIRST.
    effective_blend_uq_gain: float | None = buq_f
    if ood_overfit and cap_w is not None:
        capped_rows = [(rw, rg) for rw, rg in curve_rows if rw <= cap_w + 1e-9]
        if capped_rows and (raw_bw is None or raw_bw > cap_w + 1e-9):
            best_w, best_g = max(capped_rows, key=lambda pair: (pair[1], -pair[0]))
            recommended_blend_w: float | None = round(float(best_w), 4)
            effective_blend_uq_gain = float(best_g)
        elif raw_bw is None:
            recommended_blend_w = round(float(cap_w), 4)
        else:
            recommended_blend_w = round(min(float(raw_bw), float(cap_w)), 4)
            if capped_rows and effective_blend_uq_gain is None:
                best_w, best_g = max(capped_rows, key=lambda pair: (pair[1], -pair[0]))
                recommended_blend_w = round(float(best_w), 4)
                effective_blend_uq_gain = float(best_g)
    else:
        recommended_blend_w = round(float(raw_bw), 4) if raw_bw is not None else None

    # 2) Evaluate policy, gain, probe, and scale-invariant severe-OOD safety uniformly.
    eff_cb = bool(control_blind)
    if has_action_policy is False:
        policy_ok = action_policy_enforced is not False
    else:
        policy_ok = bool(action_policy_enforced is True or eff_cb)

    if effective_blend_uq_gain is not None:
        gain_ok = effective_blend_uq_gain > 0.0
    else:
        gain_ok = not bool(require_positive_gain_when_missing)

    control_blind_blend_safe = bool(standalone_action_probes_na and eff_cb and blend_probe_safe is True)
    if probe_passed is True or control_blind_blend_safe:
        probe_ok = True
    elif probe_passed is False:
        probe_ok = False
    else:
        probe_ok = not bool(tasks_have_probes)

    stepdown_norm = str(blend_stepdown_reason or "").strip().lower()
    has_sign_inversion = bool(
        pre_uq_sign_inversion is True or stepdown_norm == "pre_uq_sign_inversion"
    )
    drop_gt_severe = bool(
        raw_pre_to_uq_drop is not None
        and raw_pre_to_uq_drop > float(severe_ood_drop_threshold) + 1e-12
    )
    rel_drop_severe = bool(
        drop_gt_severe
        and pre_f is not None
        and raw_pre_to_uq_drop
        > float(severe_ood_rel_drop_ratio) * max(abs(pre_f), float(severe_ood_rel_pre_floor)) + 1e-12
    )
    marginal_effective_gain = bool(
        effective_blend_uq_gain is not None
        and effective_blend_uq_gain < float(severe_ood_min_blend_gain) - 1e-12
    )
    severe_ood_triggered = bool(
        (rel_drop_severe and marginal_effective_gain)
        or (has_sign_inversion and drop_gt_severe)
    )

    adapt_gain_f = _opt_finite_float(online_adapted_uq_gain)
    adapt_pre_f = _opt_finite_float(online_adapted_pre_mean)
    adapt_uq_f = _opt_finite_float(online_adapted_uq_mean)
    online_adapt_rescued = False
    if severe_ood_triggered and adapt_gain_f is not None and adapt_gain_f > 0.0:
        if adapt_pre_f is not None and adapt_uq_f is not None:
            adapt_drop = float(adapt_pre_f - adapt_uq_f)
            adapt_still_severe = bool(
                adapt_drop > float(severe_ood_drop_threshold) + 1e-12
                and adapt_drop
                > float(severe_ood_rel_drop_ratio)
                * max(abs(adapt_pre_f), float(severe_ood_rel_pre_floor))
                + 1e-12
            )
            if not adapt_still_severe or (
                not has_sign_inversion and adapt_gain_f >= float(severe_ood_min_blend_gain) - 1e-12
            ):
                online_adapt_rescued = True
        elif adapt_gain_f >= float(severe_ood_min_blend_gain) - 1e-12 and (
            effective_blend_uq_gain is None or adapt_gain_f > effective_blend_uq_gain + 1e-12
        ):
            online_adapt_rescued = True

    severe_ood_blocked = bool(severe_ood_triggered and not online_adapt_rescued)

    unsafe_reasons: list[str] = []
    if not policy_ok:
        unsafe_reasons.append("action_policy_not_enforced_and_not_control_blind")
    if not gain_ok:
        unsafe_reasons.append("non_positive_blend_uq_gain")
    if not probe_ok:
        unsafe_reasons.append("probe_gate_not_passed")
    if severe_ood_blocked:
        unsafe_reasons.append("severe_ood_overfit_marginal_gain")

    safe_for_inference = bool(policy_ok and gain_ok and probe_ok and not severe_ood_blocked)
    return {
        "safe_for_inference": safe_for_inference,
        "recommended_blend_w": recommended_blend_w,
        "effective_blend_uq_gain": (
            round(float(effective_blend_uq_gain), 4) if effective_blend_uq_gain is not None else None
        ),
        "pre_to_uq_drop": pre_to_uq_drop,
        "ood_overfit": ood_overfit,
        "ood_cap_applied": bool(ood_overfit and cap_w is not None),
        "severe_ood_overfit": severe_ood_triggered,
        "severe_ood_blocked": severe_ood_blocked,
        "online_adapt_rescued": online_adapt_rescued,
        "policy_ok": policy_ok,
        "gain_ok": gain_ok,
        "probe_ok": probe_ok,
        "unsafe_reasons": unsafe_reasons,
    }


# ---------------------------------------------------------------------------
# 2. Unified Pretrained Execution Contract & Capability Probe SSoT
# ---------------------------------------------------------------------------

WEIGHT_EXECUTION_CONTRACTS: tuple[tuple[str, dict[str, Any]], ...] = (
    (
        "amazon/chronos-3-small",
        {
            "match": "exact",
            "bridge_kind": "builtin_pretrained",
            "family": "tsfm_foundation",
            "model_ids": ("chronos3_cov", "chronos3_univar"),
            "ecogym_models_api": "ecogym_models.forecast_tsfm('chronos3_cov'|'chronos3_univar', ...)",
            "predictor_invocable": True,
            "sandbox_worker_invocable": True,
            "supports_known_future_covariates": True,
            "supports_past_covariates": True,
            "cuda_only": False,
            "min_cuda_sm": None,
            "companion_module": "chronos",
            "companion_package": "chronos-forecasting",
            "min_companion_version": (3, 0),
            "min_companion_spec": "chronos-forecasting>=3.0",
            "loader_kind": "chronos_v3",
        },
    ),
    (
        "amazon/chronos-2",
        {
            "match": "exact",
            "bridge_kind": "builtin_pretrained",
            "family": "tsfm_foundation",
            "model_ids": ("chronos2_cov", "chronos2_univar"),
            "ecogym_models_api": "ecogym_models.forecast_tsfm('chronos2_cov'|'chronos2_univar', ...)",
            "predictor_invocable": True,
            "sandbox_worker_invocable": True,
            "supports_known_future_covariates": True,
            "supports_past_covariates": True,
            "cuda_only": False,
            "min_cuda_sm": None,
            "companion_module": "chronos",
            "companion_package": "chronos-forecasting",
            "min_companion_version": (2, 2),
            "min_companion_spec": "chronos-forecasting>=2.2",
            "loader_kind": "chronos_v2",
        },
    ),
    (
        "amazon/chronos-bolt-small",
        {
            "match": "exact",
            "bridge_kind": "builtin_pretrained",
            "family": "tsfm_foundation",
            "model_ids": ("chronos_bolt",),
            "ecogym_models_api": "ecogym_models.forecast_tsfm('chronos_bolt', ...)",
            "predictor_invocable": True,
            "sandbox_worker_invocable": True,
            "supports_known_future_covariates": False,
            "supports_past_covariates": False,
            "cuda_only": False,
            "min_cuda_sm": None,
            "companion_module": "chronos",
            "companion_package": "chronos-forecasting",
            "min_companion_version": (1, 4),
            "min_companion_spec": "chronos-forecasting>=1.4",
            "loader_kind": "chronos_bolt",
        },
    ),
    (
        "amazon/chronos-bolt-base",
        {
            "match": "exact",
            "bridge_kind": "builtin_pretrained",
            "family": "tsfm_foundation",
            "model_ids": ("chronos_bolt_base",),
            "ecogym_models_api": "ecogym_models.forecast_tsfm('chronos_bolt_base', ...)",
            "predictor_invocable": True,
            "sandbox_worker_invocable": True,
            "supports_known_future_covariates": False,
            "supports_past_covariates": False,
            "cuda_only": False,
            "min_cuda_sm": None,
            "companion_module": "chronos",
            "companion_package": "chronos-forecasting",
            "min_companion_version": (1, 4),
            "min_companion_spec": "chronos-forecasting>=1.4",
            "loader_kind": "chronos_bolt",
        },
    ),
    (
        "amazon/chronos-bolt-mini",
        {
            "match": "exact",
            "bridge_kind": "builtin_pretrained",
            "family": "tsfm_foundation",
            "model_ids": ("chronos_bolt_mini",),
            "ecogym_models_api": "ecogym_models.forecast_tsfm('chronos_bolt_mini', ...)",
            "predictor_invocable": True,
            "sandbox_worker_invocable": True,
            "supports_known_future_covariates": False,
            "supports_past_covariates": False,
            "cuda_only": False,
            "min_cuda_sm": None,
            "companion_module": "chronos",
            "companion_package": "chronos-forecasting",
            "min_companion_version": (1, 4),
            "min_companion_spec": "chronos-forecasting>=1.4",
            "loader_kind": "chronos_bolt",
        },
    ),
    (
        "amazon/chronos-bolt-tiny",
        {
            "match": "exact",
            "bridge_kind": "builtin_pretrained",
            "family": "tsfm_foundation",
            "model_ids": ("chronos_bolt_tiny",),
            "ecogym_models_api": "ecogym_models.forecast_tsfm('chronos_bolt_tiny', ...)",
            "predictor_invocable": True,
            "sandbox_worker_invocable": True,
            "supports_known_future_covariates": False,
            "supports_past_covariates": False,
            "cuda_only": False,
            "min_cuda_sm": None,
            "companion_module": "chronos",
            "companion_package": "chronos-forecasting",
            "min_companion_version": (1, 4),
            "min_companion_spec": "chronos-forecasting>=1.4",
            "loader_kind": "chronos_bolt",
        },
    ),
    (
        "google/timesfm-2.5-200m-pytorch",
        {
            "match": "exact",
            "bridge_kind": "builtin_pretrained",
            "family": "tsfm_foundation",
            "model_ids": ("timesfm25",),
            "ecogym_models_api": "ecogym_models.forecast_tsfm('timesfm25', ...)",
            "predictor_invocable": True,
            "sandbox_worker_invocable": True,
            "supports_known_future_covariates": True,
            "supports_past_covariates": True,
            "cuda_only": False,
            "min_cuda_sm": None,
            "companion_module": "timesfm",
            "companion_package": "timesfm[torch]",
            "min_companion_version": None,
            "min_companion_spec": None,
            "loader_kind": "timesfm25",
        },
    ),
    (
        "nx-ai/tirex-2",
        {
            "match": "exact",
            "bridge_kind": "builtin_pretrained",
            "family": "tsfm_foundation",
            "model_ids": ("tirex2",),
            "ecogym_models_api": "ecogym_models.forecast_tsfm('tirex2', ...)",
            "predictor_invocable": True,
            "sandbox_worker_invocable": True,
            "supports_known_future_covariates": True,
            "supports_past_covariates": True,
            "cuda_only": True,
            "min_cuda_sm": (8, 0),
            "companion_module": "tirex2",
            "companion_package": "tirex-2",
            "min_companion_version": None,
            "min_companion_spec": None,
            "loader_kind": "tirex2",
        },
    ),
    (
        "jingang/tabicl",
        {
            "match": "exact",
            "bridge_kind": "builtin_pretrained",
            "family": "tabfm_foundation",
            "model_ids": ("tabicl_v2",),
            "ecogym_models_api": "ecogym_models.fit_tabular('tabicl_v2', ...)",
            "predictor_invocable": True,
            "sandbox_worker_invocable": True,
            "supports_known_future_covariates": True,
            "supports_past_covariates": True,
            "cuda_only": False,
            "min_cuda_sm": None,
            "companion_module": "tabicl",
            "companion_package": "tabicl",
            "min_companion_version": None,
            "min_companion_spec": None,
            "loader_kind": "tabicl",
        },
    ),
    (
        "prior-labs/tabpfn_2_5",
        {
            "match": "exact",
            "bridge_kind": "builtin_pretrained",
            "family": "tabfm_foundation",
            "model_ids": ("tabpfn_25",),
            "ecogym_models_api": "ecogym_models.fit_tabular('tabpfn_25', ...)",
            "predictor_invocable": True,
            "sandbox_worker_invocable": True,
            "supports_known_future_covariates": True,
            "supports_past_covariates": True,
            "cuda_only": False,
            "min_cuda_sm": None,
            "companion_module": "tabpfn",
            "companion_package": "tabpfn",
            "min_companion_version": None,
            "min_companion_spec": None,
            "loader_kind": "tabpfn",
        },
    ),
    (
        "ibm-granite/granite-timeseries",
        {
            "match": "prefix",
            "bridge_kind": "sandbox_worker_callable",
            "family": "tsfm_foundation",
            "model_ids": (),
            "ecogym_models_api": (
                "train_standalone_model(custom_script, inference_track='sandbox_py') -> "
                "ecogym_models.predict_artifact(digest, ...)"
            ),
            "predictor_invocable": False,
            "sandbox_worker_invocable": True,
            "supports_known_future_covariates": True,
            "supports_past_covariates": True,
            "cuda_only": False,
            "min_cuda_sm": None,
            "companion_module": "tsfm_public",
            "companion_package": "granite-tsfm",
            "min_companion_version": None,
            "min_companion_spec": None,
            "loader_kind": "granite_ttm",
        },
    ),
    (
        "ibm/ttm",
        {
            "match": "prefix",
            "bridge_kind": "sandbox_worker_callable",
            "family": "tsfm_foundation",
            "model_ids": (),
            "ecogym_models_api": (
                "train_standalone_model(custom_script, inference_track='sandbox_py') -> "
                "ecogym_models.predict_artifact(digest, ...)"
            ),
            "predictor_invocable": False,
            "sandbox_worker_invocable": True,
            "supports_known_future_covariates": True,
            "supports_past_covariates": True,
            "cuda_only": False,
            "min_cuda_sm": None,
            "companion_module": "tsfm_public",
            "companion_package": "granite-tsfm",
            "min_companion_version": None,
            "min_companion_spec": None,
            "loader_kind": "granite_ttm",
        },
    ),
    (
        "salesforce/moirai",
        {
            "match": "prefix",
            "bridge_kind": "sandbox_worker_callable",
            "family": "tsfm_foundation",
            "model_ids": (),
            "ecogym_models_api": (
                "train_standalone_model(custom_script, inference_track='sandbox_py') -> "
                "ecogym_models.predict_artifact(digest, ...)"
            ),
            "predictor_invocable": False,
            "sandbox_worker_invocable": True,
            "supports_known_future_covariates": True,
            "supports_past_covariates": True,
            "cuda_only": False,
            "min_cuda_sm": None,
            "companion_module": "uni2ts",
            "companion_package": "uni2ts",
            "min_companion_version": None,
            "min_companion_spec": None,
            "loader_kind": "uni2ts",
        },
    ),
    (
        "autonlab/moment",
        {
            "match": "prefix",
            "bridge_kind": "sandbox_worker_callable",
            "family": "tsfm_foundation",
            "model_ids": (),
            "ecogym_models_api": (
                "train_standalone_model(custom_script, inference_track='sandbox_py') -> "
                "ecogym_models.predict_artifact(digest, ...)"
            ),
            "predictor_invocable": False,
            "sandbox_worker_invocable": True,
            "supports_known_future_covariates": False,
            "supports_past_covariates": True,
            "cuda_only": False,
            "min_cuda_sm": None,
            "companion_module": "momentfm",
            "companion_package": "momentfm",
            "min_companion_version": None,
            "min_companion_spec": None,
            "loader_kind": "momentfm",
        },
    ),
)

COMPANION_IMPORT_PROBE_SCRIPT = (
    "import importlib, importlib.metadata as im, importlib.util, json, sys\n"
    "cfg = json.loads(sys.argv[1])\n"
    "mod = str(cfg.get('module') or '')\n"
    "loader_kind = str(cfg.get('loader_kind') or '')\n"
    "out = {\n"
    "    'importable': False, 'version': None, 'error': None,\n"
    "    'loader_matched': False, 'loader_symbol': None, 'xreg_available': None,\n"
    "    'device': 'cpu', 'cuda_available': False, 'cuda_sm': None,\n"
    "}\n"
    "if importlib.util.find_spec('torch') is not None:\n"
    "    try:\n"
    "        import torch\n"
    "        if torch.cuda.is_available():\n"
    "            out['cuda_available'] = True\n"
    "            out['device'] = 'cuda'\n"
    "            try:\n"
    "                sm_maj, sm_min = torch.cuda.get_device_capability(0)\n"
    "                out['cuda_sm'] = [int(sm_maj), int(sm_min)]\n"
    "            except Exception:\n"
    "                pass\n"
    "        elif (\n"
    "            hasattr(torch, 'backends')\n"
    "            and hasattr(torch.backends, 'mps')\n"
    "            and torch.backends.mps.is_available()\n"
    "        ):\n"
    "            out['device'] = 'mps'\n"
    "    except Exception:\n"
    "        pass\n"
    "if not mod:\n"
    "    print(json.dumps(out))\n"
    "    raise SystemExit(0)\n"
    "if importlib.util.find_spec(mod) is None:\n"
    "    out['error'] = f'ModuleNotFoundError: No module named {mod!r}'\n"
    "    print(json.dumps(out))\n"
    "    raise SystemExit(0)\n"
    "try:\n"
    "    m = importlib.import_module(mod)\n"
    "    out['importable'] = True\n"
    "    pkg_hint = str(cfg.get('package') or mod).split('[', 1)[0]\n"
    "    for dn in (pkg_hint, mod, mod.replace('_', '-')):\n"
    "        try:\n"
    "            out['version'] = im.version(dn)\n"
    "            break\n"
    "        except Exception:\n"
    "            pass\n"
    "    if not out['version']:\n"
    "        v_attr = getattr(m, '__version__', None)\n"
    "        if isinstance(v_attr, str) and v_attr.strip():\n"
    "            out['version'] = v_attr.strip()\n"
    "    if loader_kind == 'chronos_v3':\n"
    "        if hasattr(m, 'BaseChronosPipeline'):\n"
    "            out['loader_matched'] = True\n"
    "            out['loader_symbol'] = 'BaseChronosPipeline'\n"
    "    elif loader_kind == 'chronos_v2':\n"
    "        for sym in ('Chronos2Pipeline', 'BaseChronosPipeline'):\n"
    "            if hasattr(m, sym):\n"
    "                out['loader_matched'] = True\n"
    "                out['loader_symbol'] = sym\n"
    "                break\n"
    "    elif loader_kind == 'chronos_bolt':\n"
    "        for sym in ('ChronosBoltPipeline', 'BaseChronosPipeline'):\n"
    "            if hasattr(m, sym):\n"
    "                out['loader_matched'] = True\n"
    "                out['loader_symbol'] = sym\n"
    "                break\n"
    "    elif loader_kind == 'timesfm25':\n"
    "        cls = getattr(m, 'TimesFM_2p5_200M_torch', None)\n"
    "        if cls is not None:\n"
    "            out['loader_matched'] = True\n"
    "            out['loader_symbol'] = 'TimesFM_2p5_200M_torch'\n"
    "            out['xreg_available'] = callable(getattr(cls, 'forecast_with_covariates', None))\n"
    "    elif loader_kind == 'tirex2':\n"
    "        if callable(getattr(m, 'load_model', None)) and hasattr(m, 'TimeseriesType'):\n"
    "            out['loader_matched'] = True\n"
    "            out['loader_symbol'] = 'load_model'\n"
    "    elif loader_kind == 'tabicl':\n"
    "        if hasattr(m, 'TabICLRegressor'):\n"
    "            out['loader_matched'] = True\n"
    "            out['loader_symbol'] = 'TabICLRegressor'\n"
    "    elif loader_kind == 'tabpfn':\n"
    "        if hasattr(m, 'TabPFNRegressor'):\n"
    "            out['loader_matched'] = True\n"
    "            out['loader_symbol'] = 'TabPFNRegressor'\n"
    "    elif loader_kind == 'granite_ttm':\n"
    "        out['loader_matched'] = True\n"
    "        out['loader_symbol'] = 'tsfm_public'\n"
    "    else:\n"
    "        out['loader_matched'] = True\n"
    "        out['loader_symbol'] = mod\n"
    "except Exception as exc:\n"
    "    out['importable'] = False\n"
    "    out['error'] = f'{type(exc).__name__}: {exc}'[:240]\n"
    "print(json.dumps(out))\n"
)


def classify_weight_contract(repo_id: str) -> dict[str, Any]:
    """Classify a HuggingFace repo against the unified pretrained execution contract table."""

    clean = str(repo_id or "").strip()
    low = clean.lower()
    for pattern, meta in WEIGHT_EXECUTION_CONTRACTS:
        matched = (low == pattern) if meta["match"] == "exact" else low.startswith(pattern)
        if matched:
            model_ids = list(meta["model_ids"])
            min_sm = list(meta["min_cuda_sm"]) if meta.get("min_cuda_sm") is not None else None
            min_ver = list(meta["min_companion_version"]) if meta.get("min_companion_version") is not None else None
            return {
                "repo_id": clean,
                "bridge_kind": str(meta["bridge_kind"]),
                "family": str(meta["family"]),
                "model_ids": model_ids,
                "primary_model_id": model_ids[0] if model_ids else None,
                "ecogym_models_api": str(meta["ecogym_models_api"]),
                "predictor_invocable": bool(meta["predictor_invocable"]),
                "sandbox_worker_invocable": bool(meta["sandbox_worker_invocable"]),
                "requires_sandbox_py_wrapper": not bool(meta["predictor_invocable"]),
                "supports_known_future_covariates": meta.get("supports_known_future_covariates"),
                "supports_past_covariates": meta.get("supports_past_covariates"),
                "cuda_only": bool(meta.get("cuda_only", False)),
                "min_cuda_sm": min_sm,
                "companion_module": meta.get("companion_module"),
                "companion_package": meta.get("companion_package"),
                "min_companion_version": min_ver,
                "min_companion_spec": meta.get("min_companion_spec"),
                "loader_kind": meta.get("loader_kind"),
                "warning": None,
            }
    return {
        "repo_id": clean,
        "bridge_kind": "unbridged_model_python",
        "family": "custom_weights",
        "model_ids": [],
        "primary_model_id": None,
        "ecogym_models_api": None,
        "predictor_invocable": False,
        "sandbox_worker_invocable": False,
        "requires_sandbox_py_wrapper": True,
        "supports_known_future_covariates": None,
        "supports_past_covariates": None,
        "cuda_only": False,
        "min_cuda_sm": None,
        "companion_module": None,
        "companion_package": None,
        "min_companion_version": None,
        "min_companion_spec": None,
        "loader_kind": None,
        "warning": (
            f"Weights {clean!r} have no built-in ecogym_models pretrained bridge "
            "(bridge_kind='unbridged_model_python'). template/predictor.py cannot invoke these weights "
            "directly unless you also author a standalone sandbox_py trainer + model_def.py artifact "
            "or a verified built-in model wrapper."
        ),
    }


def probe_hardware_in_process() -> dict[str, Any]:
    """Detect torch accelerator hardware in the current Python process without network access."""

    device = "cpu"
    cuda_available = False
    cuda_sm: list[int] | None = None
    torch_mod = sys.modules.get("torch")
    if torch_mod is None and importlib.util.find_spec("torch") is not None:
        with contextlib.suppress(Exception):
            torch_mod = importlib.import_module("torch")
    if torch_mod is not None:
        with contextlib.suppress(Exception):
            cuda_obj = getattr(torch_mod, "cuda", None)
            if cuda_obj is not None and callable(getattr(cuda_obj, "is_available", None)) and cuda_obj.is_available():
                cuda_available = True
                device = "cuda"
                with contextlib.suppress(Exception):
                    sm_maj, sm_min = cuda_obj.get_device_capability(0)
                    cuda_sm = [int(sm_maj), int(sm_min)]
            else:
                backends = getattr(torch_mod, "backends", None)
                mps = getattr(backends, "mps", None) if backends is not None else None
                if mps is not None and callable(getattr(mps, "is_available", None)) and mps.is_available():
                    device = "mps"
    return {"device": device, "cuda_available": cuda_available, "cuda_sm": cuda_sm}


def probe_companion_in_process(
    module: str | None,
    *,
    package: str | None = None,
    loader_kind: str = "",
) -> dict[str, Any]:
    """Probe companion module import, version, loader symbol, and torch hardware in-process."""

    hw = probe_hardware_in_process()
    out: dict[str, Any] = {
        "importable": False,
        "version": None,
        "error": None,
        "loader_matched": False,
        "loader_symbol": None,
        "xreg_available": None,
        **hw,
    }
    mod_name = str(module or "").strip()
    if not mod_name:
        return out
    m = sys.modules.get(mod_name)
    if m is None:
        spec_found = False
        with contextlib.suppress(ImportError, ValueError):
            spec_found = importlib.util.find_spec(mod_name) is not None
        if not spec_found:
            out["error"] = f"ModuleNotFoundError: No module named {mod_name!r}"
            return out
        try:
            m = importlib.import_module(mod_name)
        except Exception as exc:
            out["error"] = f"{type(exc).__name__}: {exc}"[:240]
            return out
    out["importable"] = True
    # Prefer explicit __version__ on mocked/injected modules in sys.modules when no real dist metadata
    # matches, or check distribution metadata first for real installed packages.
    pkg_hint = str(package or mod_name).split("[", 1)[0]
    v_attr = getattr(m, "__version__", None)
    is_real_module = bool(getattr(m, "__file__", None) or getattr(m, "__spec__", None))
    if is_real_module:
        for dn in (pkg_hint, mod_name, mod_name.replace("_", "-")):
            with contextlib.suppress(Exception):
                out["version"] = importlib.metadata.version(dn)
                break
    if not out["version"] and isinstance(v_attr, str) and v_attr.strip():
        out["version"] = v_attr.strip()
    if not out["version"] and not is_real_module:
        # Stub module without __version__ leaves version=None so unit tests injecting minimal fakes work cleanly.
        pass

    lk = str(loader_kind or "")
    if lk == "chronos_v3":
        if hasattr(m, "BaseChronosPipeline"):
            out["loader_matched"] = True
            out["loader_symbol"] = "BaseChronosPipeline"
    elif lk == "chronos_v2":
        for sym in ("Chronos2Pipeline", "BaseChronosPipeline"):
            if hasattr(m, sym):
                out["loader_matched"] = True
                out["loader_symbol"] = sym
                break
    elif lk == "chronos_bolt":
        for sym in ("ChronosBoltPipeline", "BaseChronosPipeline"):
            if hasattr(m, sym):
                out["loader_matched"] = True
                out["loader_symbol"] = sym
                break
    elif lk == "timesfm25":
        cls = getattr(m, "TimesFM_2p5_200M_torch", None)
        if cls is not None:
            out["loader_matched"] = True
            out["loader_symbol"] = "TimesFM_2p5_200M_torch"
            out["xreg_available"] = callable(getattr(cls, "forecast_with_covariates", None))
    elif lk == "tirex2":
        if callable(getattr(m, "load_model", None)) and hasattr(m, "TimeseriesType"):
            out["loader_matched"] = True
            out["loader_symbol"] = "load_model"
    elif lk == "tabicl":
        if hasattr(m, "TabICLRegressor"):
            out["loader_matched"] = True
            out["loader_symbol"] = "TabICLRegressor"
    elif lk == "tabpfn":
        if hasattr(m, "TabPFNRegressor"):
            out["loader_matched"] = True
            out["loader_symbol"] = "TabPFNRegressor"
    elif lk == "granite_ttm":
        out["loader_matched"] = True
        out["loader_symbol"] = "tsfm_public"
    else:
        out["loader_matched"] = True
        out["loader_symbol"] = mod_name
    return out


def evaluate_weight_capability(
    contract: Mapping[str, Any],
    probe_result: Mapping[str, Any] | None,
    *,
    has_weight_files: bool = True,
) -> dict[str, Any]:
    """Evaluate unified capability/version/hardware compatibility for a pretrained weight contract."""

    mod_name = contract.get("companion_module")
    pip_hint = contract.get("companion_package")
    loader_kind = str(contract.get("loader_kind") or "")
    min_ver_raw = contract.get("min_companion_version")
    min_ver = tuple(int(v) for v in min_ver_raw) if isinstance(min_ver_raw, (list, tuple)) and min_ver_raw else None
    min_spec = str(contract.get("min_companion_spec") or "")

    companion_importable: bool | None = None
    companion_version: str | None = None
    companion_error: str | None = None
    loader_matched = False
    loader_symbol: str | None = None
    xreg_available: bool | None = None
    device = "cpu"
    cuda_available = False
    cuda_sm: list[int] | None = None

    if isinstance(probe_result, Mapping):
        if mod_name:
            companion_importable = bool(probe_result.get("importable", False))
            companion_version = str(probe_result["version"]) if probe_result.get("version") else None
            companion_error = str(probe_result["error"])[:240] if probe_result.get("error") else None
            loader_matched = (
                bool(probe_result["loader_matched"])
                if "loader_matched" in probe_result
                else bool(companion_importable)
            )
            loader_symbol = str(probe_result["loader_symbol"]) if probe_result.get("loader_symbol") else None
            if probe_result.get("xreg_available") is not None:
                xreg_available = bool(probe_result["xreg_available"])
        device = str(probe_result.get("device") or "cpu")
        cuda_available = bool(probe_result.get("cuda_available", False))
        raw_sm = probe_result.get("cuda_sm")
        if isinstance(raw_sm, (list, tuple)) and len(raw_sm) == 2:
            cuda_sm = [int(raw_sm[0]), int(raw_sm[1])]

    # Enforce minimum companion version (e.g. chronos-3 requires chronos-forecasting>=3.0, chronos-2 >=2.2).
    version_compatible = True
    version_reason: str | None = None
    if min_ver is not None and companion_importable is True and companion_version:
        parsed_v = parse_version_tuple(companion_version)
        if parsed_v is not None:
            pa, pb = _pad_ver_pair(parsed_v, min_ver)
            if pa < pb:
                version_compatible = False
                min_txt = min_spec or f"{pip_hint or mod_name}>={'.'.join(str(x) for x in min_ver)}"
                version_reason = f"companion_version_too_old:{min_txt} (got {companion_version})"
                loader_matched = False

    eff_known_future_cov = contract.get("supports_known_future_covariates")
    if loader_kind == "timesfm25" and xreg_available is not None:
        eff_known_future_cov = bool(xreg_available)

    device_compatible = True
    device_reason: str | None = None
    if contract.get("cuda_only"):
        if mod_name and companion_importable is not None and not cuda_available:
            device_compatible = False
            device_reason = "cuda_required"
        elif contract.get("min_cuda_sm") and cuda_sm is not None:
            req_sm = tuple(int(v) for v in contract["min_cuda_sm"])
            if tuple(cuda_sm) < req_sm:
                device_compatible = False
                device_reason = f"cuda_sm_below_{req_sm[0]}_{req_sm[1]}"

    blocking_reasons: list[str] = []
    if not has_weight_files:
        blocking_reasons.append("no_weight_files_in_snapshot")
    if contract["bridge_kind"] != "builtin_pretrained":
        blocking_reasons.append(f"bridge_kind={contract['bridge_kind']}:requires_sandbox_py")
    if mod_name and companion_importable is False:
        blocking_reasons.append(f"companion_missing:{pip_hint or mod_name}")
    elif not version_compatible and version_reason:
        blocking_reasons.append(version_reason)
    elif mod_name and companion_importable is True and not loader_matched:
        blocking_reasons.append(f"loader_mismatch:{loader_kind or mod_name}")
    if not device_compatible and device_reason:
        blocking_reasons.append(device_reason)

    invocable_now = bool(
        has_weight_files
        and contract["bridge_kind"] == "builtin_pretrained"
        and (companion_importable is True)
        and version_compatible
        and loader_matched
        and device_compatible
    )

    warning_parts: list[str] = []
    if mod_name and companion_importable is False:
        detail = companion_error or f"module {mod_name!r} not importable"
        warning_parts.append(
            f"Companion framework module {mod_name!r} (pip package {pip_hint!r}) for {contract['repo_id']!r} "
            f"is not importable in model_python ({detail}). "
            f"Weights are available locally, but loading this checkpoint requires installing {pip_hint!r} "
            "without violating protected core ABI constraints, or loading the safetensors weights directly in PyTorch."
        )
    elif not version_compatible and version_reason:
        warning_parts.append(
            f"Companion framework version mismatch for {contract['repo_id']!r}: {version_reason}."
        )
    elif mod_name and companion_importable is True and not loader_matched:
        warning_parts.append(
            f"Companion framework {mod_name!r} is installed, but expected loader for {contract['repo_id']!r} "
            f"({loader_kind}) was not found."
        )
    if not device_compatible and device_reason:
        warning_parts.append(
            f"Device compatibility check failed for {contract['repo_id']!r}: {device_reason} "
            f"(detected device={device}, cuda_sm={cuda_sm})."
        )
    if contract["bridge_kind"] == "unbridged_model_python":
        warning_parts.append(
            f"Weights {contract['repo_id']!r} have no built-in ecogym_models pretrained bridge "
            "(bridge_kind='unbridged_model_python'); template/predictor.py cannot call them directly "
            "without a custom sandbox_py trainer + model_def.py artifact."
        )
    elif contract["bridge_kind"] == "builtin_pretrained" and eff_known_future_cov is False:
        warning_parts.append(
            f"Pretrained weights {contract['repo_id']!r} ({', '.join(contract['model_ids'])}) are univariate-only "
            "(supports_known_future_covariates=False): use as an observational base/residual member alongside "
            "a separate causal control head rather than expecting covariate/action probe sensitivity."
        )

    return {
        "repo_id": contract["repo_id"],
        "bridge_kind": contract["bridge_kind"],
        "family": contract["family"],
        "model_ids": list(contract["model_ids"]),
        "primary_model_id": contract["primary_model_id"],
        "ecogym_models_api": contract["ecogym_models_api"],
        "predictor_invocable": bool(contract["predictor_invocable"]),
        "invocable_now": invocable_now,
        "supports_known_future_covariates": eff_known_future_cov,
        "supports_past_covariates": contract.get("supports_past_covariates"),
        "xreg_available": xreg_available,
        "companion_module": mod_name,
        "companion_package": pip_hint,
        "companion_importable": companion_importable,
        "companion_version": companion_version,
        "companion_error": companion_error,
        "version_compatible": version_compatible,
        "loader_matched": loader_matched,
        "loader_symbol": loader_symbol,
        "device": device,
        "cuda_available": cuda_available,
        "cuda_sm": cuda_sm,
        "device_compatible": device_compatible,
        "blocking_reasons": blocking_reasons,
        "warning": " ".join(warning_parts) if warning_parts else None,
    }


def copy_weight_contracts() -> tuple[tuple[str, dict[str, Any]], ...]:
    """Return a defensive deep copy of ``WEIGHT_EXECUTION_CONTRACTS``."""

    return tuple((k, copy.deepcopy(v)) for k, v in WEIGHT_EXECUTION_CONTRACTS)


__all__ = [
    "COMPANION_IMPORT_PROBE_SCRIPT",
    "COMPILED_POLICY_PROOF_VERSION",
    "OOD_OVERFIT_MAX_BLEND_W",
    "OOD_PRE_TO_UQ_DROP_THRESHOLD",
    "SEVERE_OOD_MIN_EFFECTIVE_BLEND_GAIN",
    "SEVERE_OOD_PRE_TO_UQ_DROP_THRESHOLD",
    "SEVERE_OOD_REL_DROP_RATIO",
    "SEVERE_OOD_REL_PRE_FLOOR",
    "WEIGHT_EXECUTION_CONTRACTS",
    "CompiledPolicyProof",
    "build_sequence_policy_proof",
    "build_tabular_policy_proof",
    "classify_weight_contract",
    "control_blind_enforces_action_policy",
    "copy_weight_contracts",
    "evaluate_artifact_inference_safety",
    "evaluate_weight_capability",
    "extract_compiled_policy_enforced",
    "extract_compiled_policy_proof",
    "parse_version_tuple",
    "probe_companion_in_process",
    "probe_hardware_in_process",
    "version_satisfies_spec",
]
