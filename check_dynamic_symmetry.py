"""
Dynamic left-right mirror-symmetry checker for MuJoCo models.

Assumption
----------
The model's XML left-right mirror is local z -> -z:

    S = diag(1, 1, -1)

Paired names are inferred from "_r" <-> "_l" and "r_" <-> "l_".

The checker:
1. Loads the MuJoCo model.
2. Infers paired 1-DoF joints and the required coordinate sign q_l = sign * q_r.
3. Creates several random but mirror-symmetric states and symmetric controls.
4. Makes joint-equality dependent coordinates consistent when possible.
5. Runs mj_forward and optionally several mj_step calls.
6. Compares:
   - qpos, qvel, qacc
   - qfrc_bias, qfrc_passive, qfrc_actuator, qfrc_constraint
   - actuator_length, actuator_velocity, actuator_force
   - mass-matrix paired blocks RR<->LL and RL<->LR
   - exact root-linear mass-matrix coupling using a world-space 3x3 reflection
   - diagnostic coupling to remaining root/central unpaired DOFs
   - efc_* constraint rows, including J^T*efc_force contribution asymmetry
   - contact-level mirrored pairing using summed J^T*efc_force per contact

Usage
-----
python check_dynamic_symmetry.py path/to/model.xml

Example
-------
python check_dynamic_symmetry.py myo_sim/models/leg/myolegs32_v1.xml \
    --cases 10 --steps 20 --seed 0 --atol 1e-7 --rtol 1e-5
"""

from __future__ import annotations

import re

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np


# XML/local-coordinate mirror used by this model:
# (x, y, z) -> (x, y, -z)
S = np.diag([1.0, 1.0, -1.0])


@dataclass
class JointPair:
    right_name: str
    left_name: str
    right_id: int
    left_id: int
    sign: float       # q_left = sign * q_right
    joint_type: int
    right_qadr: int
    left_qadr: int
    right_dadr: int
    left_dadr: int


@dataclass
class ActuatorPair:
    right_name: str
    left_name: str
    right_id: int
    left_id: int


@dataclass
class ErrorRecord:
    category: str
    name: str
    right: float
    left: float
    expected_left: float
    abs_error: float
    tolerance: float

    @property
    def ratio(self) -> float:
        if self.tolerance <= 0:
            return np.inf if self.abs_error > 0 else 0.0
        return self.abs_error / self.tolerance


@dataclass
class EfcPairDiagnostic:
    right_row: int
    left_row: int
    constraint_type: str
    right_label: str
    left_label: str
    row_sign: float

    jacobian_error: float

    force_right: float
    force_left: float
    force_expected_left: float
    force_error: float

    pos_error: float
    vel_error: float
    aref_error: float
    b_error: float
    diagA_error: float

    qfrc_error: float
    qfrc_worst_joint: str
    qfrc_right: float
    qfrc_left: float
    qfrc_expected_left: float



@dataclass
class ContactPairDiagnostic:
    right_contact: int
    left_contact: int
    right_geoms: str
    left_geoms: str

    position_error: float
    distance_error: float

    right_rows: Tuple[int, ...]
    left_rows: Tuple[int, ...]

    qfrc_error: float
    qfrc_worst_joint: str
    qfrc_right: float
    qfrc_left: float
    qfrc_expected_left: float



def obj_name(model: mujoco.MjModel, objtype, idx: int) -> str:
    name = mujoco.mj_id2name(model, objtype, idx)
    return "" if name is None else name


def counterpart_candidates(name: str) -> List[str]:
    """
    Generate plausible left counterparts for a right-sided name.

    IMPORTANT:
    Do not blindly replace every ``"_r"`` substring.  For example,

        hip_rotation_r

    contains ``"_r"`` both in ``"_rotation"`` and in the actual side marker.
    A blind ``str.replace("_r", "_l")`` would incorrectly create

        hip_lotation_l

    The regex below replaces only side markers where ``_r`` is followed by
    a delimiter (``_``, ``-``, ``.``, ``:``, or end-of-string).

    Examples
    --------
    hip_flexion_r
        -> hip_flexion_l

    hip_rotation_r
        -> hip_rotation_l

    rect_fem_r_rect_fem_r-P3_x
        -> rect_fem_l_rect_fem_l-P3_x

    r_foot_touch
        -> l_foot_touch
    """
    candidates: List[str] = []

    # Prefix-style marker: r_xxx -> l_xxx
    if name.startswith("r_"):
        candidates.append("l_" + name[2:])

    if name.startswith("R_"):
        candidates.append("L_" + name[2:])

    # Embedded/suffix side markers.
    # Replace "_r" only when it is a standalone side token.
    converted_lower = re.sub(r"_r(?=(_|-|\.|:|$))", "_l", name)
    if converted_lower != name:
        candidates.append(converted_lower)

    converted_upper = re.sub(r"_R(?=(_|-|\.|:|$))", "_L", name)
    if converted_upper != name:
        candidates.append(converted_upper)

    # Preserve order, remove duplicates.
    out = []
    seen = set()
    for c in candidates:
        if c != name and c not in seen:
            out.append(c)
            seen.add(c)

    return out


def find_counterpart(name: str, existing_names: set[str]) -> Optional[str]:
    for candidate in counterpart_candidates(name):
        if candidate in existing_names:
            return candidate
    return None


def is_right_name(name: str) -> bool:
    return (
        "_r" in name
        or name.startswith("r_")
        or "_R" in name
        or name.startswith("R_")
    )


def infer_joint_coordinate_sign(
    model: mujoco.MjModel,
    right_id: int,
    left_id: int,
    axis_atol: float = 1e-8,
) -> Optional[float]:
    """
    Infer q_left = sign * q_right.

    For a slide joint, the axis is a polar vector:
        a_mirror = S @ a_right

    For a hinge joint, the axis is an axial vector:
        a_mirror = det(S) * S @ a_right = -S @ a_right

    If the left XML axis points along a_mirror, sign = +1.
    If it points opposite a_mirror, sign = -1.
    """
    jt_r = int(model.jnt_type[right_id])
    jt_l = int(model.jnt_type[left_id])

    if jt_r != jt_l:
        return None

    if jt_r not in (
        int(mujoco.mjtJoint.mjJNT_HINGE),
        int(mujoco.mjtJoint.mjJNT_SLIDE),
    ):
        return None

    ar = np.asarray(model.jnt_axis[right_id], dtype=float)
    al = np.asarray(model.jnt_axis[left_id], dtype=float)

    if jt_r == int(mujoco.mjtJoint.mjJNT_SLIDE):
        mirrored_axis = S @ ar
    else:
        # reflection has det(S) = -1; rotation axis is an axial vector
        mirrored_axis = -S @ ar

    if np.allclose(al, mirrored_axis, atol=axis_atol, rtol=0.0):
        return +1.0

    if np.allclose(al, -mirrored_axis, atol=axis_atol, rtol=0.0):
        return -1.0

    return None


def build_joint_pairs(model: mujoco.MjModel) -> Tuple[List[JointPair], List[str]]:
    names = {
        obj_name(model, mujoco.mjtObj.mjOBJ_JOINT, jid): jid
        for jid in range(model.njnt)
    }
    existing = set(names.keys())

    pairs: List[JointPair] = []
    warnings: List[str] = []

    for rname, rid in names.items():
        if not rname or not is_right_name(rname):
            continue

        lname = find_counterpart(rname, existing)
        if lname is None:
            continue

        lid = names[lname]

        sign = infer_joint_coordinate_sign(model, rid, lid)
        if sign is None:
            warnings.append(
                f"Could not infer joint mirror sign: {rname} <-> {lname}"
            )
            continue

        jt = int(model.jnt_type[rid])
        if jt not in (
            int(mujoco.mjtJoint.mjJNT_HINGE),
            int(mujoco.mjtJoint.mjJNT_SLIDE),
        ):
            continue

        pairs.append(
            JointPair(
                right_name=rname,
                left_name=lname,
                right_id=rid,
                left_id=lid,
                sign=sign,
                joint_type=jt,
                right_qadr=int(model.jnt_qposadr[rid]),
                left_qadr=int(model.jnt_qposadr[lid]),
                right_dadr=int(model.jnt_dofadr[rid]),
                left_dadr=int(model.jnt_dofadr[lid]),
            )
        )

    # sort for stable output
    pairs.sort(key=lambda p: p.right_name)
    return pairs, warnings


def build_actuator_pairs(model: mujoco.MjModel) -> List[ActuatorPair]:
    names = {
        obj_name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid): aid
        for aid in range(model.nu)
    }
    existing = set(names.keys())

    pairs: List[ActuatorPair] = []

    for rname, rid in names.items():
        if not rname or not is_right_name(rname):
            continue

        lname = find_counterpart(rname, existing)
        if lname is None:
            continue

        pairs.append(
            ActuatorPair(
                right_name=rname,
                left_name=lname,
                right_id=rid,
                left_id=names[lname],
            )
        )

    pairs.sort(key=lambda p: p.right_name)
    return pairs


def transformed_left_range_to_right(
    left_range: Sequence[float],
    sign: float,
) -> Tuple[float, float]:
    l0, l1 = map(float, left_range)
    if sign > 0:
        return l0, l1
    return -l1, -l0


def set_random_symmetric_joint_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joint_pairs: Sequence[JointPair],
    rng: np.random.Generator,
    perturb_fraction: float,
    velocity_scale: float,
) -> None:
    """
    Randomize anatomical paired joints while preserving mirror symmetry.

    Auxiliary moving-path-point joints and knee translations are intentionally
    left to equality constraints / qpos0. The primary joint list below is
    specific enough for the current musculoskeletal model family.
    """
    primary_tokens = (
        "hip_flexion",
        "hip_adduction",
        "hip_rotation",
        "knee_angle",
        "ankle_angle",
        "mtp_angle",
    )

    for pair in joint_pairs:
        if not any(token in pair.right_name for token in primary_tokens):
            continue

        r_qadr = pair.right_qadr
        l_qadr = pair.left_qadr

        q0r = float(model.qpos0[r_qadr])

        if bool(model.jnt_limited[pair.right_id]) and bool(
            model.jnt_limited[pair.left_id]
        ):
            rr = np.asarray(model.jnt_range[pair.right_id], dtype=float)
            lr = np.asarray(model.jnt_range[pair.left_id], dtype=float)

            l_as_r_lo, l_as_r_hi = transformed_left_range_to_right(
                lr, pair.sign
            )

            feasible_lo = max(float(rr[0]), l_as_r_lo)
            feasible_hi = min(float(rr[1]), l_as_r_hi)

            if feasible_lo > feasible_hi:
                continue

            span = feasible_hi - feasible_lo

            # Perturb near qpos0, not over the full anatomical range.
            half_width = max(1e-12, perturb_fraction * span)
            lo = max(feasible_lo, q0r - half_width)
            hi = min(feasible_hi, q0r + half_width)

            if lo > hi:
                lo, hi = feasible_lo, feasible_hi

            qr = float(rng.uniform(lo, hi))
        else:
            qr = q0r + float(rng.uniform(-perturb_fraction, perturb_fraction))

        ql = pair.sign * qr

        data.qpos[r_qadr] = qr
        data.qpos[l_qadr] = ql

        vr = float(rng.uniform(-velocity_scale, velocity_scale))
        vl = pair.sign * vr

        data.qvel[pair.right_dadr] = vr
        data.qvel[pair.left_dadr] = vl


def make_equalities_consistent(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> None:
    """
    For <equality><joint ... polycoef="..."> constraints, set q1 and qvel1
    from q2 so the randomized state starts close to the equality manifold.

    MuJoCo joint equality:
        q1 = c0 + c1*q2 + c2*q2^2 + c3*q2^3 + c4*q2^4
    """
    if model.neq == 0:
        return

    eq_joint = int(mujoco.mjtEq.mjEQ_JOINT)

    # A few passes are cheap and handle simple dependency chains.
    for _ in range(3):
        for eid in range(model.neq):
            if int(model.eq_type[eid]) != eq_joint:
                continue

            j1 = int(model.eq_obj1id[eid])
            j2 = int(model.eq_obj2id[eid])

            if j1 < 0 or j2 < 0:
                continue

            jt1 = int(model.jnt_type[j1])
            jt2 = int(model.jnt_type[j2])

            # This helper is only for scalar hinge/slide constraints.
            scalar_types = (
                int(mujoco.mjtJoint.mjJNT_HINGE),
                int(mujoco.mjtJoint.mjJNT_SLIDE),
            )
            if jt1 not in scalar_types or jt2 not in scalar_types:
                continue

            q1adr = int(model.jnt_qposadr[j1])
            q2adr = int(model.jnt_qposadr[j2])
            d1adr = int(model.jnt_dofadr[j1])
            d2adr = int(model.jnt_dofadr[j2])

            q2 = float(data.qpos[q2adr])
            q2dot = float(data.qvel[d2adr])

            c = np.asarray(model.eq_data[eid, :5], dtype=float)

            q1 = (
                c[0]
                + c[1] * q2
                + c[2] * q2**2
                + c[3] * q2**3
                + c[4] * q2**4
            )

            dq1_dq2 = (
                c[1]
                + 2.0 * c[2] * q2
                + 3.0 * c[3] * q2**2
                + 4.0 * c[4] * q2**3
            )

            data.qpos[q1adr] = q1
            data.qvel[d1adr] = dq1_dq2 * q2dot


def set_random_symmetric_controls(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    actuator_pairs: Sequence[ActuatorPair],
    rng: np.random.Generator,
    ctrl_fraction: float,
) -> None:
    data.ctrl[:] = 0.0

    for pair in actuator_pairs:
        ar = pair.right_id
        al = pair.left_id

        # Find a common control interval.
        if bool(model.actuator_ctrllimited[ar]) and bool(
            model.actuator_ctrllimited[al]
        ):
            rr = np.asarray(model.actuator_ctrlrange[ar], dtype=float)
            lr = np.asarray(model.actuator_ctrlrange[al], dtype=float)

            lo = max(float(rr[0]), float(lr[0]))
            hi = min(float(rr[1]), float(lr[1]))

            if lo > hi:
                continue

            # For muscles this normally becomes [0, ctrl_fraction].
            upper = lo + ctrl_fraction * (hi - lo)
            u = float(rng.uniform(lo, upper))
        else:
            u = float(rng.uniform(0.0, ctrl_fraction))

        data.ctrl[ar] = u
        data.ctrl[al] = u


def compare_scalar(
    records: List[ErrorRecord],
    category: str,
    name: str,
    right: float,
    left: float,
    sign: float,
    atol: float,
    rtol: float,
) -> None:
    expected_left = sign * right
    abs_error = abs(left - expected_left)
    tolerance = atol + rtol * max(abs(left), abs(expected_left), 1.0)

    if abs_error > tolerance:
        records.append(
            ErrorRecord(
                category=category,
                name=name,
                right=right,
                left=left,
                expected_left=expected_left,
                abs_error=abs_error,
                tolerance=tolerance,
            )
        )



def full_mass_matrix(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> np.ndarray:
    """Expand MuJoCo's packed qM into a full nv x nv mass matrix."""
    M = np.zeros((model.nv, model.nv), dtype=float)
    mujoco.mj_fullM(model, data, M)
    return M


def build_dof_labels(model: mujoco.MjModel) -> List[str]:
    """Create readable labels for generalized-velocity DOFs."""
    labels = [f"dof[{i}]" for i in range(model.nv)]

    for jid in range(model.njnt):
        name = obj_name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if not name:
            name = f"joint[{jid}]"

        dadr = int(model.jnt_dofadr[jid])
        jt = int(model.jnt_type[jid])

        if jt == int(mujoco.mjtJoint.mjJNT_FREE):
            suffixes = (
                "lin_x(global)",
                "lin_y(global)",
                "lin_z(global)",
                "ang_x(local)",
                "ang_y(local)",
                "ang_z(local)",
            )
        elif jt == int(mujoco.mjtJoint.mjJNT_BALL):
            suffixes = (
                "ang_x(local)",
                "ang_y(local)",
                "ang_z(local)",
            )
        else:
            suffixes = ("",)

        for k, suffix in enumerate(suffixes):
            if dadr + k >= model.nv:
                break
            labels[dadr + k] = name if not suffix else f"{name}.{suffix}"

    return labels


def mass_matrix_paired_block_errors(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joint_pairs: Sequence[JointPair],
    atol: float,
    rtol: float,
) -> Tuple[List[ErrorRecord], Dict[str, float]]:
    """
    Strict mass-matrix symmetry check using only known L/R scalar joint pairs.

    For q_L = s*q_R, mirror symmetry requires:

        M[L_i, L_j] = s_i*s_j*M[R_i, R_j]

    and

        M[L_i, R_j] = s_i*s_j*M[R_i, L_j].

    Because this check uses only known paired DOFs, it does not depend on
    assumptions about the free-root coordinate frame.
    """
    M = full_mass_matrix(model, data)
    errors: List[ErrorRecord] = []

    max_rr_ll = 0.0
    max_rl_lr = 0.0

    for pi in joint_pairs:
        ri = pi.right_dadr
        li = pi.left_dadr

        for pj in joint_pairs:
            rj = pj.right_dadr
            lj = pj.left_dadr
            sign = pi.sign * pj.sign

            # RR <-> LL
            rr = float(M[ri, rj])
            ll = float(M[li, lj])
            expected_ll = sign * rr
            err = abs(ll - expected_ll)
            max_rr_ll = max(max_rr_ll, err)

            tol = atol + rtol * max(abs(ll), abs(expected_ll), 1.0)
            if err > tol:
                errors.append(
                    ErrorRecord(
                        category="M_RR_LL",
                        name=f"{pi.right_name} | {pj.right_name}",
                        right=rr,
                        left=ll,
                        expected_left=expected_ll,
                        abs_error=err,
                        tolerance=tol,
                    )
                )

            # RL <-> LR
            rl = float(M[ri, lj])
            lr = float(M[li, rj])
            expected_lr = sign * rl
            err = abs(lr - expected_lr)
            max_rl_lr = max(max_rl_lr, err)

            tol = atol + rtol * max(abs(lr), abs(expected_lr), 1.0)
            if err > tol:
                errors.append(
                    ErrorRecord(
                        category="M_RL_LR",
                        name=f"{pi.right_name} | {pj.right_name}",
                        right=rl,
                        left=lr,
                        expected_left=expected_lr,
                        abs_error=err,
                        tolerance=tol,
                    )
                )

    return errors, {
        "M_RR_LL": max_rr_ll,
        "M_RL_LR": max_rl_lr,
    }



def estimate_world_mirror_matrix(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Estimate the left-right reflection in WORLD coordinates.

    The model's XML/local mirror is z -> -z, but the floating root can rotate
    that local mirror plane relative to the world axes.  Therefore root linear
    DOFs must not be checked as independent +/- x/y/z components.

    We estimate the current world-space mirror-plane normal from a known
    left/right body pair.  For a mirror pair,

        n ∝ p_right - p_left

    and the 3D reflection (Householder) matrix is

        H = I - 2 n n^T.

    Preferred pair: femur_r <-> femur_l.
    Fallback: the first usable mirrored body pair with non-zero separation.
    """
    body_names = {
        obj_name(model, mujoco.mjtObj.mjOBJ_BODY, bid): bid
        for bid in range(model.nbody)
    }
    existing = set(body_names.keys())

    candidates: List[Tuple[str, str]] = []

    # Stable preferred anatomical pair.
    if "femur_r" in existing and "femur_l" in existing:
        candidates.append(("femur_r", "femur_l"))

    # Fallback pairs inferred from names.
    for rname in sorted(existing):
        if not rname or not is_right_name(rname):
            continue
        lname = find_counterpart(rname, existing)
        if lname is None:
            continue
        pair = (rname, lname)
        if pair not in candidates:
            candidates.append(pair)

    for rname, lname in candidates:
        rid = body_names[rname]
        lid = body_names[lname]

        delta = np.asarray(data.xpos[rid] - data.xpos[lid], dtype=float)
        norm = float(np.linalg.norm(delta))

        if norm <= 1e-12:
            continue

        n = delta / norm
        H = np.eye(3, dtype=float) - 2.0 * np.outer(n, n)

        return H, n, f"{rname} <-> {lname}"

    raise RuntimeError(
        "Could not estimate world mirror plane: no usable left/right body pair."
    )


def find_free_joint(
    model: mujoco.MjModel,
    preferred_name: str = "root",
) -> Optional[int]:
    """Return the preferred/root free-joint id, or the first free joint."""
    preferred_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        preferred_name,
    )
    if (
        preferred_id >= 0
        and int(model.jnt_type[preferred_id])
        == int(mujoco.mjtJoint.mjJNT_FREE)
    ):
        return int(preferred_id)

    for jid in range(model.njnt):
        if int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE):
            return jid

    return None


def mass_matrix_root_linear_coupling_errors(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joint_pairs: Sequence[JointPair],
    atol: float,
    rtol: float,
) -> Tuple[List[ErrorRecord], Dict[str, float], Dict[str, object]]:
    """
    Check paired-joint coupling to the FREE ROOT'S LINEAR DOFs using the
    full world-space 3x3 reflection H.

    MuJoCo free-joint linear velocity DOFs are expressed in the global frame.
    If a paired scalar coordinate obeys

        q_L = s_i q_R

    and world linear velocity mirrors as

        v'_root = H v_root,

    then mass-matrix symmetry requires

        M[L_i, root_lin] = s_i * M[R_i, root_lin] @ H.

    We also check the transposed block.  Since M is symmetric and H is
    symmetric, this is redundant mathematically but useful diagnostically.
    """
    errors: List[ErrorRecord] = []

    free_jid = find_free_joint(model)
    if free_jid is None:
        return errors, {
            "M_root_linear": 0.0,
            "M_root_linear_transpose": 0.0,
        }, {
            "available": False,
            "reason": "no free joint",
        }

    root_dadr = int(model.jnt_dofadr[free_jid])
    root_slice = slice(root_dadr, root_dadr + 3)

    H, normal, source_pair = estimate_world_mirror_matrix(model, data)
    M = full_mass_matrix(model, data)

    max_row_error = 0.0
    max_col_error = 0.0

    # Store the largest vector mismatch for informative output.
    worst_name = ""
    worst_actual = np.zeros(3, dtype=float)
    worst_expected = np.zeros(3, dtype=float)
    worst_vector_error = np.zeros(3, dtype=float)

    for p in joint_pairs:
        r = p.right_dadr
        l = p.left_dadr

        right_row = np.asarray(M[r, root_slice], dtype=float)
        left_row = np.asarray(M[l, root_slice], dtype=float)

        expected_left_row = p.sign * (right_row @ H)
        diff = left_row - expected_left_row

        row_err = float(np.max(np.abs(diff)))
        max_row_error = max(max_row_error, row_err)

        if row_err > float(np.max(np.abs(worst_vector_error))):
            worst_name = p.right_name
            worst_actual = left_row.copy()
            worst_expected = expected_left_row.copy()
            worst_vector_error = diff.copy()

        for axis_idx, axis_name in enumerate(("x", "y", "z")):
            actual = float(left_row[axis_idx])
            expected = float(expected_left_row[axis_idx])
            err = abs(actual - expected)
            tol = atol + rtol * max(abs(actual), abs(expected), 1.0)

            if err > tol:
                errors.append(
                    ErrorRecord(
                        category="M_ROOT_LIN",
                        name=f"{p.right_name} | root.{axis_name}",
                        right=float(right_row[axis_idx]),
                        left=actual,
                        expected_left=expected,
                        abs_error=err,
                        tolerance=tol,
                    )
                )

        # Transposed block:
        # M[root_lin, L] = H @ M[root_lin, R] * s
        right_col = np.asarray(M[root_slice, r], dtype=float)
        left_col = np.asarray(M[root_slice, l], dtype=float)

        expected_left_col = H @ right_col * p.sign
        col_err = float(np.max(np.abs(left_col - expected_left_col)))
        max_col_error = max(max_col_error, col_err)

    info: Dict[str, object] = {
        "available": True,
        "free_joint": obj_name(
            model, mujoco.mjtObj.mjOBJ_JOINT, free_jid
        ),
        "root_dadr": root_dadr,
        "source_pair": source_pair,
        "normal": normal,
        "H": H,
        "worst_joint": worst_name,
        "worst_actual": worst_actual,
        "worst_expected": worst_expected,
        "worst_error_vector": worst_vector_error,
    }

    return errors, {
        "M_root_linear": max_row_error,
        "M_root_linear_transpose": max_col_error,
    }, info


def mass_matrix_unpaired_coupling_diagnostics(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joint_pairs: Sequence[JointPair],
    atol: float,
    rtol: float,
) -> Tuple[Dict[str, Tuple[float, float, float]], float, float]:
    """
    Diagnostic-only check for paired-DOF coupling to remaining unpaired DOFs.

    Root LINEAR DOFs are excluded here because they are checked rigorously by
    ``mass_matrix_root_linear_coupling_errors`` using a full 3x3 world-space
    Householder reflection.

    Remaining unpaired scalar DOFs are still fitted with t_k = +/-1:

        M[L_i, k] ~= s_i * t_k * M[R_i, k].

    Root ANGULAR free-joint DOFs remain diagnostic-only because MuJoCo stores
    them in the local body frame; in general their mirror transform is a full
    3x3 mapping, not necessarily independent +/- signs.
    """
    M = full_mass_matrix(model, data)
    labels = build_dof_labels(model)

    paired_dofs = set()
    for p in joint_pairs:
        paired_dofs.add(p.right_dadr)
        paired_dofs.add(p.left_dadr)

    free_jid = find_free_joint(model)
    root_linear_dofs = set()

    H_root = None
    root_dadr = None

    if free_jid is not None:
        root_dadr = int(model.jnt_dofadr[free_jid])
        root_linear_dofs = {
            root_dadr,
            root_dadr + 1,
            root_dadr + 2,
        }

        try:
            H_root, _, _ = estimate_world_mirror_matrix(model, data)
        except RuntimeError:
            H_root = None

    unpaired_dofs = [
        i
        for i in range(model.nv)
        if i not in paired_dofs and i not in root_linear_dofs
    ]

    diagnostics: Dict[str, Tuple[float, float, float]] = {}
    inferred_signs: Dict[int, float] = {}
    max_best_abs = 0.0

    for k in unpaired_dofs:
        choices = []

        for t in (+1.0, -1.0):
            residuals = []
            ratios = []

            for p in joint_pairs:
                right = float(M[p.right_dadr, k])
                left = float(M[p.left_dadr, k])
                expected = p.sign * t * right

                err = abs(left - expected)
                tol = atol + rtol * max(abs(left), abs(expected), 1.0)

                residuals.append(err)
                ratios.append(err / tol if tol > 0 else np.inf)

            l2 = float(np.linalg.norm(residuals))
            max_abs = max(residuals, default=0.0)
            max_ratio = max(ratios, default=0.0)
            choices.append((l2, t, max_abs, max_ratio))

        _, best_t, best_abs, best_ratio = min(
            choices, key=lambda item: item[0]
        )

        inferred_signs[k] = best_t
        diagnostics[labels[k]] = (best_t, best_abs, best_ratio)
        max_best_abs = max(max_best_abs, best_abs)

    # Diagnostic generalized-velocity mirror map.
    T = np.zeros((model.nv, model.nv), dtype=float)

    # Known paired scalar joints.
    for p in joint_pairs:
        T[p.left_dadr, p.right_dadr] = p.sign
        T[p.right_dadr, p.left_dadr] = p.sign

    # Exact world-space transformation for root linear velocity.
    if (
        root_dadr is not None
        and H_root is not None
    ):
        T[
            root_dadr:root_dadr + 3,
            root_dadr:root_dadr + 3,
        ] = H_root

    # Remaining unpaired coordinates: diagnostic inferred +/-.
    for k in unpaired_dofs:
        T[k, k] = inferred_signs[k]

    full_residual = T.T @ M @ T - M
    max_full_residual = float(np.max(np.abs(full_residual)))

    return diagnostics, max_best_abs, max_full_residual


def constraint_type_name(value: int) -> str:
    """Human-readable mjtConstraint name, robust across MuJoCo versions."""
    mapping = {
        int(mujoco.mjtConstraint.mjCNSTR_EQUALITY): "EQUALITY",
        int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF): "FRICTION_DOF",
        int(mujoco.mjtConstraint.mjCNSTR_FRICTION_TENDON): "FRICTION_TENDON",
        int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT): "LIMIT_JOINT",
        int(mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON): "LIMIT_TENDON",
        int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS): "CONTACT_FRICTIONLESS",
        int(mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL): "CONTACT_PYRAMIDAL",
        int(mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC): "CONTACT_ELLIPTIC",
    }
    return mapping.get(int(value), f"TYPE_{int(value)}")


def eq_type_name(value: int) -> str:
    mapping = {}
    for attr in (
        "mjEQ_CONNECT",
        "mjEQ_WELD",
        "mjEQ_JOINT",
        "mjEQ_TENDON",
        "mjEQ_FLEX",
        "mjEQ_DISTANCE",
    ):
        if hasattr(mujoco.mjtEq, attr):
            mapping[int(getattr(mujoco.mjtEq, attr))] = attr.replace("mjEQ_", "")
    return mapping.get(int(value), f"EQTYPE_{int(value)}")


def efc_jacobian_row(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    row: int,
) -> np.ndarray:
    """
    Return one constraint Jacobian row as a dense nv-vector.

    Handles both dense and sparse MuJoCo Jacobian storage.
    """
    nefc = int(data.nefc)
    if row < 0 or row >= nefc:
        raise IndexError(f"efc row {row} outside [0, {nefc})")

    raw = np.asarray(data.efc_J)

    # Python bindings may expose a 2D dense view.
    if raw.ndim == 2:
        return np.asarray(raw[row, :model.nv], dtype=float).copy()

    flat = raw.reshape(-1)

    # Dense 1D storage.
    if flat.size == nefc * model.nv:
        return np.asarray(
            flat.reshape(nefc, model.nv)[row],
            dtype=float,
        ).copy()

    # Sparse CSR-like row storage.
    if not all(
        hasattr(data, name)
        for name in (
            "efc_J_rownnz",
            "efc_J_rowadr",
            "efc_J_colind",
        )
    ):
        raise RuntimeError(
            "efc_J appears sparse, but sparse row metadata is unavailable."
        )

    nnz = int(data.efc_J_rownnz[row])
    adr = int(data.efc_J_rowadr[row])

    out = np.zeros(model.nv, dtype=float)
    if nnz <= 0:
        return out

    cols = np.asarray(data.efc_J_colind[adr:adr + nnz], dtype=int)
    vals = np.asarray(flat[adr:adr + nnz], dtype=float)
    out[cols] = vals
    return out


def safe_efc_scalar(
    data: mujoco.MjData,
    field: str,
    row: int,
    default: float = np.nan,
) -> float:
    """Read an efc scalar field when available in the installed MuJoCo."""
    if not hasattr(data, field):
        return default

    arr = np.asarray(getattr(data, field)).reshape(-1)
    if row < 0 or row >= arr.size:
        return default

    return float(arr[row])


def safe_efc_int(
    data: mujoco.MjData,
    field: str,
    row: int,
    default: int = -1,
) -> int:
    if not hasattr(data, field):
        return default

    arr = np.asarray(getattr(data, field)).reshape(-1)
    if row < 0 or row >= arr.size:
        return default

    return int(arr[row])


def joint_name_from_dof(
    model: mujoco.MjModel,
    dof_id: int,
) -> str:
    if hasattr(model, "dof_jntid"):
        jid = int(model.dof_jntid[dof_id])
        return obj_name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
    return f"dof[{dof_id}]"


def efc_constraint_label(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    efc_type: int,
    object_id: int,
) -> str:
    """Describe the model/contact object referenced by efc_type + efc_id."""
    ctype = int(efc_type)

    if ctype == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY):
        if object_id < 0 or object_id >= model.neq:
            return f"equality[{object_id}]"

        etype = int(model.eq_type[object_id])
        etype_text = eq_type_name(etype)
        eqname = obj_name(model, mujoco.mjtObj.mjOBJ_EQUALITY, object_id)
        prefix = f"eq[{object_id}]"
        if eqname:
            prefix += f":{eqname}"

        if hasattr(mujoco.mjtEq, "mjEQ_JOINT") and (
            etype == int(mujoco.mjtEq.mjEQ_JOINT)
        ):
            j1 = int(model.eq_obj1id[object_id])
            j2 = int(model.eq_obj2id[object_id])
            n1 = obj_name(model, mujoco.mjtObj.mjOBJ_JOINT, j1)
            n2 = (
                obj_name(model, mujoco.mjtObj.mjOBJ_JOINT, j2)
                if j2 >= 0
                else "-"
            )
            return f"{prefix} {etype_text} {n1} <- {n2}"

        if hasattr(mujoco.mjtEq, "mjEQ_TENDON") and (
            etype == int(mujoco.mjtEq.mjEQ_TENDON)
        ):
            t1 = int(model.eq_obj1id[object_id])
            t2 = int(model.eq_obj2id[object_id])
            n1 = obj_name(model, mujoco.mjtObj.mjOBJ_TENDON, t1)
            n2 = (
                obj_name(model, mujoco.mjtObj.mjOBJ_TENDON, t2)
                if t2 >= 0
                else "-"
            )
            return f"{prefix} {etype_text} {n1} <- {n2}"

        return f"{prefix} {etype_text}"

    if ctype == int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT):
        return (
            "joint-limit "
            + obj_name(model, mujoco.mjtObj.mjOBJ_JOINT, object_id)
        )

    if ctype == int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF):
        return "dof-friction " + joint_name_from_dof(model, object_id)

    if ctype in (
        int(mujoco.mjtConstraint.mjCNSTR_FRICTION_TENDON),
        int(mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON),
    ):
        return obj_name(model, mujoco.mjtObj.mjOBJ_TENDON, object_id)

    if ctype in (
        int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS),
        int(mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL),
        int(mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC),
    ):
        # efc_id is a contact id for contact rows.
        return f"contact[{object_id}]"

    return f"id={object_id}"


def build_equality_counterparts(
    model: mujoco.MjModel,
    joint_pairs: Sequence[JointPair],
) -> Dict[int, int]:
    """
    Build right equality-id -> left equality-id map for JOINT equalities.

    This model primarily uses scalar joint equalities for moving path points,
    so these are the most important efc equality rows for the present diagnosis.
    """
    if not hasattr(mujoco.mjtEq, "mjEQ_JOINT"):
        return {}

    eq_joint = int(mujoco.mjtEq.mjEQ_JOINT)

    right_to_left_joint = {
        p.right_id: p.left_id
        for p in joint_pairs
    }

    eq_index: Dict[Tuple[int, int, int], int] = {}
    for eqid in range(model.neq):
        etype = int(model.eq_type[eqid])
        o1 = int(model.eq_obj1id[eqid])
        o2 = int(model.eq_obj2id[eqid])
        eq_index[(etype, o1, o2)] = eqid

    out: Dict[int, int] = {}

    for eqid in range(model.neq):
        etype = int(model.eq_type[eqid])
        if etype != eq_joint:
            continue

        o1 = int(model.eq_obj1id[eqid])
        o2 = int(model.eq_obj2id[eqid])

        if o1 not in right_to_left_joint:
            continue

        l1 = right_to_left_joint[o1]

        if o2 >= 0:
            if o2 not in right_to_left_joint:
                continue
            l2 = right_to_left_joint[o2]
        else:
            l2 = o2

        target = eq_index.get((etype, l1, l2))
        if target is not None:
            out[eqid] = target

    return out


def build_tendon_counterparts(
    model: mujoco.MjModel,
) -> Dict[int, int]:
    names = {
        obj_name(model, mujoco.mjtObj.mjOBJ_TENDON, tid): tid
        for tid in range(model.ntendon)
    }
    existing = set(names.keys())

    out: Dict[int, int] = {}
    for rname, rid in names.items():
        if not rname or not is_right_name(rname):
            continue
        lname = find_counterpart(rname, existing)
        if lname is not None:
            out[rid] = names[lname]

    return out


def infer_efc_row_sign_and_jacobian_error(
    Jr: np.ndarray,
    Jl: np.ndarray,
    joint_pairs: Sequence[JointPair],
) -> Tuple[float, float]:
    """
    Infer whether the left scalar constraint row equals +mirror(right) or
    -mirror(right), using known paired scalar joint DOFs.

    Multiplying an equality/limit row and its multiplier by -1 represents the
    same generalized constraint force, so row orientation must be inferred.
    """
    candidates = []

    for sigma in (+1.0, -1.0):
        residuals = []

        for p in joint_pairs:
            residuals.append(
                float(
                    Jl[p.left_dadr]
                    - sigma * p.sign * Jr[p.right_dadr]
                )
            )
            residuals.append(
                float(
                    Jl[p.right_dadr]
                    - sigma * p.sign * Jr[p.left_dadr]
                )
            )

        vec = np.asarray(residuals, dtype=float)
        candidates.append(
            (
                float(np.linalg.norm(vec)),
                sigma,
                float(np.max(np.abs(vec))) if vec.size else 0.0,
            )
        )

    _, best_sigma, max_err = min(candidates, key=lambda x: x[0])
    return best_sigma, max_err


def efc_row_pair_diagnostic(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joint_pairs: Sequence[JointPair],
    right_row: int,
    left_row: int,
) -> EfcPairDiagnostic:
    etype = int(data.efc_type[right_row])
    rid = int(data.efc_id[right_row])
    lid = int(data.efc_id[left_row])

    Jr = efc_jacobian_row(model, data, right_row)
    Jl = efc_jacobian_row(model, data, left_row)

    sigma, Jerr = infer_efc_row_sign_and_jacobian_error(
        Jr, Jl, joint_pairs
    )

    force_r = safe_efc_scalar(data, "efc_force", right_row, 0.0)
    force_l = safe_efc_scalar(data, "efc_force", left_row, 0.0)
    force_expected = sigma * force_r
    force_error = abs(force_l - force_expected)

    def signed_field_error(field: str) -> float:
        vr = safe_efc_scalar(data, field, right_row)
        vl = safe_efc_scalar(data, field, left_row)
        if np.isnan(vr) or np.isnan(vl):
            return np.nan
        return abs(vl - sigma * vr)

    def unsigned_field_error(field: str) -> float:
        vr = safe_efc_scalar(data, field, right_row)
        vl = safe_efc_scalar(data, field, left_row)
        if np.isnan(vr) or np.isnan(vl):
            return np.nan
        return abs(vl - vr)

    # Each row's generalized-force contribution is J^T * lambda.
    g_r = Jr * force_r
    g_l = Jl * force_l

    max_qfrc_err = 0.0
    worst_joint = ""
    worst_r = 0.0
    worst_l = 0.0
    worst_expected = 0.0

    for p in joint_pairs:
        # Right row contribution mirrored to the left paired DOF.
        expected_l = p.sign * float(g_r[p.right_dadr])
        actual_l = float(g_l[p.left_dadr])
        err = abs(actual_l - expected_l)

        if err > max_qfrc_err:
            max_qfrc_err = err
            worst_joint = p.right_name
            worst_r = float(g_r[p.right_dadr])
            worst_l = actual_l
            worst_expected = expected_l

        # Also catch rows that couple to the opposite side.
        expected_r = p.sign * float(g_r[p.left_dadr])
        actual_r = float(g_l[p.right_dadr])
        err2 = abs(actual_r - expected_r)

        if err2 > max_qfrc_err:
            max_qfrc_err = err2
            worst_joint = f"{p.right_name} (cross)"
            worst_r = float(g_r[p.left_dadr])
            worst_l = actual_r
            worst_expected = expected_r

    return EfcPairDiagnostic(
        right_row=right_row,
        left_row=left_row,
        constraint_type=constraint_type_name(etype),
        right_label=efc_constraint_label(model, data, etype, rid),
        left_label=efc_constraint_label(model, data, etype, lid),
        row_sign=sigma,
        jacobian_error=Jerr,
        force_right=force_r,
        force_left=force_l,
        force_expected_left=force_expected,
        force_error=force_error,
        pos_error=signed_field_error("efc_pos"),
        vel_error=signed_field_error("efc_vel"),
        aref_error=signed_field_error("efc_aref"),
        b_error=signed_field_error("efc_b"),
        diagA_error=unsigned_field_error("efc_diagA"),
        qfrc_error=max_qfrc_err,
        qfrc_worst_joint=worst_joint,
        qfrc_right=worst_r,
        qfrc_left=worst_l,
        qfrc_expected_left=worst_expected,
    )



def geom_name(
    model: mujoco.MjModel,
    geom_id: int,
) -> str:
    if geom_id < 0:
        return f"geom[{geom_id}]"
    name = obj_name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
    return name if name else f"geom[{geom_id}]"


def build_geom_mirror_map(
    model: mujoco.MjModel,
) -> Dict[int, int]:
    """
    Map each geom id to its mirrored counterpart when a left/right name pair
    exists.  Central/unpaired geoms map to themselves.
    """
    names = {
        obj_name(model, mujoco.mjtObj.mjOBJ_GEOM, gid): gid
        for gid in range(model.ngeom)
    }
    existing = set(names.keys())

    mirror = {gid: gid for gid in range(model.ngeom)}

    # Right -> left.
    for rname, rid in names.items():
        if not rname or not is_right_name(rname):
            continue
        lname = find_counterpart(rname, existing)
        if lname is None:
            continue
        lid = names[lname]
        mirror[rid] = lid
        mirror[lid] = rid

    return mirror


def contact_geom_ids(
    contact,
) -> Tuple[int, int]:
    """Version-robust contact geom-id access."""
    if hasattr(contact, "geom"):
        g = np.asarray(contact.geom).reshape(-1)
        if g.size >= 2:
            return int(g[0]), int(g[1])

    # Older aliases.
    return int(contact.geom1), int(contact.geom2)


def active_contact_row_groups(
    data: mujoco.MjData,
) -> Dict[int, List[int]]:
    """
    Return contact id -> active EFC row ids.

    For contact constraint rows MuJoCo stores efc_id as the index into
    data.contact.  Pyramidal contacts can occupy multiple scalar rows.
    """
    contact_types = {
        int(mujoco.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS),
        int(mujoco.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL),
        int(mujoco.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC),
    }

    groups: Dict[int, List[int]] = {}

    for row in range(int(data.nefc)):
        ctype = int(data.efc_type[row])
        if ctype not in contact_types:
            continue

        cid = int(data.efc_id[row])
        groups.setdefault(cid, []).append(row)

    return groups


def contact_generalized_force(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    rows: Sequence[int],
) -> np.ndarray:
    """
    Sum J_i^T * lambda_i over all scalar rows belonging to one contact.

    This is invariant to how a pyramidal friction cone chooses/orders its
    redundant edge rows, so it is safer than pairing individual contact rows.
    """
    out = np.zeros(model.nv, dtype=float)

    for row in rows:
        J = efc_jacobian_row(model, data, int(row))
        lam = safe_efc_scalar(data, "efc_force", int(row), 0.0)
        out += J * lam

    return out


def world_mirror_plane_from_body_pair(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """
    Return (H, normal, point_on_plane, source_pair).

    Uses the same anatomical pairing principle as estimate_world_mirror_matrix,
    but also returns a point on the mirror plane so contact POSITIONS can be
    reflected affinely:

        p_mirror = c + H @ (p - c)
    """
    body_names = {
        obj_name(model, mujoco.mjtObj.mjOBJ_BODY, bid): bid
        for bid in range(model.nbody)
    }
    existing = set(body_names.keys())

    candidates: List[Tuple[str, str]] = []

    if "femur_r" in existing and "femur_l" in existing:
        candidates.append(("femur_r", "femur_l"))

    for rname in sorted(existing):
        if not rname or not is_right_name(rname):
            continue
        lname = find_counterpart(rname, existing)
        if lname is None:
            continue
        pair = (rname, lname)
        if pair not in candidates:
            candidates.append(pair)

    for rname, lname in candidates:
        rid = body_names[rname]
        lid = body_names[lname]

        pr = np.asarray(data.xpos[rid], dtype=float)
        pl = np.asarray(data.xpos[lid], dtype=float)

        delta = pr - pl
        norm = float(np.linalg.norm(delta))
        if norm <= 1e-12:
            continue

        n = delta / norm
        c = 0.5 * (pr + pl)
        H = np.eye(3, dtype=float) - 2.0 * np.outer(n, n)

        return H, n, c, f"{rname} <-> {lname}"

    raise RuntimeError(
        "Could not estimate world mirror plane for contact pairing."
    )


def mirrored_contact_geom_key(
    geom_pair: Tuple[int, int],
    geom_mirror: Dict[int, int],
) -> Tuple[int, int]:
    """
    Mirror a contact's two geom ids and canonicalize order, since collision
    detection may list the two geoms in either order.
    """
    g0, g1 = geom_pair
    mg0 = geom_mirror.get(g0, g0)
    mg1 = geom_mirror.get(g1, g1)
    return tuple(sorted((mg0, mg1)))


def contact_geom_key(
    geom_pair: Tuple[int, int],
) -> Tuple[int, int]:
    return tuple(sorted(geom_pair))


def is_right_contact_geom_pair(
    model: mujoco.MjModel,
    geom_pair: Tuple[int, int],
) -> bool:
    """
    True when the pair contains a right-sided geom and no left-sided geom.
    Central platform/floor geoms are allowed as the other member.
    """
    names = [geom_name(model, gid) for gid in geom_pair]

    has_right = any(is_right_name(name) for name in names)

    # A left marker is detected by asking whether converting l->r would change
    # the name under the same side-token rules.
    def is_left_name_local(name: str) -> bool:
        if name.startswith("l_") or name.startswith("L_"):
            return True
        if re.search(r"_l(?=(_|-|\.|:|$))", name):
            return True
        if re.search(r"_L(?=(_|-|\.|:|$))", name):
            return True
        return False

    has_left = any(is_left_name_local(name) for name in names)
    return has_right and not has_left


def pair_active_contacts(
    model: mujoco.MjModel,
    data: mujoco.MjData,
) -> Tuple[List[Tuple[int, int]], List[int]]:
    """
    Pair active right/left contacts by mirrored geom pair and nearest mirrored
    world contact position.

    Returns
    -------
    pairs:
        list of (right_contact_id, left_contact_id)

    unpaired:
        active contact ids not matched.
    """
    row_groups = active_contact_row_groups(data)
    active_ids = sorted(
        cid
        for cid in row_groups
        if 0 <= cid < int(data.ncon)
    )

    geom_mirror = build_geom_mirror_map(model)
    H, _, center, _ = world_mirror_plane_from_body_pair(model, data)

    geom_pairs = {
        cid: contact_geom_ids(data.contact[cid])
        for cid in active_ids
    }

    by_key: Dict[Tuple[int, int], List[int]] = {}
    for cid in active_ids:
        by_key.setdefault(
            contact_geom_key(geom_pairs[cid]),
            [],
        ).append(cid)

    pairs: List[Tuple[int, int]] = []
    used = set()

    for rcid in active_ids:
        if rcid in used:
            continue

        rg = geom_pairs[rcid]
        if not is_right_contact_geom_pair(model, rg):
            continue

        target_key = mirrored_contact_geom_key(rg, geom_mirror)
        candidates = [
            cid
            for cid in by_key.get(target_key, [])
            if cid not in used and cid != rcid
        ]

        if not candidates:
            continue

        rp = np.asarray(data.contact[rcid].pos, dtype=float)
        expected_lp = center + H @ (rp - center)

        lcid = min(
            candidates,
            key=lambda cid: float(
                np.linalg.norm(
                    np.asarray(data.contact[cid].pos, dtype=float)
                    - expected_lp
                )
            ),
        )

        pairs.append((rcid, lcid))
        used.add(rcid)
        used.add(lcid)

    unpaired = [
        cid
        for cid in active_ids
        if cid not in used
    ]

    return pairs, unpaired


def contact_pair_diagnostic(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joint_pairs: Sequence[JointPair],
    right_contact: int,
    left_contact: int,
) -> ContactPairDiagnostic:
    row_groups = active_contact_row_groups(data)
    rrows = tuple(row_groups.get(right_contact, []))
    lrows = tuple(row_groups.get(left_contact, []))

    H, _, center, _ = world_mirror_plane_from_body_pair(model, data)

    cr = data.contact[right_contact]
    cl = data.contact[left_contact]

    rg = contact_geom_ids(cr)
    lg = contact_geom_ids(cl)

    rp = np.asarray(cr.pos, dtype=float)
    lp = np.asarray(cl.pos, dtype=float)
    expected_lp = center + H @ (rp - center)

    position_error = float(np.linalg.norm(lp - expected_lp))
    distance_error = abs(float(cl.dist) - float(cr.dist))

    gr = contact_generalized_force(model, data, rrows)
    gl = contact_generalized_force(model, data, lrows)

    max_qfrc_err = 0.0
    worst_joint = ""
    worst_r = 0.0
    worst_l = 0.0
    worst_expected = 0.0

    for p in joint_pairs:
        expected_l = p.sign * float(gr[p.right_dadr])
        actual_l = float(gl[p.left_dadr])
        err = abs(actual_l - expected_l)

        if err > max_qfrc_err:
            max_qfrc_err = err
            worst_joint = p.right_name
            worst_r = float(gr[p.right_dadr])
            worst_l = actual_l
            worst_expected = expected_l

    return ContactPairDiagnostic(
        right_contact=right_contact,
        left_contact=left_contact,
        right_geoms=(
            f"{geom_name(model, rg[0])} <-> "
            f"{geom_name(model, rg[1])}"
        ),
        left_geoms=(
            f"{geom_name(model, lg[0])} <-> "
            f"{geom_name(model, lg[1])}"
        ),
        position_error=position_error,
        distance_error=distance_error,
        right_rows=rrows,
        left_rows=lrows,
        qfrc_error=max_qfrc_err,
        qfrc_worst_joint=worst_joint,
        qfrc_right=worst_r,
        qfrc_left=worst_l,
        qfrc_expected_left=worst_expected,
    )


def analyze_contact_symmetry(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joint_pairs: Sequence[JointPair],
) -> Dict[str, object]:
    pairs, unpaired = pair_active_contacts(model, data)

    diagnostics = [
        contact_pair_diagnostic(
            model=model,
            data=data,
            joint_pairs=joint_pairs,
            right_contact=rcid,
            left_contact=lcid,
        )
        for rcid, lcid in pairs
    ]

    diagnostics.sort(
        key=lambda d: (
            d.qfrc_error,
            d.position_error,
        ),
        reverse=True,
    )

    unpaired_details = []
    row_groups = active_contact_row_groups(data)
    for cid in unpaired:
        c = data.contact[cid]
        g0, g1 = contact_geom_ids(c)
        unpaired_details.append(
            {
                "contact": cid,
                "rows": tuple(row_groups.get(cid, [])),
                "geom0": geom_name(model, g0),
                "geom1": geom_name(model, g1),
                "pos": np.asarray(c.pos, dtype=float).copy(),
                "dist": float(c.dist),
            }
        )

    return {
        "pairs": diagnostics,
        "unpaired_contacts": unpaired,
        "unpaired_details": unpaired_details,
        "active_contact_count": len(row_groups),
    }


def print_contact_symmetry_report(
    report: Dict[str, object],
    max_rows: int = 20,
) -> None:
    print("\n" + "=" * 132)
    print("Contact-level left-right diagnostics")
    print("=" * 132)

    diagnostics: List[ContactPairDiagnostic] = report.get("pairs", [])
    unpaired: List[int] = report.get("unpaired_contacts", [])

    print(
        f"active contacts with EFC rows : "
        f"{report.get('active_contact_count', 0)}"
    )
    print(f"paired mirrored contacts      : {len(diagnostics)}")
    print(f"unpaired active contacts      : {len(unpaired)}")

    if diagnostics:
        print("\nContacts ranked by asymmetry of SUM(J^T * efc_force):")
        print("-" * 132)
        print(
            f"{'R/L contact':13s} {'right geom pair':46s} "
            f"{'pos err':>11s} {'dist err':>11s} "
            f"{'qfrc err':>12s} {'worst generalized DOF':27s}"
        )
        print("-" * 132)

        for d in diagnostics[:max_rows]:
            ids = f"{d.right_contact}/{d.left_contact}"
            print(
                f"{ids:13s} "
                f"{d.right_geoms[:46]:46s} "
                f"{d.position_error:11.4e} "
                f"{d.distance_error:11.4e} "
                f"{d.qfrc_error:12.4e} "
                f"{d.qfrc_worst_joint[:27]:27s}"
            )

        print("\nDetailed contact-pair generalized-force diagnostics:")
        print("-" * 132)
        for rank, d in enumerate(
            diagnostics[:min(max_rows, 10)],
            start=1,
        ):
            print(
                f"[{rank}] contacts R={d.right_contact}, "
                f"L={d.left_contact}"
            )
            print(f"    R geoms: {d.right_geoms}")
            print(f"    L geoms: {d.left_geoms}")
            print(
                f"    EFC rows: R={list(d.right_rows)}, "
                f"L={list(d.left_rows)}"
            )
            print(
                f"    mirror position err={d.position_error:.6e}, "
                f"distance err={d.distance_error:.6e}"
            )
            print(
                "    SUM(J^T*force) worst: "
                f"{d.qfrc_worst_joint}: "
                f"R={d.qfrc_right:.9e}, "
                f"L={d.qfrc_left:.9e}, "
                f"expected L={d.qfrc_expected_left:.9e}, "
                f"err={d.qfrc_error:.3e}"
            )

    if unpaired:
        print("\nUnpaired active contacts:")
        print("-" * 132)
        for item in report.get("unpaired_details", [])[:max_rows]:
            print(
                f"contact[{item['contact']}] rows={list(item['rows'])} "
                f"geoms=({item['geom0']}, {item['geom1']}) "
                f"pos={np.asarray(item['pos'])} "
                f"dist={item['dist']:.6e}"
            )


def analyze_efc_symmetry(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joint_pairs: Sequence[JointPair],
) -> Dict[str, object]:
    """
    Pair active scalar constraint rows semantically and rank the rows that
    create left-right generalized-force asymmetry.

    Automatically pairs:
      - joint equality constraints,
      - joint limits,
      - DOF friction,
      - tendon friction/limits when named left/right.

    Contact rows and multi-row connect/weld equalities are listed as unpaired
    diagnostics rather than being force-paired with an unsafe assumption.
    """
    nefc = int(data.nefc)

    groups: Dict[Tuple[int, int], List[int]] = {}
    for row in range(nefc):
        key = (int(data.efc_type[row]), int(data.efc_id[row]))
        groups.setdefault(key, []).append(row)

    joint_r_to_l = {
        p.right_id: p.left_id
        for p in joint_pairs
    }
    dof_r_to_l = {
        p.right_dadr: p.left_dadr
        for p in joint_pairs
    }
    equality_r_to_l = build_equality_counterparts(model, joint_pairs)
    tendon_r_to_l = build_tendon_counterparts(model)

    paired: List[EfcPairDiagnostic] = []
    used_rows = set()
    expected_but_inactive: List[Dict[str, object]] = []

    def counterpart_key(
        ctype: int,
        object_id: int,
    ) -> Optional[Tuple[int, int]]:
        if ctype == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY):
            target = equality_r_to_l.get(object_id)
            return None if target is None else (ctype, target)

        if ctype == int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT):
            target = joint_r_to_l.get(object_id)
            return None if target is None else (ctype, target)

        if ctype == int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF):
            target = dof_r_to_l.get(object_id)
            return None if target is None else (ctype, target)

        if ctype in (
            int(mujoco.mjtConstraint.mjCNSTR_FRICTION_TENDON),
            int(mujoco.mjtConstraint.mjCNSTR_LIMIT_TENDON),
        ):
            target = tendon_r_to_l.get(object_id)
            return None if target is None else (ctype, target)

        return None

    # Pair from right-side semantic objects only.
    for (ctype, oid), rrows in groups.items():
        target_key = counterpart_key(ctype, oid)
        if target_key is None:
            continue

        lrows = groups.get(target_key)

        if lrows is None:
            for rr in rrows:
                expected_but_inactive.append(
                    {
                        "row": rr,
                        "type": constraint_type_name(ctype),
                        "label": efc_constraint_label(
                            model, data, ctype, oid
                        ),
                        "expected_id": target_key[1],
                    }
                )
            continue

        # Scalar joint equality/limit/friction rows should match one-to-one.
        # If a future model has multiple rows for one id, pair by row order
        # and report any extras as unpaired below.
        n = min(len(rrows), len(lrows))
        for i in range(n):
            rr = rrows[i]
            lr = lrows[i]
            paired.append(
                efc_row_pair_diagnostic(
                    model=model,
                    data=data,
                    joint_pairs=joint_pairs,
                    right_row=rr,
                    left_row=lr,
                )
            )
            used_rows.add(rr)
            used_rows.add(lr)

    unpaired_active = []
    for row in range(nefc):
        if row in used_rows:
            continue

        ctype = int(data.efc_type[row])
        oid = int(data.efc_id[row])

        unpaired_active.append(
            {
                "row": row,
                "type": constraint_type_name(ctype),
                "id": oid,
                "label": efc_constraint_label(
                    model, data, ctype, oid
                ),
                "force": safe_efc_scalar(
                    data, "efc_force", row, 0.0
                ),
                "pos": safe_efc_scalar(
                    data, "efc_pos", row
                ),
                "vel": safe_efc_scalar(
                    data, "efc_vel", row
                ),
                "aref": safe_efc_scalar(
                    data, "efc_aref", row
                ),
                "state": safe_efc_int(
                    data, "efc_state", row
                ),
            }
        )

    # Counts by active row type.
    counts: Dict[str, int] = {}
    for row in range(nefc):
        name = constraint_type_name(int(data.efc_type[row]))
        counts[name] = counts.get(name, 0) + 1

    paired.sort(
        key=lambda d: (
            d.qfrc_error,
            d.force_error,
            d.jacobian_error,
        ),
        reverse=True,
    )

    contact_report = analyze_contact_symmetry(
        model=model,
        data=data,
        joint_pairs=joint_pairs,
    )

    return {
        "nefc": nefc,
        "counts": counts,
        "paired": paired,
        "unpaired_active": unpaired_active,
        "expected_but_inactive": expected_but_inactive,
        "contact_report": contact_report,
    }


def print_efc_symmetry_report(
    report: Dict[str, object],
    max_rows: int = 20,
) -> None:
    print("\n" + "=" * 132)
    print("Constraint-row (efc_*) left-right diagnostics")
    print("=" * 132)

    nefc = int(report.get("nefc", 0))
    counts = report.get("counts", {})
    print(f"active scalar constraint rows (nefc): {nefc}")

    if counts:
        print(
            "row types: "
            + ", ".join(
                f"{k}={v}"
                for k, v in sorted(counts.items())
            )
        )

    paired: List[EfcPairDiagnostic] = report.get("paired", [])

    print(f"paired active row pairs: {len(paired)}")

    if paired:
        print("\nRows ranked by asymmetry of J^T * efc_force:")
        print("-" * 132)
        print(
            f"{'R/L row':11s} {'type':14s} {'right constraint':45s} "
            f"{'sgn':>4s} {'force err':>11s} {'J err':>11s} "
            f"{'qfrc err':>11s} {'worst generalized DOF':25s}"
        )
        print("-" * 132)

        for d in paired[:max_rows]:
            sign_text = "+1" if d.row_sign > 0 else "-1"
            rows = f"{d.right_row}/{d.left_row}"
            print(
                f"{rows:11s} "
                f"{d.constraint_type[:14]:14s} "
                f"{d.right_label[:45]:45s} "
                f"{sign_text:>4s} "
                f"{d.force_error:11.4e} "
                f"{d.jacobian_error:11.4e} "
                f"{d.qfrc_error:11.4e} "
                f"{d.qfrc_worst_joint[:25]:25s}"
            )

        print("\nDetailed top row-pair diagnostics:")
        print("-" * 132)

        for rank, d in enumerate(paired[:min(max_rows, 10)], start=1):
            print(
                f"[{rank}] rows R={d.right_row}, L={d.left_row} "
                f"{d.constraint_type}, row sign={d.row_sign:+.0f}"
            )
            print(f"    R: {d.right_label}")
            print(f"    L: {d.left_label}")
            print(
                "    efc_force: "
                f"R={d.force_right:.9e}, "
                f"L={d.force_left:.9e}, "
                f"expected L={d.force_expected_left:.9e}, "
                f"err={d.force_error:.3e}"
            )
            print(
                "    efc field errors: "
                f"pos={d.pos_error:.3e}, "
                f"vel={d.vel_error:.3e}, "
                f"aref={d.aref_error:.3e}, "
                f"b={d.b_error:.3e}, "
                f"diagA={d.diagA_error:.3e}, "
                f"J={d.jacobian_error:.3e}"
            )
            print(
                "    J^T*force worst: "
                f"{d.qfrc_worst_joint}: "
                f"R={d.qfrc_right:.9e}, "
                f"L={d.qfrc_left:.9e}, "
                f"expected L={d.qfrc_expected_left:.9e}, "
                f"err={d.qfrc_error:.3e}"
            )

    missing = report.get("expected_but_inactive", [])
    if missing:
        print("\nRight-side active rows whose mirrored left counterpart is NOT active:")
        print("-" * 132)
        for item in missing[:max_rows]:
            print(
                f"row={item['row']:4d} "
                f"type={item['type']:16s} "
                f"{item['label']} "
                f"(expected mirrored id={item['expected_id']})"
            )

    unpaired = report.get("unpaired_active", [])
    if unpaired:
        print("\nActive rows not automatically paired (diagnostic):")
        print("-" * 132)
        print(
            f"{'row':>5s} {'type':20s} {'id':>6s} "
            f"{'force':>12s} {'pos':>12s} {'vel':>12s} "
            f"{'aref':>12s} {'state':>7s} label"
        )
        print("-" * 132)

        for item in unpaired[:max_rows]:
            print(
                f"{item['row']:5d} "
                f"{item['type'][:20]:20s} "
                f"{item['id']:6d} "
                f"{item['force']:12.4e} "
                f"{item['pos']:12.4e} "
                f"{item['vel']:12.4e} "
                f"{item['aref']:12.4e} "
                f"{item['state']:7d} "
                f"{item['label']}"
            )

    contact_report = report.get("contact_report")
    if contact_report is not None:
        print_contact_symmetry_report(
            contact_report,
            max_rows=max_rows,
        )


def collect_errors(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joint_pairs: Sequence[JointPair],
    actuator_pairs: Sequence[ActuatorPair],
    atol: float,
    rtol: float,
    check_state: bool = True,
) -> List[ErrorRecord]:
    errors: List[ErrorRecord] = []

    # Generalized joint quantities.
    joint_fields = [
        ("qacc", data.qacc),
        ("qfrc_bias", data.qfrc_bias),
        ("qfrc_passive", data.qfrc_passive),
        ("qfrc_actuator", data.qfrc_actuator),
        ("qfrc_constraint", data.qfrc_constraint),
    ]

    for pair in joint_pairs:
        if check_state:
            compare_scalar(
                errors,
                "qpos",
                pair.right_name,
                float(data.qpos[pair.right_qadr]),
                float(data.qpos[pair.left_qadr]),
                pair.sign,
                atol,
                rtol,
            )
            compare_scalar(
                errors,
                "qvel",
                pair.right_name,
                float(data.qvel[pair.right_dadr]),
                float(data.qvel[pair.left_dadr]),
                pair.sign,
                atol,
                rtol,
            )

        for field_name, arr in joint_fields:
            compare_scalar(
                errors,
                field_name,
                pair.right_name,
                float(arr[pair.right_dadr]),
                float(arr[pair.left_dadr]),
                pair.sign,
                atol,
                rtol,
            )

    # Muscle/actuator scalar quantities should be equal, not sign-flipped.
    actuator_fields = [
        ("actuator_length", data.actuator_length),
        ("actuator_velocity", data.actuator_velocity),
        ("actuator_force", data.actuator_force),
    ]

    for pair in actuator_pairs:
        for field_name, arr in actuator_fields:
            compare_scalar(
                errors,
                field_name,
                pair.right_name,
                float(arr[pair.right_id]),
                float(arr[pair.left_id]),
                +1.0,
                atol,
                rtol,
            )

    mass_errors, _ = mass_matrix_paired_block_errors(
        model=model,
        data=data,
        joint_pairs=joint_pairs,
        atol=atol,
        rtol=rtol,
    )
    errors.extend(mass_errors)

    root_mass_errors, _, _ = mass_matrix_root_linear_coupling_errors(
        model=model,
        data=data,
        joint_pairs=joint_pairs,
        atol=atol,
        rtol=rtol,
    )
    errors.extend(root_mass_errors)

    return errors


def max_pair_error_summary(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joint_pairs: Sequence[JointPair],
    actuator_pairs: Sequence[ActuatorPair],
    atol: float,
    rtol: float,
) -> Dict[str, float]:
    summary: Dict[str, float] = {}

    joint_arrays = {
        "qpos": (data.qpos, True),
        "qvel": (data.qvel, False),
        "qacc": (data.qacc, False),
        "qfrc_bias": (data.qfrc_bias, False),
        "qfrc_passive": (data.qfrc_passive, False),
        "qfrc_actuator": (data.qfrc_actuator, False),
        "qfrc_constraint": (data.qfrc_constraint, False),
    }

    for field, (arr, is_qpos) in joint_arrays.items():
        maxerr = 0.0
        for p in joint_pairs:
            ir = p.right_qadr if is_qpos else p.right_dadr
            il = p.left_qadr if is_qpos else p.left_dadr
            err = abs(float(arr[il]) - p.sign * float(arr[ir]))
            maxerr = max(maxerr, err)
        summary[field] = maxerr

    act_arrays = {
        "actuator_length": data.actuator_length,
        "actuator_velocity": data.actuator_velocity,
        "actuator_force": data.actuator_force,
    }

    for field, arr in act_arrays.items():
        maxerr = 0.0
        for p in actuator_pairs:
            err = abs(float(arr[p.left_id]) - float(arr[p.right_id]))
            maxerr = max(maxerr, err)
        summary[field] = maxerr

    _, mass_summary = mass_matrix_paired_block_errors(
        model=model,
        data=data,
        joint_pairs=joint_pairs,
        atol=atol,
        rtol=rtol,
    )
    summary.update(mass_summary)

    _, root_linear_summary, _ = mass_matrix_root_linear_coupling_errors(
        model=model,
        data=data,
        joint_pairs=joint_pairs,
        atol=atol,
        rtol=rtol,
    )
    summary.update(root_linear_summary)

    _, max_unpaired, max_full_T = mass_matrix_unpaired_coupling_diagnostics(
        model=model,
        data=data,
        joint_pairs=joint_pairs,
        atol=atol,
        rtol=rtol,
    )
    summary["M_pair_unpaired_best"] = max_unpaired
    summary["M_full_inferred_T"] = max_full_T

    return summary


def print_top_errors(
    errors: Sequence[ErrorRecord],
    max_print: int,
) -> None:
    if not errors:
        return

    ordered = sorted(errors, key=lambda e: e.ratio, reverse=True)

    print("\nLargest mismatches:")
    print("-" * 100)
    print(
        f"{'category':20s} {'pair/right name':35s} "
        f"{'R':>12s} {'L':>12s} {'expected L':>12s} {'abs err':>12s}"
    )
    print("-" * 100)

    for e in ordered[:max_print]:
        print(
            f"{e.category:20s} "
            f"{e.name[:35]:35s} "
            f"{e.right:12.5e} "
            f"{e.left:12.5e} "
            f"{e.expected_left:12.5e} "
            f"{e.abs_error:12.5e}"
        )


def run_case(
    model: mujoco.MjModel,
    joint_pairs: Sequence[JointPair],
    actuator_pairs: Sequence[ActuatorPair],
    rng: np.random.Generator,
    perturb_fraction: float,
    velocity_scale: float,
    ctrl_fraction: float,
    steps: int,
    atol: float,
    rtol: float,
) -> Tuple[
    List[ErrorRecord],
    Dict[str, float],
    int,
    Dict[str, Tuple[float, float, float]],
    Dict[str, object],
    Dict[str, object],
]:
    data = mujoco.MjData(model)

    # Exact model default state first.
    data.qpos[:] = model.qpos0.copy()
    data.qvel[:] = 0.0
    if model.na > 0:
        data.act[:] = 0.0

    set_random_symmetric_joint_state(
        model=model,
        data=data,
        joint_pairs=joint_pairs,
        rng=rng,
        perturb_fraction=perturb_fraction,
        velocity_scale=velocity_scale,
    )

    make_equalities_consistent(model, data)

    set_random_symmetric_controls(
        model=model,
        data=data,
        actuator_pairs=actuator_pairs,
        rng=rng,
        ctrl_fraction=ctrl_fraction,
    )

    # model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT

    # Forward dynamics at the randomized symmetric state.
    mujoco.mj_forward(model, data)

    all_errors = collect_errors(
        model=model,
        data=data,
        joint_pairs=joint_pairs,
        actuator_pairs=actuator_pairs,
        atol=atol,
        rtol=rtol,
        check_state=True,
    )

    worst_summary = max_pair_error_summary(
        model,
        data,
        joint_pairs,
        actuator_pairs,
        atol,
        rtol,
    )

    mass_unpaired_diag, _, _ = mass_matrix_unpaired_coupling_diagnostics(
        model=model,
        data=data,
        joint_pairs=joint_pairs,
        atol=atol,
        rtol=rtol,
    )

    _, _, root_linear_info = mass_matrix_root_linear_coupling_errors(
        model=model,
        data=data,
        joint_pairs=joint_pairs,
        atol=atol,
        rtol=rtol,
    )

    efc_report = analyze_efc_symmetry(
        model=model,
        data=data,
        joint_pairs=joint_pairs,
    )

    first_bad_step = -1 if not all_errors else 0

    # Time integration test.
    for step in range(1, steps + 1):
        mujoco.mj_step(model, data)

        # Recompute derived quantities at the integrated state.
        mujoco.mj_forward(model, data)

        step_errors = collect_errors(
            model=model,
            data=data,
            joint_pairs=joint_pairs,
            actuator_pairs=actuator_pairs,
            atol=atol,
            rtol=rtol,
            check_state=True,
        )

        if step_errors and first_bad_step < 0:
            first_bad_step = step

        all_errors.extend(step_errors)

        summary = max_pair_error_summary(
            model,
            data,
            joint_pairs,
            actuator_pairs,
            atol,
            rtol,
        )
        for key, value in summary.items():
            worst_summary[key] = max(worst_summary.get(key, 0.0), value)

    return (
        all_errors,
        worst_summary,
        first_bad_step,
        mass_unpaired_diag,
        root_linear_info,
        efc_report,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check dynamic left-right mirror symmetry of a MuJoCo model."
    )
    parser.add_argument("xml", type=str, help="Path to MuJoCo XML model.")
    parser.add_argument(
        "--cases",
        type=int,
        default=10,
        help="Number of randomized symmetric test states (default: 10).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=20,
        help="mj_step calls after each forward test (default: 20).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed (default: 0).",
    )
    parser.add_argument(
        "--perturb",
        type=float,
        default=0.05,
        help=(
            "Joint perturbation fraction of mirrored common range "
            "(default: 0.05)."
        ),
    )
    parser.add_argument(
        "--vel",
        type=float,
        default=0.05,
        help="Random joint velocity magnitude [rad/s or m/s] (default: 0.05).",
    )
    parser.add_argument(
        "--ctrl",
        type=float,
        default=0.20,
        help="Fraction of common ctrlrange used for random control (default: 0.20).",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-7,
        help="Absolute tolerance (default: 1e-7).",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=1e-5,
        help="Relative tolerance (default: 1e-5).",
    )
    parser.add_argument(
        "--max-errors",
        type=int,
        default=20,
        help="Maximum number of detailed mismatch rows (default: 20).",
    )
    parser.add_argument(
        "--efc-max",
        type=int,
        default=20,
        help="Maximum number of constraint-row diagnostics to print (default: 20).",
    )
    args = parser.parse_args()

    xml_path = Path(args.xml).resolve()

    if not xml_path.exists():
        raise FileNotFoundError(xml_path)

    model = mujoco.MjModel.from_xml_path(str(xml_path))

    joint_pairs, joint_warnings = build_joint_pairs(model)
    actuator_pairs = build_actuator_pairs(model)

    print("=" * 84)
    print("MuJoCo dynamic mirror symmetry check")
    print("Mirror    : local z -> -z")
    print(f"XML       : {xml_path}")
    print(f"joint pairs    : {len(joint_pairs)}")
    print(f"actuator pairs : {len(actuator_pairs)}")
    print(f"cases          : {args.cases}")
    print(f"steps/case     : {args.steps}")
    print(f"atol           : {args.atol:g}")
    print(f"rtol           : {args.rtol:g}")
    print("=" * 84)

    if joint_warnings:
        print("\n[PAIRING WARNINGS]")
        for w in joint_warnings:
            print(" -", w)

    if not joint_pairs:
        raise RuntimeError("No left/right joint pairs were found.")

    if not actuator_pairs:
        print("\nWARNING: no paired actuators were found.")

    print("\nJoint coordinate mapping:")
    for p in joint_pairs:
        sign_text = "+" if p.sign > 0 else "-"
        print(
            f"  {p.right_name:40s} <-> {p.left_name:40s} "
            f"q_L = {sign_text} q_R"
        )

    rng = np.random.default_rng(args.seed)

    total_error_count = 0
    all_error_records: List[ErrorRecord] = []
    global_worst: Dict[str, float] = {}
    bad_cases = 0
    first_mass_unpaired_diag = None
    first_root_linear_info = None
    first_efc_report = None

    for case_idx in range(args.cases):
        (
            errors,
            summary,
            first_bad_step,
            mass_unpaired_diag,
            root_linear_info,
            efc_report,
        ) = run_case(
            model=model,
            joint_pairs=joint_pairs,
            actuator_pairs=actuator_pairs,
            rng=rng,
            perturb_fraction=args.perturb,
            velocity_scale=args.vel,
            ctrl_fraction=args.ctrl,
            steps=args.steps,
            atol=args.atol,
            rtol=args.rtol,
        )

        if first_mass_unpaired_diag is None:
            first_mass_unpaired_diag = mass_unpaired_diag

        if first_root_linear_info is None:
            first_root_linear_info = root_linear_info

        if first_efc_report is None:
            first_efc_report = efc_report

        for key, value in summary.items():
            global_worst[key] = max(global_worst.get(key, 0.0), value)

        if errors:
            bad_cases += 1
            total_error_count += len(errors)
            all_error_records.extend(errors)

            print(
                f"[case {case_idx + 1:02d}] FAIL "
                f"mismatches={len(errors)}, first_bad_step={first_bad_step}"
            )
        else:
            print(f"[case {case_idx + 1:02d}] PASS")

    print("\n" + "=" * 84)
    print("Worst absolute left-right errors over all cases/steps")
    print("=" * 84)

    for key in (
        "qpos",
        "qvel",
        "qacc",
        "qfrc_bias",
        "qfrc_passive",
        "qfrc_actuator",
        "qfrc_constraint",
        "actuator_length",
        "actuator_velocity",
        "actuator_force",
        "M_RR_LL",
        "M_RL_LR",
        "M_root_linear",
        "M_root_linear_transpose",
        "M_pair_unpaired_best",
        "M_full_inferred_T",
    ):
        if key in global_worst:
            print(f"{key:22s}: {global_worst[key]:.6e}")

    if first_root_linear_info and first_root_linear_info.get("available"):
        print("\n" + "=" * 84)
        print("World-space mirror used for root linear DOFs (case 1)")
        print("=" * 84)
        print(f"source body pair : {first_root_linear_info['source_pair']}")
        print(f"free joint       : {first_root_linear_info['free_joint']}")

        n = np.asarray(first_root_linear_info["normal"], dtype=float)
        H = np.asarray(first_root_linear_info["H"], dtype=float)

        print(
            "mirror normal    : "
            f"[{n[0]: .9f}, {n[1]: .9f}, {n[2]: .9f}]"
        )
        print("H = I - 2 n n^T:")
        for row in H:
            print(
                "    ["
                + ", ".join(f"{x: .9f}" for x in row)
                + "]"
            )

        print(
            "worst joint      : "
            f"{first_root_linear_info['worst_joint']}"
        )

        actual = np.asarray(
            first_root_linear_info["worst_actual"], dtype=float
        )
        expected = np.asarray(
            first_root_linear_info["worst_expected"], dtype=float
        )
        diff = np.asarray(
            first_root_linear_info["worst_error_vector"], dtype=float
        )

        print(
            "worst actual L   : "
            + np.array2string(actual, precision=9)
        )
        print(
            "worst expected L : "
            + np.array2string(expected, precision=9)
        )
        print(
            "worst error vec  : "
            + np.array2string(diff, precision=9)
        )

    if first_mass_unpaired_diag:
        print("\n" + "=" * 84)
        print("Mass-matrix coupling to remaining unpaired DOFs (case 1; diagnostic only)")
        print("Root linear DOFs are excluded here and checked with the exact 3x3 H above.")
        print("The +/- sign below is only for the remaining unpaired DOFs.")
        print("Free-joint angular DOFs may require a separate full 3x3 local-frame transform.")
        print("=" * 84)
        print(
            f"{'unpaired DOF':42s} {'best sign':>10s} "
            f"{'max abs err':>14s} {'max/tol':>12s}"
        )
        print("-" * 84)

        ordered_mass_diag = sorted(
            first_mass_unpaired_diag.items(),
            key=lambda kv: kv[1][1],
            reverse=True,
        )

        for label, (best_sign, max_abs, max_ratio) in ordered_mass_diag[:20]:
            sign_text = "+1" if best_sign > 0 else "-1"
            print(
                f"{label[:42]:42s} {sign_text:>10s} "
                f"{max_abs:14.6e} {max_ratio:12.3f}"
            )

    if first_efc_report is not None:
        print_efc_symmetry_report(
            first_efc_report,
            max_rows=args.efc_max,
        )

    print("\n" + "=" * 84)
    print(f"bad cases       : {bad_cases} / {args.cases}")
    print(f"mismatch records: {total_error_count}")
    print("=" * 84)

    if all_error_records:
        print_top_errors(all_error_records, args.max_errors)
        print(
            "\nRESULT: DYNAMIC MIRROR-SYMMETRY VIOLATION DETECTED "
            "(for the tested states/tolerance)"
        )
        raise SystemExit(1)

    print("\nRESULT: DYNAMICALLY MIRROR-SYMMETRIC (for the tested states/tolerance)")


if __name__ == "__main__":
    main()
