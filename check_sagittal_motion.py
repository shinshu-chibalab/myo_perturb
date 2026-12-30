"""Check sagittal-plane kinematics in a MuJoCo musculoskeletal model.

CLI: python check_sagittal_motion.py model.xml --steps 250
Reusable: checker = SagittalChecker(model, data); checker.sample(data)
After sample(), xpos/xmat/subtree_com are updated, not dynamics or controls.
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass

import mujoco as mj
import numpy as np


HINGE = int(mj.mjtJoint.mjJNT_HINGE)
SLIDE = int(mj.mjtJoint.mjJNT_SLIDE)
FREE = int(mj.mjtJoint.mjJNT_FREE)
BALL = int(mj.mjtJoint.mjJNT_BALL)
EQ_JOINT = int(mj.mjtEq.mjEQ_JOINT)


def name(model, kind, index):
    return mj.mj_id2name(model, kind, int(index)) or f"#{index}"


def body_id(model, body):
    i = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, body)
    if i < 0:
        raise ValueError(f"Body not found: {body}")
    return i


def unit(x):
    x = np.asarray(x, dtype=float)
    norm = np.linalg.norm(x)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Invalid direction vector")
    return x / norm


def angle_deg(a, b):
    """Angle between vectors, stable even near zero or 180 degrees."""
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1),
                                 np.sum(a * b, axis=-1)))


def update_kinematics(model, data):
    # mj_step may leave position-dependent outputs at the pre-integration pose.
    # Recompute only the kinematic quantities used by this checker.
    mj.mj_kinematics(model, data)
    mj.mj_comPos(model, data)


def descendants(model, root):
    ids = []
    for b in range(1, model.nbody):
        p = b
        while p > 0 and p != root:
            p = int(model.body_parentid[p])
        if p == root:
            ids.append(b)
    return ids


def plane_normal(model, data, plane):
    if plane == "xz":
        return np.array([0., 1., 0.])
    if plane == "yz":
        return np.array([1., 0., 0.])
    # Anatomical lateral direction inferred ONCE from the reference pose.
    r, l = body_id(model, "femur_r"), body_id(model, "femur_l")
    n = data.xpos[r] - data.xpos[l]
    n = unit([n[0], n[1], 0.])
    return n


def joint_locks(model, data):
    """Find active single-joint constant equality constraints.
    This is a SOFT lock, not a removed DOF. Target = qpos0 + polycoef[0].
    """
    locks = {}
    for e in range(model.neq):
        if (int(model.eq_type[e]) == EQ_JOINT and bool(data.eq_active[e])
                and int(model.eq_obj2id[e]) == -1):
            j = int(model.eq_obj1id[e])
            if j >= 0 and int(model.jnt_type[j]) in (HINGE, SLIDE):
                qadr = int(model.jnt_qposadr[j])
                locks[j] = float(model.qpos0[qadr] + model.eq_data[e, 0])
    return locks


@dataclass
class StaticResult:
    bad: int = 0
    soft: int = 0
    root_ok: bool = False


class SagittalChecker:
    """Compare each skeleton body to its OWN initial lateral coordinate.

    A planar motion permits R(t) = rotation_about(n) @ R(0), and
    n dot (p(t)-p(0)) = 0. Left/right bodies need not lie at y=0.
    Muscle moving path-point bodies (-P2, -P3, ...) are not skeleton DOFs.
    They remain in the whole-human subtree COM calculation.
    """
    def __init__(self, model, data, *, root="root", plane="xz",
                 pos_tol=1e-6, angle_tol=1e-3):
        self.model = model
        self.root = body_id(model, root)
        self.pos_tol = float(pos_tol)
        self.angle_tol = float(angle_tol)
        update_kinematics(model, data)
        self.normal = plane_normal(model, data, plane)
        all_ids = descendants(model, self.root)
        self.aux = [b for b in all_ids if re.search(r"-P\d+(?:_|$)",
                    name(model, mj.mjtObj.mjOBJ_BODY, b))]
        # Exclude descendants of auxiliary point bodies as well.
        aux_set = {k for b in self.aux for k in descendants(model, b)}
        self.ids = np.array([b for b in all_ids if b not in aux_set], dtype=int)
        self.names = [name(model, mj.mjtObj.mjOBJ_BODY, b) for b in self.ids]
        self.p0 = data.xpos[self.ids].copy()
        self.r0 = data.xmat[self.ids].reshape(-1, 3, 3).copy()
        self.com0 = data.subtree_com[self.root].copy()
        self.local_n = np.einsum("bji,j->bi", self.r0, self.normal)
        self.locks = joint_locks(model, data)
        self.static = self.check_axes(data)
        self.reset_stats()

    def reset_stats(self):
        n = len(self.ids)
        self.max_pos = np.zeros(n)
        self.max_angle = np.zeros(n)
        self.pos_time = np.zeros(n)
        self.angle_time = np.zeros(n)
        self.max_com = 0.
        self.max_inplane = 0.
        self.max_rotation = 0.
        self.max_lock = 0.
        self.samples = 0

    def check_axes(self, data):
        m = self.model
        result = StaticResult()
        skeleton = set(self.ids.tolist())
        root_slides, root_hinges = [], []
        print("\n=== STATIC: joint axes at reference pose ===")
        print("Plane normal (world):", self.normal)
        print(f"Skeleton bodies: {len(self.ids)}, moving-point bodies excluded: {len(self.aux)}")
        print(f"{'Joint':30s} {'Type':8s} {'Axis error [deg]':>17s}  Status")
        for j in range(m.njnt):
            b = int(m.jnt_bodyid[j])
            if b not in skeleton:
                continue
            nm = name(m, mj.mjtObj.mjOBJ_JOINT, j)
            typ = int(m.jnt_type[j])
            if typ in (FREE, BALL):
                result.bad += 1
                print(f"{nm:30s} {'free' if typ == FREE else 'ball':8s} {'--':>17s}  FAIL: out-of-plane DOFs")
                continue
            if typ not in (HINGE, SLIDE):
                result.bad += 1
                print(f"{nm:30s} unknown                    FAIL: unsupported joint")
                continue
            axis = unit(data.xaxis[j])
            d = np.clip(abs(float(axis @ self.normal)), 0., 1.)
            cross = np.linalg.norm(np.cross(axis, self.normal))
            err = float(np.degrees(np.arctan2(cross, d) if typ == HINGE
                                   else np.arctan2(d, cross)))
            if j in self.locks:
                result.soft += 1
                status = f"SOFT LOCK (target={self.locks[j]:.8g})"
            elif err > self.angle_tol:
                result.bad += 1
                status = "FAIL: out-of-plane axis"
            else:
                status = "PASS"
                if b == self.root:
                    (root_slides if typ == SLIDE else root_hinges).append(axis)
            print(f"{nm:30s} {'hinge' if typ == HINGE else 'slide':8s} {err:17.8g}  {status}")
        # In this model the root should be free to translate in TWO independent
        # directions and rotate about the sagittal-plane normal.
        result.root_ok = (len(root_slides) == 2 and len(root_hinges) == 1
                          and np.linalg.matrix_rank(np.array(root_slides), tol=1e-8) == 2)
        if not result.root_ok:
            print("FAIL: expected root = two independent planar slides + one planar hinge")
        return result

    def sample(self, data):
        """Call at every simulation step, after mj_step (or after setting qpos)."""
        update_kinematics(self.model, data)
        p = data.xpos[self.ids]
        r = data.xmat[self.ids].reshape(-1, 3, 3)
        dp = p - self.p0
        # R(t) @ R(0).T @ n = n iff relative orientation preserves plane normal.
        rotated_n = np.einsum("bij,bj->bi", r, self.local_n)
        lateral = np.abs(dp @ self.normal)
        tilt = angle_deg(rotated_n, self.normal)
        if not (np.isfinite(lateral).all() and np.isfinite(tilt).all()
                and np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
                and np.isfinite(data.subtree_com[self.root]).all()):
            raise RuntimeError("Non-finite simulation state")
        p_mask = lateral > self.max_pos
        a_mask = tilt > self.max_angle
        self.pos_time[p_mask] = data.time
        self.angle_time[a_mask] = data.time
        self.max_pos = np.maximum(self.max_pos, lateral)
        self.max_angle = np.maximum(self.max_angle, tilt)
        com_d = data.subtree_com[self.root] - self.com0
        self.max_com = max(self.max_com, abs(float(com_d @ self.normal)))
        inplane = dp - (dp @ self.normal)[:, None] * self.normal
        self.max_inplane = max(self.max_inplane, float(np.max(np.linalg.norm(inplane, axis=1))))
        relative = r @ self.r0.transpose(0, 2, 1)
        cos = np.clip((np.trace(relative, axis1=1, axis2=2)-1.)/2., -1., 1.)
        self.max_rotation = max(self.max_rotation, float(np.max(np.degrees(np.arccos(cos)))))
        for j, target in self.locks.items():
            if int(self.model.jnt_type[j]) == HINGE:
                self.max_lock = max(self.max_lock, abs(float(np.degrees(data.qpos[self.model.jnt_qposadr[j]] - target))))
        self.samples += 1

    def report(self, label="simulation"):
        ip = int(np.argmax(self.max_pos))
        ia = int(np.argmax(self.max_angle))
        motion_ok = self.max_inplane > self.pos_tol or self.max_rotation > self.angle_tol
        dyn_ok = (self.samples > 1 and self.max_pos[ip] <= self.pos_tol
                  and self.max_angle[ia] <= self.angle_tol and motion_ok)
        print(f"\n=== DYNAMIC: {label} ({self.samples} samples) ===")
        print(f"{'Body':24s} {'Max lateral [m]':>17s} {'Max tilt [deg]':>17s}  Status")
        for i, nm in enumerate(self.names):
            ok = self.max_pos[i] <= self.pos_tol and self.max_angle[i] <= self.angle_tol
            print(f"{nm:24s} {self.max_pos[i]:17.8e} {self.max_angle[i]:17.8e}  {'PASS' if ok else 'FAIL'}")
        print(f"Worst lateral: {self.names[ip]} at t={self.pos_time[ip]:.6f}s, {self.max_pos[ip]:.8e} m")
        print(f"Worst tilt:    {self.names[ia]} at t={self.angle_time[ia]:.6f}s, {self.max_angle[ia]:.8e} deg")
        print(f"Human subtree COM lateral: {self.max_com:.8e} m (includes auxiliary masses; diagnostic)")
        print(f"Max in-plane displacement: {self.max_inplane:.8e} m")
        print(f"Max total body rotation:   {self.max_rotation:.8e} deg")
        print(f"Max soft hinge-lock error: {self.max_lock:.8e} deg")
        if not motion_ok:
            print("INCONCLUSIVE: no appreciable motion was observed")
        print("Dynamic result:", "PASS" if dyn_ok else "FAIL/INCONCLUSIVE")
        return dyn_ok


def run_case(model, data, checker, args, case, rng):
    checker.reset_stats()
    if args.key is None:
        mj.mj_resetData(model, data)
    else:
        mj.mj_resetDataKeyframe(model, data, args.key)
    # Exercise all muscles, including asymmetric commands. Only nonzero
    # perturbations are applied after establishing the same reference state.
    if case == 0:
        ctrl = np.zeros(model.nu)
    else:
        ctrl = rng.uniform(0., args.ctrl, model.nu)
    for a in range(model.nu):
        if model.actuator_ctrllimited[a]:
            ctrl[a] = np.clip(ctrl[a], *model.actuator_ctrlrange[a])
    data.ctrl[:] = ctrl
    mj.mj_forward(model, data)
    checker.sample(data)
    # Out-of-plane translation, roll, yaw excitation in world coordinates.
    # A structurally planar model reacts to these loads without lateral motion.
    target = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "pelvis")
    if target < 0:
        target = checker.root
    n = checker.normal
    z = np.array([0., 0., 1.])
    horizontal = unit(np.cross(n, z))
    pulse_steps = max(1, min(args.steps, int(round(0.1 / model.opt.timestep))))
    before = np.asarray(data.warning.number).copy()
    for step in range(args.steps):
        data.xfrc_applied[:] = 0.
        if case > 0 and step < pulse_steps:
            sign = 1. if case % 2 else -1.
            data.xfrc_applied[target, :3] = sign * args.force * n
            data.xfrc_applied[target, 3:] = sign * args.torque * (horizontal + z)
        t0 = float(data.time)
        mj.mj_step(model, data)
        if data.time <= t0:
            raise RuntimeError("Simulation time did not advance (possible numerical reset)")
        if np.any(np.asarray(data.warning.number) > before):
            raise RuntimeError("MuJoCo warning during simulation; inspect model/solver settings")
        checker.sample(data)
    data.xfrc_applied[:] = 0.
    return checker.report("zero control / gravity" if case == 0 else f"asymmetric control + lateral/roll/yaw pulse {case}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("xml", help="Path to model XML, with original asset layout")
    p.add_argument("--root", default="root", help="Human root body name")
    p.add_argument("--plane", choices=["xz", "yz", "auto"], default="xz",
                   help="Fixed world sagittal plane; auto uses reference femur positions")
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--cases", type=int, default=3, help="Includes one unforced case")
    p.add_argument("--key", type=int, default=None, help="Initial keyframe index; default qpos0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ctrl", type=float, default=0.2, help="Random muscle control upper bound")
    p.add_argument("--force", type=float, default=20., help="Lateral perturbation [N]")
    p.add_argument("--torque", type=float, default=5., help="Roll and yaw perturbation [Nm] each")
    p.add_argument("--pos-tol", type=float, default=1e-6, help="Lateral tolerance [m]")
    p.add_argument("--angle-tol", type=float, default=1e-3, help="Axis/rotation tolerance [deg]")
    p.add_argument("--static-only", action="store_true")
    args = p.parse_args()
    if args.steps < 1 or args.cases < 1 or min(args.ctrl, args.force, args.torque) < 0 or min(args.pos_tol, args.angle_tol) <= 0:
        p.error("Use positive steps/cases/tolerances and nonnegative ctrl/force/torque")
    m = mj.MjModel.from_xml_path(args.xml)
    d = mj.MjData(m)
    if args.key is not None:
        if not 0 <= args.key < m.nkey:
            p.error(f"Keyframe index out of range (nkey={m.nkey})")
        mj.mj_resetDataKeyframe(m, d, args.key)
    mj.mj_forward(m, d)
    print(f"Model: {args.xml}\nnq={m.nq}, nv={m.nv}, nu={m.nu}, dt={m.opt.timestep:g} s")
    checker = SagittalChecker(m, d, root=args.root, plane=args.plane,
                              pos_tol=args.pos_tol, angle_tol=args.angle_tol)
    s = checker.static
    static_ok = s.bad == 0 and s.root_ok
    print("Static result:", ("CONDITIONAL: soft locks" if s.soft else "PASS") if static_ok else "FAIL")
    if args.static_only:
        return 0 if static_ok and not s.soft else 2 if static_ok else 1
    rng = np.random.default_rng(args.seed)
    results = []
    for case in range(args.cases):
        try:
            results.append(run_case(m, d, checker, args, case, rng))
        except RuntimeError as e:
            print(f"Case {case}: INCONCLUSIVE: {e}")
            results.append(False)
    print("\n=== OVERALL ===")
    if not static_ok or not all(results):
        print("FAIL/INCONCLUSIVE: not verified as a sagittal-only standing model")
        return 1
    if s.soft:
        print("CONDITIONAL PASS: tested motion is planar within tolerance, but soft locks remain")
        return 2
    print("PASS: skeleton joint axes and sampled motions satisfy the specified plane")
    print("This is not a proof of standing stability or left/right symmetry.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
