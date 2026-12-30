
from __future__ import annotations

import argparse
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

S = np.diag([1.0, 1.0, -1.0])  # z -> -z

SIDE_RE = re.compile(r'(^|[_-])([rl])(?=([_-]|$))')


def swap_side(name: str) -> str:
    def repl(m):
        return m.group(1) + ("l" if m.group(2) == "r" else "r")
    return SIDE_RE.sub(repl, name)


def has_side(name: str, side: str) -> bool:
    return any(m.group(2) == side for m in SIDE_RE.finditer(name))


def is_right_only(name: str) -> bool:
    return has_side(name, "r") and not has_side(name, "l")


def floats(s: Optional[str], default=None):
    if s is None:
        if default is None:
            return None
        return np.asarray(default, dtype=float)
    return np.fromstring(s, sep=" ", dtype=float)


def close(a, b, atol, rtol=0.0):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return a.shape == b.shape and np.allclose(a, b, atol=atol, rtol=rtol)


def qmat(q):
    """MuJoCo quat [w,x,y,z] -> 3x3 rotation matrix."""
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ])


def mirrored_rotation_matrix(q):
    return S @ qmat(q) @ S


def mirror_pos(v):
    return S @ np.asarray(v, dtype=float)


def polar_mirror_axis(v):
    # slide axis / ordinary vector
    return S @ np.asarray(v, dtype=float)


def axial_mirror_axis(v):
    # hinge axis / axial vector: det(S) S v = -S v
    return -S @ np.asarray(v, dtype=float)


@dataclass
class Report:
    checked: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def ok(self, label=""):
        self.checked += 1

    def fail(self, msg):
        self.checked += 1
        self.errors.append(msg)

    def warn(self, msg):
        self.warnings.append(msg)


class MirrorChecker:
    def __init__(self, xml_path: str, atol=1e-7, strict_unpaired=False, check_mesh=False):
        self.xml_path = Path(xml_path).resolve()
        self.atol = float(atol)
        self.strict_unpaired = strict_unpaired
        self.check_mesh = check_mesh
        self.tree = ET.parse(self.xml_path)
        self.root = self.tree.getroot()
        self.report = Report()
        self.maps = {}
        self.joint_sign = {}  # right joint name -> q_left = sign*q_right
        self.mesh_pairs = set()

        for tag in ["body", "geom", "site", "joint", "spatial", "general",
                    "touch", "jointlimitfrc", "mesh"]:
            self.maps[tag] = {
                e.get("name"): e
                for e in self.root.iter(tag)
                if e.get("name")
            }

    def pair_named(self, tag):
        m = self.maps.get(tag, {})
        pairs = []
        for name, elem in m.items():
            if not is_right_only(name):
                continue
            other = swap_side(name)
            if other in m:
                pairs.append((name, other, elem, m[other]))
            else:
                msg = f"[UNPAIRED] <{tag}> {name!r} -> expected {other!r}"
                if self.strict_unpaired:
                    self.report.fail(msg)
                else:
                    self.report.warn(msg)
        return pairs

    def check_pos(self, er, el, label, attr="pos", default=(0,0,0)):
        vr = floats(er.get(attr), default)
        vl = floats(el.get(attr), default)
        exp = mirror_pos(vr)
        if close(vl, exp, self.atol):
            self.report.ok()
        else:
            self.report.fail(
                f"[POS] {label}: R {attr}={vr} -> expected L={exp}, actual L={vl}"
            )

    def check_quat(self, er, el, label, attr="quat"):
        qr = floats(er.get(attr), (1,0,0,0))
        ql = floats(el.get(attr), (1,0,0,0))
        Rexp = mirrored_rotation_matrix(qr)
        Rl = qmat(ql)
        if close(Rl, Rexp, self.atol * 10):
            self.report.ok()
        else:
            err = np.max(np.abs(Rl - Rexp))
            self.report.fail(
                f"[QUAT] {label}: mirrored rotation mismatch (max |dR|={err:.3e}); "
                f"R quat={qr}, L quat={ql}"
            )

    def check_same_numeric_attr(self, er, el, attr, label):
        ar, al = er.get(attr), el.get(attr)
        if ar is None and al is None:
            return
        if (ar is None) != (al is None):
            self.report.fail(f"[ATTR] {label}: {attr} exists only on one side: R={ar}, L={al}")
            return
        vr, vl = floats(ar), floats(al)
        if close(vr, vl, self.atol):
            self.report.ok()
        else:
            self.report.fail(f"[ATTR] {label}: {attr} differs: R={vr}, L={vl}")

    def check_same_string_attr(self, er, el, attr, label):
        ar, al = er.get(attr), el.get(attr)
        if ar == al:
            if ar is not None:
                self.report.ok()
        else:
            self.report.fail(f"[ATTR] {label}: {attr} differs: R={ar!r}, L={al!r}")

    def check_ref_attr(self, er, el, attr, label):
        ar, al = er.get(attr), el.get(attr)
        if ar is None and al is None:
            return
        if (ar is None) != (al is None):
            self.report.fail(f"[REF] {label}: {attr} exists only on one side: R={ar}, L={al}")
            return
        exp = swap_side(ar)
        # Some central references intentionally stay unchanged.
        if not has_side(ar, "r") and not has_side(ar, "l"):
            exp = ar
        if al == exp:
            self.report.ok()
        else:
            self.report.fail(f"[REF] {label}: R {attr}={ar!r} -> expected L={exp!r}, actual {al!r}")

    def check_inertial(self, br, bl, label):
        ir = br.find("inertial")
        il = bl.find("inertial")
        if ir is None and il is None:
            return
        if ir is None or il is None:
            self.report.fail(f"[INERTIAL] {label}: inertial missing on one side")
            return
        self.check_pos(ir, il, label + "/inertial")
        self.check_same_numeric_attr(ir, il, "mass", label + "/inertial")

        # Inertial quaternion alone is not unique/meaningful for mirror checking.
        # Compare the physical inertia tensor in the body frame:
        #     I_L = S I_R S
        dr = floats(ir.get("diaginertia"))
        dl = floats(il.get("diaginertia"))
        fr = floats(ir.get("fullinertia"))
        fl = floats(il.get("fullinertia"))

        def inertia_tensor(elem, d, f):
            if f is not None:
                # MuJoCo fullinertia = Ixx Iyy Izz Ixy Ixz Iyz
                Ixx, Iyy, Izz, Ixy, Ixz, Iyz = f
                return np.array([
                    [Ixx, Ixy, Ixz],
                    [Ixy, Iyy, Iyz],
                    [Ixz, Iyz, Izz],
                ], dtype=float)
            if d is not None:
                q = floats(elem.get("quat"), (1,0,0,0))
                R = qmat(q)
                return R @ np.diag(d) @ R.T
            return None

        Ir = inertia_tensor(ir, dr, fr)
        Il = inertia_tensor(il, dl, fl)

        if Ir is None and Il is None:
            return
        if Ir is None or Il is None:
            self.report.fail(f"[INERTIA] {label}: inertia representation missing on one side")
            return

        expected = S @ Ir @ S
        if close(Il, expected, self.atol * 10):
            self.report.ok()
        else:
            err = np.max(np.abs(Il - expected))
            self.report.fail(
                f"[INERTIA] {label}: mirrored inertia tensor mismatch "
                f"(max |dI|={err:.3e})"
            )

    def check_bodies(self):
        for rn, ln, er, el in self.pair_named("body"):
            label = f"body {rn} <-> {ln}"
            self.check_pos(er, el, label)
            self.check_quat(er, el, label)
            self.check_inertial(er, el, label)
            for a in ["mocap", "childclass"]:
                self.check_same_string_attr(er, el, a, label)

    def check_sites(self):
        for rn, ln, er, el in self.pair_named("site"):
            label = f"site {rn} <-> {ln}"
            self.check_pos(er, el, label)
            self.check_quat(er, el, label)
            for a in ["size", "rgba"]:
                self.check_same_numeric_attr(er, el, a, label)
            for a in ["type", "class", "group", "material"]:
                self.check_same_string_attr(er, el, a, label)

    def check_geoms(self):
        for rn, ln, er, el in self.pair_named("geom"):
            label = f"geom {rn} <-> {ln}"
            self.check_pos(er, el, label)
            self.check_quat(er, el, label)
            for a in ["size", "rgba", "friction", "solref", "solimp", "margin",
                      "gap", "density", "mass"]:
                self.check_same_numeric_attr(er, el, a, label)
            for a in ["type", "class", "group", "material", "contype", "conaffinity",
                      "condim", "priority"]:
                self.check_same_string_attr(er, el, a, label)

            mr, ml = er.get("mesh"), el.get("mesh")
            if mr is not None or ml is not None:
                if mr is None or ml is None:
                    self.report.fail(f"[MESH REF] {label}: mesh exists only on one side")
                else:
                    self.mesh_pairs.add((mr, ml))
                    self.report.ok()

    def joint_axis_and_sign(self, er, el, rn, ln):
        jt_r = er.get("type", "hinge")
        jt_l = el.get("type", "hinge")
        label = f"joint {rn} <-> {ln}"
        if jt_r != jt_l:
            self.report.fail(f"[JOINT TYPE] {label}: R={jt_r}, L={jt_l}")
            return None
        self.report.ok()

        if jt_r not in ("hinge", "slide"):
            self.report.warn(f"[JOINT] {label}: type={jt_r}; axis/range mirror rule skipped")
            return None

        ar = floats(er.get("axis"), (0,0,1))
        al = floats(el.get("axis"), (0,0,1))
        ar = ar / np.linalg.norm(ar)
        al = al / np.linalg.norm(al)

        am = axial_mirror_axis(ar) if jt_r == "hinge" else polar_mirror_axis(ar)
        am = am / np.linalg.norm(am)

        if close(al, am, self.atol * 10):
            sign = +1
            self.report.ok()
        elif close(al, -am, self.atol * 10):
            sign = -1
            self.report.ok()
        else:
            self.report.fail(
                f"[JOINT AXIS] {label}: mirrored axis should be {am} or {-am}, actual L={al}"
            )
            return None

        self.joint_sign[rn] = sign
        return sign

    def check_joints(self):
        pairs = self.pair_named("joint")
        # First establish all signs.
        signs = {}
        for rn, ln, er, el in pairs:
            signs[rn] = self.joint_axis_and_sign(er, el, rn, ln)

        # Then attributes/ranges.
        for rn, ln, er, el in pairs:
            label = f"joint {rn} <-> {ln}"
            self.check_pos(er, el, label)

            sign = signs.get(rn)
            rr = floats(er.get("range"))
            rl = floats(el.get("range"))
            if rr is not None or rl is not None:
                if rr is None or rl is None:
                    self.report.fail(f"[JOINT RANGE] {label}: range exists only on one side")
                elif sign is not None:
                    expected = rr.copy() if sign == 1 else np.array([-rr[1], -rr[0]])
                    if close(rl, expected, self.atol * 10):
                        self.report.ok()
                    else:
                        self.report.fail(
                            f"[JOINT RANGE] {label}: sign={sign:+d}, R={rr}, "
                            f"expected L={expected}, actual L={rl}"
                        )

            for a in ["armature", "damping", "stiffness", "frictionloss",
                      "solref", "solimp", "margin"]:
                self.check_same_numeric_attr(er, el, a, label)
            for a in ["limited", "actuatorfrclimited", "group"]:
                self.check_same_string_attr(er, el, a, label)

    def check_tendons(self):
        for rn, ln, er, el in self.pair_named("spatial"):
            label = f"tendon {rn} <-> {ln}"
            for a in ["springlength", "width", "rgba", "stiffness", "damping",
                      "frictionloss", "range", "margin"]:
                self.check_same_numeric_attr(er, el, a, label)
            for a in ["limited", "class", "group", "material"]:
                self.check_same_string_attr(er, el, a, label)

            cr = list(er)
            cl = list(el)
            if len(cr) != len(cl):
                self.report.fail(f"[TENDON PATH] {label}: path length R={len(cr)} L={len(cl)}")
                continue
            self.report.ok()
            for i, (xr, xl) in enumerate(zip(cr, cl)):
                if xr.tag != xl.tag:
                    self.report.fail(f"[TENDON PATH] {label}[{i}]: tag R={xr.tag} L={xl.tag}")
                    continue
                for ref in ["site", "geom", "sidesite", "joint"]:
                    if xr.get(ref) is not None or xl.get(ref) is not None:
                        self.check_ref_attr(xr, xl, ref, f"{label}[{i}]")

    def check_actuators(self):
        # generic "general" actuators
        for rn, ln, er, el in self.pair_named("general"):
            label = f"actuator {rn} <-> {ln}"
            for a in ["ctrlrange", "forcerange", "lengthrange", "gainprm",
                      "biasprm", "dynprm", "gear"]:
                self.check_same_numeric_attr(er, el, a, label)
            for a in ["class", "dyntype", "gaintype", "biastype",
                      "ctrllimited", "forcelimited"]:
                self.check_same_string_attr(er, el, a, label)
            for a in ["tendon", "joint", "site"]:
                if er.get(a) is not None or el.get(a) is not None:
                    self.check_ref_attr(er, el, a, label)

    def sign_for_joint(self, right_name):
        if right_name in self.joint_sign:
            return self.joint_sign[right_name]
        # Center/nonpaired joint: unchanged coordinate.
        return +1

    def check_equalities(self):
        eq = self.root.find("equality")
        if eq is None:
            return
        constraints = [e for e in eq if e.tag == "joint" and e.get("joint1")]
        lookup = {(e.get("joint1"), e.get("joint2")): e for e in constraints}

        for er in constraints:
            j1r, j2r = er.get("joint1"), er.get("joint2")
            if not (j1r and is_right_only(j1r)):
                continue
            j1l = swap_side(j1r)
            j2l = swap_side(j2r) if j2r else None
            el = lookup.get((j1l, j2l))
            label = f"equality ({j1r},{j2r}) -> ({j1l},{j2l})"
            if el is None:
                self.report.fail(f"[EQUALITY] {label}: mirrored constraint missing")
                continue
            self.report.ok()

            cr = floats(er.get("polycoef"), (0,1,0,0,0))
            cl = floats(el.get("polycoef"), (0,1,0,0,0))
            sdep = self.sign_for_joint(j1r)
            sind = self.sign_for_joint(j2r) if j2r else 1
            expected = np.array([
                sdep * cr[k] * (sind ** k) for k in range(len(cr))
            ])
            if close(cl, expected, self.atol * 10):
                self.report.ok()
            else:
                self.report.fail(
                    f"[EQUALITY COEF] {label}: signs(dep={sdep:+d}, ind={sind:+d}), "
                    f"R={cr}, expected L={expected}, actual L={cl}"
                )
            for a in ["solref", "solimp"]:
                self.check_same_numeric_attr(er, el, a, label)

    def check_contacts(self):
        contact = self.root.find("contact")
        if contact is None:
            return
        pairs = [e for e in contact if e.tag == "pair" and e.get("geom1") and e.get("geom2")]
        keys = {tuple(sorted((e.get("geom1"), e.get("geom2")))) for e in pairs}

        seen = set()
        for er in pairs:
            g1, g2 = er.get("geom1"), er.get("geom2")
            if not (has_side(g1, "r") or has_side(g1, "l") or
                    has_side(g2, "r") or has_side(g2, "l")):
                continue
            mg1, mg2 = swap_side(g1), swap_side(g2)
            key = tuple(sorted((mg1, mg2)))
            original = tuple(sorted((g1,g2)))
            if original in seen:
                continue
            seen.add(original)
            if key in keys:
                self.report.ok()
            else:
                self.report.fail(
                    f"[CONTACT] pair ({g1}, {g2}) -> mirrored ({mg1}, {mg2}) missing"
                )

    def check_sensors(self):
        for tag in ["touch", "jointlimitfrc"]:
            for rn, ln, er, el in self.pair_named(tag):
                label = f"sensor {tag} {rn} <-> {ln}"
                for a in ["site", "joint", "tendon", "actuator"]:
                    if er.get(a) is not None or el.get(a) is not None:
                        self.check_ref_attr(er, el, a, label)

    def mesh_file(self, mesh_name):
        mesh = self.maps["mesh"].get(mesh_name)
        if mesh is None:
            return None, None
        file_attr = mesh.get("file")
        if not file_attr:
            return None, mesh
        compiler = self.root.find("compiler")
        meshdir = compiler.get("meshdir", "") if compiler is not None else ""
        base = self.xml_path.parent / meshdir
        return (base / file_attr).resolve(), mesh

    def check_mesh_geometry(self):
        if not self.check_mesh:
            return
        try:
            import trimesh
            from scipy.spatial import cKDTree
        except ImportError:
            self.report.warn("[MESH] --check-mesh requested, but trimesh/scipy is not installed")
            return

        done = set()
        for mr, ml in sorted(self.mesh_pairs):
            if (mr, ml) in done:
                continue
            done.add((mr, ml))
            pr, er = self.mesh_file(mr)
            pl, el = self.mesh_file(ml)
            label = f"mesh {mr} <-> {ml}"
            if pr is None or pl is None or not pr.exists() or not pl.exists():
                self.report.warn(f"[MESH] {label}: file not found: R={pr}, L={pl}")
                continue
            try:
                tr = trimesh.load(pr, process=False, force="mesh")
                tl = trimesh.load(pl, process=False, force="mesh")
                vr = np.asarray(tr.vertices, dtype=float)
                vl = np.asarray(tl.vertices, dtype=float)

                sr = floats(er.get("scale"), (1,1,1))
                sl = floats(el.get("scale"), (1,1,1))
                vr = vr * sr
                vl = vl * sl

                vrm = vr @ S.T
                d1 = cKDTree(vl).query(vrm, k=1)[0]
                d2 = cKDTree(vrm).query(vl, k=1)[0]
                dmax = max(float(np.max(d1)), float(np.max(d2)))
                if dmax <= self.atol * 100:
                    self.report.ok()
                else:
                    self.report.fail(f"[MESH] {label}: max mirrored vertex distance={dmax:.3e}")
            except Exception as ex:
                self.report.warn(f"[MESH] {label}: could not compare ({ex})")

    def run(self):
        self.check_bodies()
        self.check_sites()
        self.check_geoms()
        self.check_joints()
        self.check_tendons()
        self.check_actuators()
        self.check_equalities()
        self.check_contacts()
        self.check_sensors()
        self.check_mesh_geometry()
        return self.report


def main():
    ap = argparse.ArgumentParser(
        description="Check left-right mirror symmetry of a MuJoCo XML model (mirror: z -> -z)."
    )
    ap.add_argument("xml", help="MuJoCo XML file")
    ap.add_argument("--atol", type=float, default=1e-7, help="absolute tolerance")
    ap.add_argument("--strict-unpaired", action="store_true",
                    help="treat unpaired side-labelled names as errors")
    ap.add_argument("--check-mesh", action="store_true",
                    help="also compare paired mesh vertices (requires trimesh + scipy)")
    args = ap.parse_args()

    checker = MirrorChecker(
        args.xml,
        atol=args.atol,
        strict_unpaired=args.strict_unpaired,
        check_mesh=args.check_mesh,
    )
    report = checker.run()

    print("=" * 72)
    print("MuJoCo mirror symmetry check: z -> -z")
    print(f"XML      : {Path(args.xml).resolve()}")
    print(f"checks   : {report.checked}")
    print(f"errors   : {len(report.errors)}")
    print(f"warnings : {len(report.warnings)}")
    print("=" * 72)

    if report.errors:
        print("\n[ERRORS]")
        for s in report.errors:
            print(" -", s)

    if report.warnings:
        print("\n[WARNINGS]")
        for s in report.warnings:
            print(" -", s)

    print("\nRESULT:", "MIRROR-SYMMETRIC (within checked items)" if not report.errors else "NOT mirror-symmetric")
    sys.exit(0 if not report.errors else 1)


if __name__ == "__main__":
    main()
