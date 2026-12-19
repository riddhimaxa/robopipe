"""Batched forward kinematics in NumPy, built directly from a MuJoCo model's tree."""
import mujoco
import numpy as np


def quat_to_mat(q):
    """(w, x, y, z) quaternions, shape (...,4) -> rotation matrices (...,3,3)."""
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - z * w)
    R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w)
    R[..., 2, 1] = 2 * (y * z + x * w)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def axis_angle_mat(axis, angle):
    """Rodrigues' formula. axis (3,), angle (N,) -> (N,3,3)."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    s = np.sin(angle)[:, None, None]
    c = np.cos(angle)[:, None, None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


class ChainFK:
    """FK from the world to one body, over the hinge joints listed in `joint_names`."""

    def __init__(self, model, ee_body, joint_names):
        self.joint_names = list(joint_names)
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ee_body)
        jid = {n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.joint_names}
        self.links = []  # root -> ee
        b = bid
        while b != 0:
            joints = [j for j in range(model.njnt) if model.jnt_bodyid[j] == b]
            link = dict(
                R0=quat_to_mat(model.body_quat[b]), p0=model.body_pos[b].copy(), joint=None
            )
            if joints:
                j = joints[0]
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
                assert model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
                if name in jid:
                    link["joint"] = (
                        self.joint_names.index(name),
                        model.jnt_axis[j].copy(),
                        model.jnt_pos[j].copy(),
                    )
            self.links.append(link)
            b = model.body_parentid[b]
        self.links.reverse()

    def fk(self, q):
        """q: (N, n_joints) radians -> positions (N,3), rotation matrices (N,3,3)."""
        q = np.atleast_2d(q)
        N = q.shape[0]
        R = np.tile(np.eye(3), (N, 1, 1))
        p = np.zeros((N, 3))
        for L in self.links:
            if L["joint"] is None:
                Rb = np.tile(L["R0"], (N, 1, 1))
                pb = np.tile(L["p0"], (N, 1))
            else:
                k, axis, jp = L["joint"]
                Rj = axis_angle_mat(axis, q[:, k])
                Rb = L["R0"] @ Rj
                pb = L["p0"] + (L["R0"] @ (jp - Rj @ jp)[..., None])[..., 0]
            p = p + (R @ pb[..., None])[..., 0]
            R = R @ Rb
        return p, R


def mat_to_quat_wxyz(R):
    """Rotation matrices (N,3,3) -> unit quaternions (N,4) w-first, w >= 0."""
    R = np.asarray(R)
    N = R.shape[0]
    q = np.empty((N, 4))
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    for i in range(N):
        r = R[i]
        if tr[i] > 0:
            s = np.sqrt(tr[i] + 1) * 2
            w, x, y, z = s / 4, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = np.sqrt(1 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
            w, x, y, z = (r[2, 1] - r[1, 2]) / s, s / 4, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s
        elif r[1, 1] > r[2, 2]:
            s = np.sqrt(1 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
            w, x, y, z = (r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, s / 4, (r[1, 2] + r[2, 1]) / s
        else:
            s = np.sqrt(1 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
            w, x, y, z = (r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, s / 4
        q[i] = (w, x, y, z) if w >= 0 else (-w, -x, -y, -z)
    return q
