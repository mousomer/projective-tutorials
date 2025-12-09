
import numpy as np

"""
Core algebra / math utilities for projective geometry demos.

Conventions:
- Right-handed 3D world with coordinates (x, y, z).
- 4x4 homogeneous transforms for rotations and translations.
- A "camera matrix" here is a world->camera transform built from
  yaw/pitch/roll and translation, in a configurable order.
- For projection, we interpret camera space (Xc, Yc, Zc) and perform a
  simple perspective divide: (Xc/Zc, Yc/Zc).
"""


# ---------- Homogeneous helpers ----------

def to_homogeneous(points3d):
    """Convert (N, 3) array to homogeneous (N, 4) with w = 1."""
    pts = np.asarray(points3d, dtype=float)
    ones = np.ones((pts.shape[0], 1), dtype=float)
    return np.hstack([pts, ones])


def from_homogeneous(points4d):
    """Convert (N, 4) homogeneous coordinates back to (N, 3)."""
    pts = np.asarray(points4d, dtype=float)
    w = pts[..., -1:]
    return pts[..., :-1] / w


# ---------- Basic rigid-body transforms ----------

def rot_yaw(theta_deg):
    """Rotation around the y-axis (left-right)."""
    t = np.deg2rad(theta_deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[ c, 0.0, s, 0.0],
                     [ 0.0, 1.0, 0.0, 0.0],
                     [-s, 0.0, c, 0.0],
                     [ 0.0, 0.0, 0.0, 1.0]], dtype=float)


def rot_pitch(theta_deg):
    """Rotation around the x-axis (up-down)."""
    t = np.deg2rad(theta_deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[1.0, 0.0, 0.0, 0.0],
                     [0.0,  c, -s, 0.0],
                     [0.0,  s,  c, 0.0],
                     [0.0, 0.0, 0.0, 1.0]], dtype=float)


def rot_roll(theta_deg):
    """Rotation around the z-axis (in-plane)."""
    t = np.deg2rad(theta_deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[ c, -s, 0.0, 0.0],
                     [ s,  c, 0.0, 0.0],
                     [0.0, 0.0, 1.0, 0.0],
                     [0.0, 0.0, 0.0, 1.0]], dtype=float)


def mat_translation(tx, ty, tz):
    """Translation by (tx, ty, tz) as a 4x4 homogeneous matrix."""
    M = np.eye(4, dtype=float)
    M[:3, 3] = [tx, ty, tz]
    return M


# ---------- Camera matrices & projection ----------

def gen_camera_matrix(
    yaw,
    pitch,
    roll,
    tx,
    ty,
    tz,
    order="rpy",
    invert_yaw=False,
    invert_y=False,
):
    """
    Build a 4x4 world->camera transform from yaw/pitch/roll and translation.

    Parameters
    ----------
    yaw, pitch, roll : float
        Euler angles in degrees.
    tx, ty, tz : float
        Translation of the camera in world coordinates.
    order : str
        Order of rotations, using characters 'r' (roll), 'p' (pitch), 'y' (yaw).
        Example: "rpy" means apply roll, then pitch, then yaw.
    invert_yaw : bool
        If True, use -yaw instead of yaw.
    invert_y : bool
        If True, use -ty instead of ty (flip meaning of vertical translation).

    Returns
    -------
    M : (4, 4) ndarray
        Homogeneous transform matrix.
    """
    if invert_yaw:
        yaw = -yaw
    if invert_y:
        ty = -ty

    R_yaw = rot_yaw(yaw)
    R_pitch = rot_pitch(pitch)
    R_roll = rot_roll(roll)

    R_map = {"y": R_yaw, "p": R_pitch, "r": R_roll}

    R = np.eye(4, dtype=float)
    for ch in order:
        if ch in R_map:
            R = R_map[ch] @ R

    T = mat_translation(tx, ty, tz)

    # Compose translation * rotation.
    return T @ R


def project_from_mat(M, xyz):
    """
    Project 3D points through a camera matrix using simple perspective.

    Parameters
    ----------
    M : (4, 4) ndarray
        World->camera transform matrix.
    xyz : (N, 3) array-like
        Points in world coordinates.

    Returns
    -------
    uv : (N, 2) ndarray
        2D projected coordinates (x/z, y/z) in camera space.
    """
    pts = to_homogeneous(xyz)              # (N, 4)
    pts_cam = (M @ pts.T).T                # (N, 4)
    Xc = pts_cam[:, 0]
    Yc = pts_cam[:, 1]
    Zc = pts_cam[:, 2]

    # Avoid division by zero: clip Zc slightly away from 0.
    Zc_safe = np.where(np.abs(Zc) < 1e-6, 1e-6, Zc)

    u = Xc / Zc_safe
    v = Yc / Zc_safe
    return np.stack([u, v], axis=-1)


# ---------- Convenience wrappers for object vs camera ----------

def world_from_object(yaw, pitch, roll, order="rpy"):
    """Return object->world matrix (pure rotation)."""
    return gen_camera_matrix(
        yaw=yaw, pitch=pitch, roll=roll,
        tx=0.0, ty=0.0, tz=0.0,
        order=order,
        invert_yaw=False,
        invert_y=False,
    )


def camera_from_world(
    yaw,
    pitch,
    roll,
    tx,
    ty,
    tz,
    order="rpy",
    invert_yaw=False,
    invert_y=False,
):
    """Return world->camera matrix."""
    return gen_camera_matrix(
        yaw=yaw, pitch=pitch, roll=roll,
        tx=tx, ty=ty, tz=tz,
        order=order,
        invert_yaw=invert_yaw,
        invert_y=invert_y,
    )


def compose(*matrices):
    """Compose multiple 4x4 transforms: compose(A, B, C) = A @ B @ C."""
    M = np.eye(4, dtype=float)
    for mat in matrices:
        M = mat @ M
    return M



def camera_projection_matrix_view_obj_cam(x=0, y=0, z=3,
                                          obj_yaw=0, obj_pitch=0, obj_roll=0,
                                          cam_yaw=0, cam_pitch=0, cam_roll=0,
                                          order='yptokf', invert_y=False, invert_yaw=True, verbose=False):
    """
    We assume yaw is car-related, and translations are in 3d world coordinates.
    yaw-pitch-roll  (ypr): body instrinsic rotations
    translation: xyz
    Omega, Phi, Kappa  (ofk): camera extrinsic rotations

    Pitch and Roll are camera intrinsics - so we activate them last.
    directions: XY correspond to camera plane. Z is perpendicular to camera plane.
    Distance - Z component ()
    yaw is usually inverted because we are dealing with camera plane - which is a mirror image of reality
    Note that Z coordinate might be in need of sign inversion due to camera pinhole model
    Elevation is between camera and car center - better do camera_height - carH/2 prior to the call
    """
    if verbose:
        print("d {}\te {}\td {}\tyaw {}\tpitch {}".format(distance, elevation, translation, yaw, pitch))
    c_y = np.radians(cam_yaw)  # yaw: XZ
    c_p = np.radians(cam_pitch)  # pitch: YZ
    c_r = np.radians(cam_roll)  # roll: XY

    o_y = np.radians(obj_yaw)  # yaw: XZ (theta)
    o_p = np.radians(obj_pitch)  # pitch: YZ (kappa)
    o_r = np.radians(obj_roll)  # yaw: XZ (phi / fi)

    if invert_yaw:
        o_y = -o_y # yaw: XZ

    mat_proj = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])  # Z becomes homogenous coeff

    mat_yprtokf = [np.zeros((4,4), dtype=float)] * 7
    mat_yprtokf[4] = [
        [np.cos(o_y), 0, -np.sin(o_y), 0],
        [0, 1, 0, 0],
        [np.sin(o_y), 0, np.cos(o_y), 0],
        [0, 0, 0, 1]]

    mat_yprtokf[0] = [
        [np.cos(c_y), 0, -np.sin(c_y), 0],
        [0, 1, 0, 0],
        [np.sin(c_y), 0, np.cos(c_y), 0],
        [0, 0, 0, 1]]

    mat_yprtokf[5] = [
        [1, 0, 0, 0],
        [0, np.cos(o_p), -np.sin(o_p), 0],
        [0, np.sin(o_p), np.cos(o_p), 0],
        [0, 0, 0, 1]]

    mat_yprtokf[1] = [
        [1, 0, 0, 0],
        [0, np.cos(c_p), -np.sin(c_p), 0],
        [0, np.sin(c_p), np.cos(c_p), 0],
        [0, 0, 0, 1]]

    mat_yprtokf[6] = [
        [np.cos(o_r), -np.sin(o_r), 0, 0],
        [np.sin(o_r), np.cos(o_r), 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]]

    mat_yprtokf[2] = [
        [np.cos(c_r), -np.sin(c_r), 0, 0],
        [np.sin(c_r), np.cos(c_r), 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]]

    mat_yprtokf[3] = [[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z], [0, 0, 0, 1]]

    transform_base = np.linalg.multi_dot([mat_yprtokf['yprtokf'.index(key)] for key in order])
    mat_diag = np.diag([1, -1, 1]) if invert_y else np.diag([1, 1, 1])
    mat_projection = np.linalg.multi_dot([mat_diag, mat_proj, transform_base])
    return mat_projection
