import numpy as np
from projection_algebra import (
    to_homogeneous, from_homogeneous,
    rot_yaw, rot_pitch, rot_roll, mat_translation,
    gen_camera_matrix, project_from_mat,
    world_from_object, camera_from_world, compose,
)

# ---- Tiny helpers ----

def assert_close(A, B, name="", atol=1e-6):
    if not np.allclose(A, B, atol=atol):
        raise AssertionError(f"{name} not close:\n{A}\nvs\n{B}")

# ---- Homogeneous coord tests ----

def test_homogeneous_roundtrip():
    pts = np.array([[1.0, 2.0, 3.0],
                    [-1.5, 0.0, 0.7]])
    H = to_homogeneous(pts)
    pts2 = from_homogeneous(H)
    assert_close(pts, pts2, "homogeneous roundtrip")

# ---- Rotation tests ----

def test_rot_yaw_90():
    v = np.array([[1.0, 0.0, 0.0]])           # point on +X
    H = to_homogeneous(v)                     # (1,0,0,1)
    R = rot_yaw(90)                           # rotate around Y by +90°
    v2 = (R @ H.T).T[:, :3]                   # back to 3D
    expected = np.array([[0.0, 0.0, -1.0]])   # should now point toward -Z
    assert_close(v2, expected, "rot_yaw(90)")

def test_rot_pitch_90():
    v = np.array([[0.0, 0.0, 1.0]])           # point on +Z
    H = to_homogeneous(v)
    R = rot_pitch(90)                         # rotate around X
    v2 = (R @ H.T).T[:, :3]
    expected = np.array([[0.0, -1.0, 0.0]])   # Z -> -Y
    assert_close(v2, expected, "rot_pitch(90)")

def test_rot_roll_90():
    v = np.array([[1.0, 0.0, 0.0]])           # point on +X
    H = to_homogeneous(v)
    R = rot_roll(90)
    v2 = (R @ H.T).T[:, :3]
    expected = np.array([[0.0, 1.0, 0.0]])    # X -> +Y
    assert_close(v2, expected, "rot_roll(90)")

# ---- gen_camera_matrix sanity ----

def test_identity_camera_is_identity_matrix():
    M = gen_camera_matrix(
        yaw=0.0, pitch=0.0, roll=0.0,
        tx=0.0, ty=0.0, tz=0.0,
        order="rpy"
    )
    assert_close(M, np.eye(4), "identity camera")

def test_world_from_object_matches_gen_camera_matrix():
    M1 = world_from_object(10.0, 20.0, -30.0, order="rpy")
    M2 = gen_camera_matrix(
        yaw=10.0, pitch=20.0, roll=-30.0,
        tx=0.0, ty=0.0, tz=0.0,
        order="rpy"
    )
    assert_close(M1, M2, "world_from_object vs gen_camera_matrix")

def test_camera_from_world_matches_gen_camera_matrix():
    M1 = camera_from_world(15.0, -5.0, 30.0, 1.0, 2.0, 3.0, order="rpy")
    M2 = gen_camera_matrix(
        yaw=15.0, pitch=-5.0, roll=30.0,
        tx=1.0, ty=2.0, tz=3.0,
        order="rpy"
    )
    assert_close(M1, M2, "camera_from_world vs gen_camera_matrix")

# ---- Project-from-matrix tests ----

def test_projection_simple_point():
    # camera at origin, no rotation, looking along +Z
    M = gen_camera_matrix(
        yaw=0.0, pitch=0.0, roll=0.0,
        tx=0.0, ty=0.0, tz=0.0,
        order="rpy"
    )
    pts = np.array([
        [0.0, 0.0, 1.0],   # on axis
        [1.0, 0.0, 1.0],   # to the right
        [0.0, 1.0, 2.0],   # above, further away
    ])
    uv = project_from_mat(M, pts)

    expected = np.array([
        [0.0, 0.0],        # (0/1, 0/1)
        [1.0, 0.0],        # (1/1, 0/1)
        [0.0, 0.5],        # (0/2, 1/2)
    ])
    assert_close(uv, expected, "basic projection")

# ---- Composition tests ----

def test_compose_identity_left_right():
    A = gen_camera_matrix(10, 5, 0, 1, 2, 3)
    I = np.eye(4)
    assert_close(compose(A, I), A, "compose(A, I)")
    assert_close(compose(I, A), A, "compose(I, A)")


def run_all():
    """Run all test_* functions in this module."""
    g = globals()
    for name, fn in g.items():
        if name.startswith("test_") and callable(fn):
            print(f"Running {name} ...", end=" ")
            fn()
            print("OK")