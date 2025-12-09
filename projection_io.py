
import numpy as np
from matplotlib.collections import PolyCollection

"""
IO and geometry utilities for projective demos.

- Mesh representation: a "mesh" is a list of faces, where each face is
  a list of [x, y, z] 3D points.
- OBJ loader/saver: supports basic 'v' and 'f' records.
- Simple default shapes: a box.
- Plotting helper: draw_faces_2d for Matplotlib.
"""


# ---------- Mesh creation ----------

def faces_from_xyz_box(origin, size):
    """
    Create faces for an axis-aligned box.

    Parameters
    ----------
    origin : (3,) iterable
        Minimum corner (x0, y0, z0).
    size : (3,) iterable
        Side lengths (dx, dy, dz).

    Returns
    -------
    faces : list of list of [x, y, z]
    """
    x0, y0, z0 = origin
    dx, dy, dz = size

    x1 = x0 + dx
    y1 = y0 + dy
    z1 = z0 + dz

    # 8 vertices
    v000 = [x0, y0, z0]
    v100 = [x1, y0, z0]
    v110 = [x1, y1, z0]
    v010 = [x0, y1, z0]
    v001 = [x0, y0, z1]
    v101 = [x1, y0, z1]
    v111 = [x1, y1, z1]
    v011 = [x0, y1, z1]

    # 6 faces (quads)
    faces = [
        [v000, v100, v110, v010],  # bottom
        [v001, v101, v111, v011],  # top
        [v000, v100, v101, v001],  # front
        [v100, v110, v111, v101],  # right
        [v110, v010, v011, v111],  # back
        [v010, v000, v001, v011],  # left
    ]
    return faces


# ---------- OBJ loader/saver ----------

def load_obj_faces(path):
    """
    Load a very simple OBJ file into a list-of-faces format.

    - Supports 'v x y z' vertex lines.
    - Supports 'f i j k ...' or 'f i/j/k ...' face lines.
    - Ignores normals, texture coordinates, materials.
    """
    vertices = []
    faces = []

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if (not line or line.startswith("#") or line.startswith("o ") 
                or line.startswith("g ") or line.startswith("mtllib") 
                or line.startswith("usemtl") or line.startswith("s ")):
                continue

            if line.startswith("v "):
                parts = line.split()
                if len(parts) < 4:
                    continue
                _, x, y, z, *rest = parts
                vertices.append([float(x), float(y), float(z)])

            elif line.startswith("f "):
                tokens = line.split()[1:]
                idxs = []
                for tok in tokens:
                    # handle i, i/j, i/j/k
                    idx_str = tok.split("/")[0]
                    if idx_str:
                        idxs.append(int(idx_str) - 1)
                if len(idxs) >= 3:
                    faces.append([vertices[i] for i in idxs])

    return faces


def write_obj_from_faces(path, faces):
    """Save a mesh (list-of-faces) into a basic OBJ file."""
    # Flatten vertices and deduplicate
    vertex_map = {}
    vertices = []

    def get_index(vertex):
        key = tuple(vertex)
        if key in vertex_map:
            return vertex_map[key]
        idx = len(vertices)
        vertices.append(list(vertex))
        vertex_map[key] = idx
        return idx

    face_indices = []
    for face in faces:
        face_idx = [get_index(v) for v in face]
        face_indices.append(face_idx)

    with open(path, "w") as f:
        f.write("# Generated OBJ\n")
        f.write("o mesh\n")
        for v in vertices:
            f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        for face in face_indices:
            # OBJ uses 1-based indices
            idx_str = " ".join(str(i + 1) for i in face)
            f.write(f"f {idx_str}\n")


# ---------- Normalization ----------

def normalize_faces(faces, target_size=2.0):
    """
    Recentre and rescale faces to fit approximately inside a cube of side
    length `target_size` centered at the origin.
    """
    all_pts = np.vstack([np.asarray(face, dtype=float) for face in faces])
    center = all_pts.mean(axis=0)
    centered = all_pts - center
    max_extent = np.abs(centered).max()
    if max_extent <= 0:
        scale = 1.0
    else:
        scale = target_size / max_extent
    scaled = centered * scale

    out_faces = []
    offset = 0
    for face in faces:
        n = len(face)
        out_faces.append(scaled[offset : offset + n].tolist())
        offset += n
    return out_faces


# ---------- Plotting helper ----------

from matplotlib.patches import Polygon
import numpy as np

def draw_faces_2d_filled_verified(ax, faces2d,
                         alpha=0.3,
                         edgecolor='k',
                         linewidth=0.7):
    """
    Draw semi-transparent filled faces on a Matplotlib Axes.

    faces2d: list of faces; each face is an array-like of shape (n, 2).
    """
    all_pts = []

    for face in faces2d:
        pts = np.asarray(face, dtype=float)
        if pts.size == 0:
            continue
        if pts.shape[1] != 2:
            raise ValueError(f"Expected 2D points, got shape {pts.shape}")
        poly = Polygon(pts, closed=True,
                       fill=True,
                       alpha=alpha,
                       edgecolor=edgecolor,
                       linewidth=linewidth)
        ax.add_patch(poly)
        all_pts.append(pts)

    if not all_pts:
        return  # nothing to draw

    all_pts = np.vstack(all_pts)
    xmin, xmax = all_pts[:, 0].min(), all_pts[:, 0].max()
    ymin, ymax = all_pts[:, 1].min(), all_pts[:, 1].max()

    # Add a bit of padding
    dx = xmax - xmin or 1.0
    dy = ymax - ymin or 1.0
    pad_x = 0.1 * dx
    pad_y = 0.1 * dy

    ax.set_xlim(xmin - pad_x, xmax + pad_x)
    ax.set_ylim(ymin - pad_y, ymax + pad_y)
    ax.set_aspect("equal", "box")
    ax.axhline(0, linewidth=0.2)
    ax.axvline(0, linewidth=0.2)


def draw_faces_2d_filled(ax, faces2d,
                         alpha=0.3,
                         edgecolor='k',
                         linewidth=0.7):
    """Draw semi-transparent filled faces on a Matplotlib Axes."""
    import numpy as np

    for face in faces2d:
        pts = np.asarray(face, dtype=float)
        if pts.shape[1] != 2:
            raise ValueError("Expected 2D points for drawing.")
        ax.fill(pts[:, 0], pts[:, 1],
                alpha=alpha,
                edgecolor=edgecolor,
                linewidth=linewidth)

    ax.set_aspect("equal", "box")
    ax.axhline(0, linewidth=0.2)
    ax.axvline(0, linewidth=0.2)
    ax.autoscale_view()


def draw_faces_2d(ax, faces2d, **plot_kwargs):
    """Draw a list of 2D faces on a Matplotlib Axes."""
    import numpy as np  # local import to avoid forcing Matplotlib here

    for face in faces2d:
        pts = np.asarray(face, dtype=float)
        if pts.shape[1] != 2:
            raise ValueError("Expected 2D points for drawing.")
        closed = np.vstack([pts, pts[0]])
        ax.plot(closed[:, 0], closed[:, 1], **plot_kwargs)

    ax.set_aspect("equal", "box")
    ax.axhline(0, linewidth=0.2)
    ax.axvline(0, linewidth=0.2)


import ipywidgets as wg
from ipywidgets import Layout, HBox, VBox, HTML

# Global “order” widget, shared everywhere
order_w = wg.Text(
    value="rpy",
    description="",          # we’ll label via HTML
    placeholder="e.g. rpy, ypr",
    layout=Layout(width="80px")
)

invert_yaw_f = wg.Checkbox(value=False, description="invert yaw")
invert_y_f   = wg.Checkbox(value=False, description="invert y")
axlim_f      = wg.IntSlider(min=1, max=20, step=1, value=5, description="axlim")


def build_controls():
    # --- Camera sliders ---
    cam_yaw_f   = wg.IntSlider(min=-90,  max=90,  step=5, value=0, description='yaw')
    cam_pitch_f = wg.IntSlider(min=-90,  max=90,  step=5, value=0, description='pitch')
    cam_roll_f  = wg.IntSlider(min=-180, max=180, step=5, value=0, description='roll')

    tx_f = wg.FloatSlider(min=-5.0, max=5.0,  step=0.2, value=0.0, description='tx')
    ty_f = wg.FloatSlider(min=-5.0, max=5.0,  step=0.2, value=0.0, description='ty')
    tz_f = wg.FloatSlider(min= 1.0, max=20.0, step=0.2, value=5.0, description='tz')

    cam_box = VBox(
        [
            HTML("<b>Camera rotation</b>"),
            cam_yaw_f, cam_pitch_f, cam_roll_f,
            HTML("<b>Camera translation</b>"),
            tx_f, ty_f, tz_f,
        ],
        layout=Layout(border="1px solid #ccc", padding="4px", width="260px")
    )

    # --- Object sliders ---
    obj_yaw_f   = wg.IntSlider(min=-180, max=180, step=5, value=0, description='yaw')
    obj_pitch_f = wg.IntSlider(min=-90,  max=90,  step=5, value=0, description='pitch')
    obj_roll_f  = wg.IntSlider(min=-180, max=180, step=5, value=0, description='roll')

    obj_box = VBox(
        [
            HTML("<b>Object rotation</b>"),
            obj_yaw_f, obj_pitch_f, obj_roll_f,
        ],
        layout=Layout(border="1px solid #ccc", padding="4px", width="220px")
    )

    # --- Projection / order / misc ---
    order_row = HBox([
        HTML("<b>order&nbsp;</b>"),
        order_w,
    ])

    proj_box = VBox(
        [
            HTML("<b>Projection / misc</b>"),
            order_row,
            invert_yaw_f,
            invert_y_f,
            axlim_f,
        ],
        layout=Layout(border="1px solid #ccc", padding="4px", width="220px")
    )

    # --- Whole panel ---
    controls_ui = HBox(
        [cam_box, obj_box, proj_box],
        layout=Layout(justify_content="space-between")
    )

    # Map widget values to full_view args
    controls_args = dict(
        cam_yaw   = cam_yaw_f,
        cam_pitch = cam_pitch_f,
        cam_roll  = cam_roll_f,
        tx        = tx_f,
        ty        = ty_f,
        tz        = tz_f,
        obj_yaw   = obj_yaw_f,
        obj_pitch = obj_pitch_f,
        obj_roll  = obj_roll_f,
        order     = order_w,
        invert_yaw= invert_yaw_f,
        invert_y  = invert_y_f,
        axlim     = axlim_f,
    )

    return controls_ui, controls_args
