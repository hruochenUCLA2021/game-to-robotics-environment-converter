"""Convert a constant alpha cutoff into *visual-only* MJCF mesh boundaries.

The classic MuJoCo renderer can read RGBA bytes without applying an alpha
test. Preserve the original geometry and threshold in USD. For MJCF only,
intersect each UV triangle with opaque texel runs, then lift the intersection
back onto that exact triangle. Never pass the result to the collision exporter.
"""

import numpy as np
import shapely
from PIL import Image


def opacity_region(pixels, threshold):
    if not np.isfinite(threshold) or not 0 <= threshold <= 1 or pixels.ndim != 2:
        raise ValueError("Invalid alpha cutoff or channel")
    solid = pixels >= 255 * threshold
    # Each horizontal run is exactly the closed footprint of its opaque texels.
    edges = np.diff(solid.astype(np.int8), axis=1, prepend=0, append=0)
    y, x0 = np.where(edges == 1)
    x1 = np.where(edges == -1)[1]
    if not len(y):
        return shapely.Polygon()
    boxes = shapely.box(x0, y, x1, y + 1)
    return shapely.union_all(boxes).simplify(0.75, preserve_topology=True)


def barycentric_patch(coords, region):
    """Return affine weights for zero or more clipped faces, same winding."""
    edges = coords[1:] - coords[0]
    det = np.linalg.det(edges)
    if abs(det) < 1e-9:
        raise ValueError("Degenerate UV triangle in alpha cutout")
    poly = shapely.Polygon(coords)
    if region.covers(poly):
        return np.eye(3)[None]
    part = region.intersection(poly)
    if part.area < 1e-9:
        return np.empty((0, 3, 3))
    tris = shapely.get_parts(shapely.constrained_delaunay_triangles(part))
    if not len(tris) or abs(shapely.area(tris).sum() - part.area) > max(
        1e-7, 1e-6 * part.area
    ):
        raise ValueError("Incomplete alpha triangulation")
    points = shapely.get_coordinates(tris).reshape(-1, 4, 2)[:, :3, :]
    coeff = (points - coords[0]) @ np.linalg.inv(edges)
    weights = np.concatenate([1 - coeff.sum(axis=2, keepdims=True), coeff], axis=2)
    if (
        not np.isfinite(weights).all()
        or weights.min() < -1e-5
        or weights.max() > 1.00001
    ):
        raise ValueError("Cutout vertex outside the original face")
    # Keep the original 3D orientation, including mirrored transforms.
    signed = np.linalg.det(weights)
    weights[signed < 0] = weights[signed < 0, ::-1]
    return weights[np.abs(signed) > 1e-10]


def clip(vertices, faces, uv, path, threshold):
    with Image.open(path) as image:
        alpha = np.array(image.getchannel("A"))
    return clip_arrays(vertices, faces, uv, alpha, threshold)


def clip_arrays(vertices, faces, uv, alpha, threshold):
    region = opacity_region(alpha, threshold)
    shapely.prepare(region)
    # Deduplicate UV triangles before clipping. Shared foliage can have many
    # hundreds of instances. UV boundaries, unlike positions, are identical.
    pixels = uv.astype(float, copy=True)
    pixels[:, 1] = 1 - pixels[:, 1]
    pixels *= alpha.shape[::-1]
    triangles, lookup = np.unique(
        pixels[faces].reshape(-1, 6), axis=0, return_inverse=True
    )
    if len(triangles) == 0:
        raise ValueError("Missing cutout triangles")
    patches = [barycentric_patch(t, region) for t in triangles.reshape(-1, 3, 2)]
    weights = np.concatenate(patches)
    counts = np.array([len(a) for a in patches])
    sizes = counts[lookup.reshape(-1)]
    if not sizes.sum():
        return np.empty((0, 3)), np.empty((0, 3), int), np.empty((0, 2))
    offsets = (counts.cumsum() - counts)[lookup.reshape(-1)]
    ids = np.arange(sizes.sum()) + np.repeat(offsets - (sizes.cumsum() - sizes), sizes)
    source = np.repeat(faces, sizes, axis=0)
    data = np.column_stack([vertices, uv])
    projected = weights[ids] @ data[source]
    if len(projected) == 1:
        # A visual mesh asset needs at least four vertices in MuJoCo.
        a, b, c = projected[0]
        center = (a + b + c) / 3
        projected = np.array([[a, b, center], [b, c, center], [c, a, center]])
    points, f = np.unique(
        projected.reshape(-1, 5).astype(np.float32), axis=0, return_inverse=True
    )
    if len(points) < 4:
        raise ValueError("Insufficient cutout vertices")
    return points[:, :3], f.reshape(-1, 3), points[:, 3:]
