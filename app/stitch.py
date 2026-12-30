"""Multi-photo panorama stitching (Case A: 2-8 overlapping photos rotated from the same spot).

Estimates 3D camera rotations R_i (local -> world) from SIFT feature matches and homographies
H_{i->j} ~ K_j R_{i->j} K_i^{-1}, rejecting disconnected photos and sideways camera translation
(parallax) so users get a clear explanation instead of ghosted double geometry.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

import sphere

MIN_STITCH_PHOTOS = 2
MAX_STITCH_PHOTOS = 8
_MATCH_MAX_SIDE = 1024
_MIN_MATCHES = 22
_MIN_INLIERS = 18
_MIN_INLIER_RATIO = 0.25
_MAX_ROT_ERR_REL = 0.025  # max median pure-rotation reprojection error as fraction of image max side
_MAX_SV_RATIO = 1.45      # max singular-value ratio s1/s3 of K_j^-1 H K_i (1.0 for pure rotation)


class StitchError(ValueError):
    """User-facing failure when photos cannot be stitched as a same-spot rotation panorama."""


def _camera_matrix(w: int, h: int, f_px: float) -> np.ndarray:
    return np.array([[f_px, 0.0, w * 0.5], [0.0, f_px, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)


def _nearest_rotation(M: np.ndarray) -> tuple[np.ndarray, float]:
    """Project 3x3 matrix M onto SO(3) and return (R, singular_value_ratio)."""
    if np.linalg.det(M) < 0:
        M = -M
    U, S, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    sv_ratio = float(S[0] / max(S[2], 1e-9))
    return R, sv_ratio


def _rot_reproj_error(pts_i: np.ndarray, pts_j: np.ndarray, Ki: np.ndarray, Kj: np.ndarray, R_ij: np.ndarray) -> float:
    """Median pixel reprojection error of mapping pts_i -> pts_j via pure rotation K_j R K_i^-1."""
    H_rot = Kj @ R_ij @ np.linalg.inv(Ki)
    p = np.concatenate([pts_i, np.ones((len(pts_i), 1), dtype=np.float64)], axis=1)
    q = (H_rot @ p.T).T
    w = np.where(np.abs(q[:, 2:3]) < 1e-9, 1e-9, q[:, 2:3])
    pred = q[:, :2] / w
    return float(np.median(np.linalg.norm(pred - pts_j, axis=1)))


def _extract_features(img: np.ndarray, f_px: float):
    h0, w0 = img.shape[:2]
    scale = min(1.0, _MATCH_MAX_SIDE / max(w0, h0))
    w, h = max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))
    small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA) if scale < 1.0 else img
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) if small.ndim == 3 else small
    sift = cv2.SIFT_create(nfeatures=2000)
    kps, desc = sift.detectAndCompute(gray, None)
    K = _camera_matrix(w, h, f_px * scale)
    return kps, desc, K, w, h


def estimate_rotations(
    images: list[np.ndarray],
    focals_px: list[float],
    names: list[str] | None = None,
) -> tuple[list[np.ndarray], int]:
    """Return (R_local_to_world per image, central reference index) or raise StitchError."""
    n = len(images)
    if n < MIN_STITCH_PHOTOS:
        raise StitchError("Se necesitan al menos 2 fotos para unir.")
    if n > MAX_STITCH_PHOTOS:
        raise StitchError(f"Se pueden unir como máximo {MAX_STITCH_PHOTOS} fotos a la vez.")
    labels = names or [f"#{i + 1}" for i in range(n)]

    feats = [_extract_features(im, f) for im, f in zip(images, focals_px)]
    bf = cv2.BFMatcher(cv2.NORM_L2)

    # Pairwise graph: edges[(i, j)] = (weight_inliers, R_i_to_j)
    adj: list[list[tuple[int, int, np.ndarray]]] = [[] for _ in range(n)]
    parallax_rejected = 0

    for i in range(n):
        kp_i, desc_i, Ki, wi, hi = feats[i]
        if desc_i is None or len(kp_i) < _MIN_MATCHES:
            continue
        for j in range(i + 1, n):
            kp_j, desc_j, Kj, wj, hj = feats[j]
            if desc_j is None or len(kp_j) < _MIN_MATCHES:
                continue
            raw = bf.knnMatch(desc_i, desc_j, k=2)
            good = [m for pair in raw if len(pair) == 2 for m, m2 in (pair,) if m.distance < 0.72 * m2.distance]
            if len(good) < _MIN_MATCHES:
                continue
            pts_i = np.float64([kp_i[m.queryIdx].pt for m in good])
            pts_j = np.float64([kp_j[m.trainIdx].pt for m in good])
            H, mask = cv2.findHomography(pts_i, pts_j, cv2.RANSAC, 4.0)
            if H is None or mask is None:
                continue
            inliers = mask.ravel().astype(bool)
            n_in = int(inliers.sum())
            if n_in < _MIN_INLIERS or (n_in / len(good)) < _MIN_INLIER_RATIO:
                continue
            M = np.linalg.inv(Kj) @ H @ Ki
            R_ij, sv_ratio = _nearest_rotation(M)
            med_err = _rot_reproj_error(pts_i[inliers], pts_j[inliers], Ki, Kj, R_ij)
            err_rel = med_err / max(wj, hj)
            if err_rel > _MAX_ROT_ERR_REL or sv_ratio > _MAX_SV_RATIO:
                parallax_rejected += 1
                continue
            adj[i].append((j, n_in, R_ij))
            adj[j].append((i, n_in, R_ij.T))

    # Pick central node (highest degree, breaking ties by total inlier weight).
    ref_idx = max(range(n), key=lambda k: (len(adj[k]), sum(w for _, w, _ in adj[k])))

    # Maximum-spanning tree (Prim) starting from ref_idx to propagate rotations cleanly.
    rotations: list[np.ndarray | None] = [None] * n
    rotations[ref_idx] = np.eye(3, dtype=np.float64)
    visited = {ref_idx}
    while len(visited) < n:
        best = None
        for u in visited:
            for v, weight, R_uv in adj[u]:
                if v not in visited and (best is None or weight > best[0]):
                    best = (weight, u, v, R_uv)
        if best is None:
            break
        _, u, v, R_uv = best
        # X_world = R_u @ X_u and X_v = R_uv @ X_u => X_world = (R_u @ R_uv.T) @ X_v
        R_v, _ = _nearest_rotation(rotations[u] @ R_uv.T)
        rotations[v] = R_v
        visited.add(v)

    if len(visited) < n:
        missing = [labels[i] for i in range(n) if i not in visited]
        if parallax_rejected > 0:
            raise StitchError(
                "Las fotos parecen sacadas desde posiciones distintas (se detectó desplazamiento lateral). "
                "Para unirlas, gira la cámara desde el mismo punto sin caminar."
            )
        bad = ", ".join(missing[:3])
        raise StitchError(
            f"No hay suficiente solape para unir todas las fotos (revisa: {bad}). "
            "Usa fotos consecutivas con al menos un ~30 % de solape."
        )

    # Sanity-check rotation angles aren't degenerate
    for R in rotations:
        assert R is not None and math.isfinite(float(np.trace(R)))

    return [r for r in rotations if r is not None], ref_idx


def build_stitch_faces(
    images: list[np.ndarray],
    focals_px: list[float],
    rotations: list[np.ndarray],
) -> list[sphere.Face]:
    """Wrap stitched photos into sphere.Face structs for overlap scale alignment and Voronoi merge."""
    faces = []
    for i, (im, f_px, R) in enumerate(zip(images, focals_px, rotations)):
        h, w = im.shape[:2]
        faces.append(sphere.Face(name=f"p{i}", R=R, width=w, height=h, f_px=float(f_px)))
    return faces
