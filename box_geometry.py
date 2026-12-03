"""

box_geometry.py -- turn the detector's corner peaks into a CANONICAL, ordered
set of 8 corners (numpy only).

Why: a wireframe cube is ambiguous (which point is near / far?), and a cuboid's
corners are symmetric, so identity-labelled heatmaps are unlearnable.
The network finds corners order-agnostically and flags the
HIDDEN ones; ordering is recovered here from image geometry.

Canonical order (assumes an upright photo and a camera above the box):
  0 TF top-front (nearest top vertex)   1 TL top-left   2 TR top-right
  3 TB top-back                         4 BF bottom-front
  5 BL bottom-left   6 BR bottom-right  7 BB bottom-back

Hidden corners:
  * 3 faces visible (usual view)             -> hidden = {BB}
  * top + ONE side face visible (face-on)    -> hidden = {BB, BR}  or  {BB, BL}
    (BL appears when the image is mirrored, e.g. by horizontal-flip augmentation/TTA)

Method: enumerate every assignment of points to roles that respects the hidden
flags (<= 5040 candidates), score each with the residual of an AFFINE cuboid
fit (exact for a weak-perspective camera, small for a phone camera), keep the
best-fitting class (cube symmetries tie exactly), then break ties with gravity
and left/right rules.

"""
import itertools

import numpy as np

CANON = ["TF", "TL", "TR", "TB", "BF", "BL", "BR", "BB"]
VISIBLE_EDGES = [(0, 1), (0, 2), (0, 4), (1, 3), (2, 3), (1, 5), (2, 6), (4, 5), (4, 6)]
ALL_EDGES = VISIBLE_EDGES + [(3, 7), (5, 7), (6, 7)]

# cube coordinates (a, b, c) per role; c = 1 is the top face
_CUBE = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
                  [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
_A = np.c_[_CUBE, np.ones(8)]
_RESID = np.eye(8) - _A @ np.linalg.pinv(_A)     # projects out everything an affine camera can explain
_VERTICAL = [(0, 4), (1, 5), (2, 6), (3, 7)]     # top -> bottom pairs
_perm_cache = {}


def hidden_edges(hidden_roles):
    """Edges touching a hidden corner (draw these dashed / thin)."""
    return [e for e in ALL_EDGES if e[0] in hidden_roles or e[1] in hidden_roles]


def _candidates(n_hidden):
    """All role assignments: perm[role] = point index (visible points first, hidden last)."""
    if n_hidden in _perm_cache:
        return _perm_cache[n_hidden]
    n_vis = 8 - n_hidden
    vis_pts, hid_pts = list(range(n_vis)), list(range(n_vis, 8))
    role_sets = [(7,)] if n_hidden == 1 else [(6, 7), (5, 7)]       # BB (+ BR or BL)
    out = []
    for H in role_sets:
        vis_roles = [r for r in range(8) if r not in H]
        for hp in itertools.permutations(hid_pts):
            for vp in itertools.permutations(vis_pts):
                perm = np.empty(8, int)
                perm[list(H)] = hp
                perm[vis_roles] = vp
                out.append(perm)
    _perm_cache[n_hidden] = np.array(out)
    return _perm_cache[n_hidden]


def order_corners(visible_pts, hidden_pts):
    """
    visible_pts (6 or 7, 2), hidden_pts (1 or 2, 2)  [6+2 or 7+1 = 8 points]
    -> (ordered (8,2) in CANON order, hidden_roles tuple e.g. (7,) or (6, 7))
       or (None, None) if the input is invalid.
    """
    vis = np.asarray(visible_pts, float).reshape(-1, 2)
    hid = np.asarray(hidden_pts, float).reshape(-1, 2)
    if len(hid) not in (1, 2) or len(vis) + len(hid) != 8:
        return None, None
    pts = np.vstack([vis, hid])
    perms = _candidates(len(hid))

    Q = pts[perms]                                              # (N, 8, 2): role-ordered candidates
    res = (np.einsum("ij,njk->nik", _RESID, Q) ** 2).sum((1, 2))
    best = np.nonzero(res <= res.min() * (1 + 1e-6) + 1e-9)[0]  # equivalent cube symmetries tie exactly

    def rank(i):
        q = Q[i]
        g = sum(q[b, 1] - q[t, 1] for t, b in _VERTICAL)        # tops must be above bottoms
        v1 = q[1, 0] >= q[2, 0]                                 # TL must be left of TR
        v2 = q[0, 1] < q[1:4, 1].max() - 1e-9                   # TF must be the lowest top vertex
        return (g <= 0, v1, v2, -g)

    i = min(best, key=rank)
    hidden_roles = tuple(r for r in range(8) if perms[i][r] >= len(vis))
    return Q[i], hidden_roles
