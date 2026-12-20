import numpy as np
from eval.classify import com_height, _contact_vertices

# Cube faces meet at 90° and cube edges at 60° (normal dot 0.5). Keep a margin
# above that so float noise cannot merge distinct cube-edge equilibria.
_SAME_EQUILIBRIUM_MIN_NORMAL_DOT = 0.6


def _pairwise_compatible(contacts, heights, i, j, cluster_radius, height_band) -> bool:
    if np.linalg.norm(contacts[i].point - contacts[j].point) > cluster_radius:
        return False
    if abs(heights[i] - heights[j]) > height_band:
        return False
    if float(np.dot(contacts[i].normal, contacts[j].normal)) < _SAME_EQUILIBRIUM_MIN_NORMAL_DOT:
        return False
    return True


def _complete_linkage_groups(members, contacts, heights, cluster_radius, height_band):
    """Cluster one compatibility component so every pair stays locally compatible.

    Single-linkage union-find can chain around a closed mesh. Complete linkage
    merges two groups only when every cross pair is within cluster_radius and
    still passes the height and normal gates, so a cluster cannot assemble a
    global shell.
    """
    m = len(members)
    if m <= 1:
        return [list(members)]

    points = np.stack([contacts[i].point for i in members], axis=0)
    normals = np.stack([contacts[i].normal for i in members], axis=0)
    local_heights = np.asarray([heights[i] for i in members], dtype=np.float64)
    delta = points[:, None, :] - points[None, :, :]
    distances = np.linalg.norm(delta, axis=2)
    height_diff = np.abs(local_heights[:, None] - local_heights[None, :])
    normal_dots = normals @ normals.T
    incompatible = (
        (distances > cluster_radius)
        | (height_diff > height_band)
        | (normal_dots < _SAME_EQUILIBRIUM_MIN_NORMAL_DOT)
    )
    distances = distances.astype(np.float64, copy=True)
    distances[incompatible] = np.inf
    np.fill_diagonal(distances, np.inf)

    active = np.ones(m, dtype=bool)
    groups = {i: [members[i]] for i in range(m)}

    while True:
        active_idx = np.flatnonzero(active)
        if active_idx.size < 2:
            break
        sub = distances[np.ix_(active_idx, active_idx)]
        flat = int(np.argmin(sub))
        min_dist = float(sub.flat[flat])
        if not np.isfinite(min_dist) or min_dist > cluster_radius:
            break
        local_i, local_j = divmod(flat, active_idx.size)
        i = int(active_idx[local_i])
        j = int(active_idx[local_j])
        if i == j:
            break
        distances[i, :] = np.maximum(distances[i, :], distances[j, :])
        distances[:, i] = distances[i, :]
        distances[i, i] = np.inf
        distances[j, :] = np.inf
        distances[:, j] = np.inf
        active[j] = False
        groups[i].extend(groups[j])
        del groups[j]

    return [groups[i] for i in np.flatnonzero(active)]


def cluster_contacts(
    contacts,
    types,
    welded,
    cluster_radius: float,
    com,
    height_tol: float,
    contact_tol: float | None = None,
):
    n = len(contacts)
    parent = list(range(n))
    height_band = float(height_tol if contact_tol is None else max(height_tol, contact_tol))
    heights = [com_height(contact, com) for contact in contacts]

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(n):
        for j in range(i + 1, n):
            if _pairwise_compatible(contacts, heights, i, j, cluster_radius, height_band):
                union(i, j)

    components = {}
    for i in range(n):
        components.setdefault(find(i), []).append(i)

    groups = []
    for members in components.values():
        groups.extend(
            _complete_linkage_groups(
                members, contacts, heights, cluster_radius, height_band
            )
        )

    clusters = []
    for members in groups:
        pts = np.stack([contacts[i].point for i in members], axis=0)
        centroid = pts.mean(axis=0)
        rep_local = int(np.argmin(np.linalg.norm(pts - centroid, axis=1)))
        rep_index = members[rep_local]
        kinds = {contacts[i].kind for i in members}
        verts = set()
        for i in members:
            verts |= _contact_vertices(contacts[i], welded)
        clusters.append({
            "mixed": len(kinds) > 1,
            "representative": contacts[rep_index].point.tolist(),
            "member_count": len(members),
            "height": com_height(contacts[rep_index], com),
            "member_indices": members,
            "rep_index": rep_index,
            "_verts": verts,
        })

    for i, cluster in enumerate(clusters):
        neighbor_heights = [
            other["height"] for j, other in enumerate(clusters)
            if i != j and cluster["_verts"] & other["_verts"]
        ]
        hi = cluster["height"]
        if not neighbor_heights:
            cluster["type"] = "saddle"
        else:
            lower = all(hi <= nh + height_tol for nh in neighbor_heights)
            higher = all(hi >= nh - height_tol for nh in neighbor_heights)
            if lower and not higher:
                cluster["type"] = "stable"
            elif higher and not lower:
                cluster["type"] = "unstable"
            else:
                cluster["type"] = "saddle"

    for cluster in clusters:
        del cluster["_verts"]
        del cluster["rep_index"]
    return clusters


def median_edge_length(welded) -> float:
    lengths = np.linalg.norm(
        welded.vertices[welded.edges[:, 0]] - welded.vertices[welded.edges[:, 1]],
        axis=1,
    )
    return float(np.median(lengths))
