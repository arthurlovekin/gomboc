import numpy as np
from eval.classify import com_height, _contact_vertices, _neighbor_indices

# Cube faces meet at 90° and cube edges at 60° (normal dot 0.5). Cube face-edge
# contacts have normal dot ~0.707 and cube/pyramid edge-vertex contacts ~0.816.
# Nearby contacts of one rest orientation on a 16x32 sphere have normal dot > 0.91.
_SAME_EQUILIBRIUM_MIN_NORMAL_DOT = 0.85

_NEIGHBOR_OFFSETS = tuple(
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
)


def _mesh_height_band(cluster_radius: float, height_tol: float) -> float:
    # COM height among contacts of one smooth-body equilibrium varies on the
    # mesh scale. height_tol and contact_tol are far tighter than that.
    return float(max(height_tol, cluster_radius))


def _pairwise_compatible(contacts, heights, i, j, cluster_radius, height_band) -> bool:
    if np.linalg.norm(contacts[i].point - contacts[j].point) > cluster_radius:
        return False
    if abs(heights[i] - heights[j]) > height_band:
        return False
    if float(np.dot(contacts[i].normal, contacts[j].normal)) < _SAME_EQUILIBRIUM_MIN_NORMAL_DOT:
        return False
    return True


def _spatial_neighbors(points, cluster_radius: float):
    n = len(points)
    neighbors = [[] for _ in range(n)]
    if n == 0:
        return neighbors
    cell = float(cluster_radius) if cluster_radius > 0.0 else 1.0
    keys = np.floor(points / cell).astype(np.int64)
    buckets = {}
    for i, key in enumerate(keys):
        buckets.setdefault((int(key[0]), int(key[1]), int(key[2])), []).append(i)
    radius2 = float(cluster_radius) * float(cluster_radius)
    for i, key in enumerate(keys):
        origin = (int(key[0]), int(key[1]), int(key[2]))
        candidates = []
        for dx, dy, dz in _NEIGHBOR_OFFSETS:
            candidates.extend(buckets.get((origin[0] + dx, origin[1] + dy, origin[2] + dz), ()))
        if not candidates:
            continue
        idx = np.asarray(candidates, dtype=np.int64)
        delta = points[idx] - points[i]
        close = idx[np.einsum("ij,ij->i", delta, delta) <= radius2]
        neighbors[i] = [int(j) for j in close if int(j) != i]
    return neighbors


def _local_complete_linkage_groups(contacts, heights, cluster_radius, height_band):
    """Cluster nearby compatible contacts without chaining around a closed body.

    Each cluster is grown from a seed and a candidate joins only when it stays
    within cluster_radius of every current member and still passes the height
    and normal gates. Spatial hashing keeps neighbor search local.
    """
    n = len(contacts)
    if n == 0:
        return []
    points = np.stack([contact.point for contact in contacts], axis=0)
    neighbors = _spatial_neighbors(points, cluster_radius)
    neighbor_sets = [set(nearby) for nearby in neighbors]
    assigned = np.zeros(n, dtype=bool)
    groups = []
    for seed in range(n):
        if assigned[seed]:
            continue
        members = [seed]
        assigned[seed] = True
        candidates = [
            j for j in neighbors[seed]
            if (not assigned[j]) and _pairwise_compatible(
                contacts, heights, seed, j, cluster_radius, height_band
            )
        ]
        candidates.sort(key=lambda j: float(np.linalg.norm(points[j] - points[seed])))
        for j in candidates:
            if assigned[j]:
                continue
            if all(
                member in neighbor_sets[j]
                and abs(heights[j] - heights[member]) <= height_band
                and float(np.dot(contacts[j].normal, contacts[member].normal))
                >= _SAME_EQUILIBRIUM_MIN_NORMAL_DOT
                for member in members
            ):
                members.append(j)
                assigned[j] = True
        groups.append(members)
    return groups


def cluster_contacts(
    contacts,
    types,
    welded,
    cluster_radius: float,
    com,
    height_tol: float,
    contact_tol: float | None = None,
):
    height_band = _mesh_height_band(cluster_radius, height_tol)
    heights = [com_height(contact, com) for contact in contacts]
    groups = _local_complete_linkage_groups(
        contacts, heights, cluster_radius, height_band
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

    cluster_neighbors = _neighbor_indices([cluster["_verts"] for cluster in clusters])
    for i, cluster in enumerate(clusters):
        neighbor_heights = [clusters[j]["height"] for j in cluster_neighbors[i]]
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
