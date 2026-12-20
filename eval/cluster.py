import numpy as np
from eval.classify import com_height, _contact_vertices


def cluster_contacts(contacts, types, welded, cluster_radius: float, com, height_tol: float):
    n = len(contacts)
    parent = list(range(n))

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
            if np.linalg.norm(contacts[i].point - contacts[j].point) <= cluster_radius:
                union(i, j)

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    clusters = []
    for members in groups.values():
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
