from collections import defaultdict

import numpy as np


def com_height(contact, com) -> float:
    return float(abs(np.dot(com - contact.point, contact.normal)))


def _contact_vertices(contact, welded):
    if contact.kind == "face":
        if contact.vertex_indices:
            return set(int(i) for i in contact.vertex_indices)
        if contact.face_indices:
            verts = set()
            for fi in contact.face_indices:
                verts.update(int(v) for v in welded.faces[int(fi)])
            return verts
        return set(int(i) for i in welded.faces[contact.index])
    if contact.kind == "edge":
        return set(int(i) for i in welded.edges[contact.index])
    return {int(contact.index)}


def _neighbor_indices(vertex_sets):
    incident = defaultdict(list)
    for i, verts in enumerate(vertex_sets):
        for vertex in verts:
            incident[vertex].append(i)
    neighbors = []
    for i, verts in enumerate(vertex_sets):
        nearby = set()
        for vertex in verts:
            nearby.update(incident[vertex])
        nearby.discard(i)
        neighbors.append(nearby)
    return neighbors


def classify_contacts(contacts, welded, com, height_tol: float):
    heights = [com_height(c, com) for c in contacts]
    verts = [_contact_vertices(c, welded) for c in contacts]
    neighbors = _neighbor_indices(verts)
    types = []
    for i, hi in enumerate(heights):
        neighbor_heights = [heights[j] for j in neighbors[i]]
        if not neighbor_heights:
            types.append("saddle")
            continue
        lower = all(hi <= nh + height_tol for nh in neighbor_heights)
        higher = all(hi >= nh - height_tol for nh in neighbor_heights)
        if lower and not higher:
            types.append("stable")
        elif higher and not lower:
            types.append("unstable")
        else:
            types.append("saddle")
    return types
