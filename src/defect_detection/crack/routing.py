"""
Chinese Postman routing over the crack skeleton graph.

Algorithm
---------
1. Build an 8-connected weighted pixel graph G from the skeleton
   (cardinal edges: weight 1.0; diagonal edges: weight √2).
2. Drop connected components smaller than MIN_COMPONENT_PIXELS.
3. Eulerize G using networkx.algorithms.euler.eulerize, which internally:
     a. Finds all odd-degree vertices.
     b. Computes shortest-path distances between every odd-degree pair.
     c. Finds a min-weight perfect matching and duplicates matched paths,
        making the multigraph Eulerian (every vertex has even degree).
4. Extract an Eulerian circuit via Hierholzer's algorithm
   (nx.eulerian_circuit).
5. Output the ordered (row, col) waypoint walk that covers every crack
   skeleton edge at least once.

Fallback
--------
When a component exceeds MAX_NODES_EULERIZE the min-weight matching step
becomes prohibitively expensive.  For those components we fall back to a
depth-first preorder walk, which still visits every node but may traverse
some edges more than once in a non-optimal order.  Multi-component graphs
are stitched in nearest-neighbour centroid order.
"""
from __future__ import annotations

import math
from typing import FrozenSet, List, Tuple

import networkx as nx
import numpy as np
from networkx.algorithms.euler import eulerize


MIN_COMPONENT_PIXELS: int = 20
# eulerize uses max_weight_matching (O(k³) in odd-degree vertex count k);
# keep components below this threshold for the full Eulerian path.
MAX_NODES_EULERIZE: int = 500

_OFFSETS: Tuple[Tuple[int, int, float], ...] = (
    (-1, -1, math.sqrt(2.0)),
    (-1,  0, 1.0),
    (-1,  1, math.sqrt(2.0)),
    ( 0, -1, 1.0),
    ( 0,  1, 1.0),
    ( 1, -1, math.sqrt(2.0)),
    ( 1,  0, 1.0),
    ( 1,  1, math.sqrt(2.0)),
)


def build_skeleton_graph(skeleton: np.ndarray) -> nx.Graph:
    """
    Build an 8-connected weighted graph from a binary skeleton image.

    Nodes are (row, col) tuples for every foreground pixel.
    Edge weights: 1.0 for cardinal neighbours, √2 for diagonal neighbours.
    """
    sk = np.asarray(skeleton)
    sk_bool = (sk > 127) if sk.dtype != bool else sk.astype(bool)
    G: nx.Graph = nx.Graph()
    if not np.any(sk_bool):
        return G

    rows, cols = np.nonzero(sk_bool)
    nodes = list(zip(rows.tolist(), cols.tolist()))
    node_set = set(nodes)
    G.add_nodes_from(nodes)

    for r, c in nodes:
        for dr, dc, w in _OFFSETS:
            nb = (r + dr, c + dc)
            if nb in node_set and not G.has_edge((r, c), nb):
                G.add_edge((r, c), nb, weight=w)

    return G


def _pick_start(G: nx.Graph) -> Tuple[int, int]:
    leaves = [n for n, d in G.degree() if d == 1]
    return min(leaves) if leaves else min(G.nodes())


def _euler_walk(G: nx.Graph) -> List[Tuple[int, int]]:
    """Eulerize G then extract an Eulerian circuit as an ordered vertex list."""
    if G.number_of_nodes() == 0:
        return []
    if G.number_of_edges() == 0:
        return [next(iter(G.nodes()))]
    H = eulerize(G)
    path: List[Tuple[int, int]] = []
    for u, v in nx.eulerian_circuit(H):
        if not path:
            path.append(u)
        elif path[-1] != u:
            path.append(u)
        path.append(v)
    return path


def _dfs_walk(G: nx.Graph) -> List[Tuple[int, int]]:
    """Depth-first preorder traversal (fallback for very large components)."""
    if G.number_of_nodes() == 0:
        return []
    return list(nx.dfs_preorder_nodes(G, source=_pick_start(G)))


def _centroid(nodes: FrozenSet) -> Tuple[float, float]:
    rs = [p[0] for p in nodes]
    cs = [p[1] for p in nodes]
    return float(np.mean(rs)), float(np.mean(cs))


def _multi_component_walk(
    G: nx.Graph,
    components: List[FrozenSet],
) -> List[Tuple[int, int]]:
    """
    Nearest-neighbour ordering of components by centroid, then walk each.
    """
    comps = list(components)
    largest = max(comps, key=len)
    remaining = [c for c in comps if c is not largest]
    ordered: List[FrozenSet] = [largest]
    last_r, last_c = _centroid(largest)

    while remaining:
        best_i, best_d = 0, float("inf")
        for i, comp in enumerate(remaining):
            cr, cc = _centroid(comp)
            d = (cr - last_r) ** 2 + (cc - last_c) ** 2
            if d < best_d:
                best_d, best_i = d, i
        nxt = remaining.pop(best_i)
        ordered.append(nxt)
        last_r, last_c = _centroid(nxt)

    out: List[Tuple[int, int]] = []
    for comp in ordered:
        sub = G.subgraph(comp).copy()
        n = sub.number_of_nodes()
        seg = _euler_walk(sub) if n <= MAX_NODES_EULERIZE else _dfs_walk(sub)
        out.extend(seg)
    return out


def plan_route(skeleton: np.ndarray) -> Tuple[List[Tuple[int, int]], bool]:
    """
    Chinese Postman traversal of the crack skeleton graph.

    Parameters
    ----------
    skeleton : uint8 or bool image where foreground pixels are crack skeleton.

    Returns
    -------
    waypoints : ordered (row, col) list covering every skeleton edge.
    eulerian  : True if a full Eulerian circuit was computed; False if DFS
                fallback was used for one or more large components.
    """
    G = build_skeleton_graph(skeleton)
    if G.number_of_nodes() == 0:
        return [], True

    components = [
        frozenset(c)
        for c in nx.connected_components(G)
        if len(c) >= MIN_COMPONENT_PIXELS
    ]
    if not components:
        return [], True

    eulerian = all(len(c) <= MAX_NODES_EULERIZE for c in components)

    if len(components) == 1:
        main = G.subgraph(components[0]).copy()
        n = main.number_of_nodes()
        if n <= MAX_NODES_EULERIZE:
            return _euler_walk(main), True
        return _dfs_walk(main), False

    waypoints = _multi_component_walk(G, components)
    return waypoints, eulerian


def route_distance_px(waypoints: List[Tuple[int, int]]) -> float:
    """Total Euclidean pixel distance along the waypoint sequence."""
    if len(waypoints) < 2:
        return 0.0
    pts = np.array(waypoints, dtype=np.float64)
    diffs = np.diff(pts, axis=0)
    return float(np.sum(np.sqrt((diffs ** 2).sum(axis=1))))
