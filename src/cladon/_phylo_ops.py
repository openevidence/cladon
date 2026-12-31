"""Newick parsing, outgroup/midpoint rooting, starting/constraint trees, and partition-file parsing."""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple


@dataclass
class _NwkNode:
    label: str = ""
    length: Optional[float] = None
    children: List["_NwkNode"] = field(default_factory=list)


def _quote_newick_label(nm: str) -> str:
    if not nm or any(c <= " " or c in "():,;[]'\"" for c in nm):
        return "'" + nm.replace("'", "''") + "'"
    return nm


def _strip_newick_comments(s: str) -> str:
    out = []
    in_sq = False
    depth = 0
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "'" and depth == 0:
            in_sq = not in_sq
            out.append(ch)
        elif not in_sq and ch == "[":
            depth += 1
        elif not in_sq and ch == "]" and depth > 0:
            depth -= 1
        elif depth == 0:
            out.append(ch)
        i += 1
    return "".join(out)


def _parse_newick_tree(text: str) -> _NwkNode:
    s = _strip_newick_comments(text).strip()
    if not s:
        raise ValueError("Empty Newick tree string.")
    if not s.endswith(";"):
        raise ValueError("Invalid Newick tree: missing terminating ';'.")
    s = s[:-1].strip()
    n = len(s)
    pos = [0]

    def skip_ws() -> None:
        while pos[0] < n and s[pos[0]].isspace():
            pos[0] += 1

    def read_label() -> str:
        skip_ws()
        if pos[0] >= n:
            return ""
        if s[pos[0]] == "'":
            pos[0] += 1
            chars = []
            while pos[0] < n:
                if s[pos[0]] == "'":
                    if pos[0] + 1 < n and s[pos[0] + 1] == "'":
                        chars.append("'")
                        pos[0] += 2
                    else:
                        pos[0] += 1
                        break
                else:
                    chars.append(s[pos[0]])
                    pos[0] += 1
            return "".join(chars)
        start = pos[0]
        while pos[0] < n and s[pos[0]] not in "(),:;":
            pos[0] += 1
        return s[start:pos[0]].strip()

    def read_length() -> Optional[float]:
        skip_ws()
        if pos[0] < n and s[pos[0]] == ":":
            pos[0] += 1
            skip_ws()
            start = pos[0]
            while pos[0] < n and s[pos[0]] not in "(),;":
                pos[0] += 1
            raw = s[start:pos[0]].strip()
            if not raw:
                return None
            val = float(raw)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite branch length in Newick: {raw!r}")
            return max(0.0, val)
        return None

    # One explicit stack: ladder-like trees are as deep as they have taxa.
    root = _NwkNode()
    node, parents = root, []
    while True:
        skip_ws()
        if pos[0] < n and s[pos[0]] == "(" and not node.children:
            pos[0] += 1
            child = _NwkNode()
            node.children.append(child)
            parents.append(node)
            node = child
            continue
        node.label = read_label()
        node.length = read_length()
        while parents:
            skip_ws()
            if pos[0] < n and s[pos[0]] == ",":
                pos[0] += 1
                child = _NwkNode()
                parents[-1].children.append(child)
                node = child
                break
            if pos[0] < n and s[pos[0]] == ")":
                pos[0] += 1
                node = parents.pop()
                node.label = read_label()
                node.length = read_length()
                continue
            raise ValueError(f"Malformed Newick near position {pos[0]}")
        else:
            break
    skip_ws()
    if pos[0] != n:
        raise ValueError(f"Unexpected trailing characters in Newick at position {pos[0]}: {s[pos[0]:pos[0]+20]!r}")
    return root


def _length_text(x: float) -> str:
    """Branch length in plain decimals, which every reader of Newick understands."""
    return f"{x:.10f}".rstrip("0").rstrip(".")


def _format_newick(root: _NwkNode) -> str:
    """Newick text of a parsed tree: labels of leaves quoted where needed, those of inner nodes (supports) as they are."""
    out: List[str] = []
    stack: List[object] = [root]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            out.append(item)
            continue
        assert isinstance(item, _NwkNode)
        length = f":{_length_text(item.length)}" if item.length is not None else ""
        if not item.children:
            out.append((_quote_newick_label(item.label) if item.label else "") + length)
            continue
        out.append("(")
        stack.append(")" + item.label + length)
        for k in range(len(item.children) - 1, -1, -1):
            stack.append(item.children[k])
            if k:
                stack.append(",")
    return "".join(out) + ";"


@dataclass
class _UndirectedTree:
    # Nodes 0..n_nodes-1; leaf_names[u] is non-None iff u is a leaf.
    leaf_names: Dict[int, str]
    # Undirected edges: (u, v, length, support_label)
    edges: List[Tuple[int, int, float, str]]
    adj: Dict[int, List[Tuple[int, int]]]
    edge_has_len: List[bool] = field(default_factory=list)  # node -> list of (neighbor, edge_idx)

    @classmethod
    def from_newick(cls, text: str) -> "_UndirectedTree":
        root = _parse_newick_tree(text)
        leaf_names: Dict[int, str] = {}
        edges: List[Tuple[int, int, float, str]] = []
        edge_has_len: List[bool] = []
        n_nodes = 0
        root_id = 0
        stack: List[Tuple[_NwkNode, int]] = [(root, -1)]
        while stack:
            nd, up = stack.pop()
            u = n_nodes
            n_nodes += 1
            if not nd.children:
                leaf_names[u] = nd.label
            if up >= 0:
                edges.append((up, u, 0.0 if nd.length is None else float(nd.length), nd.label if nd.children else ""))
                edge_has_len.append(nd.length is not None)
            stack.extend((ch, u) for ch in reversed(nd.children))

        if len(leaf_names) != len(set(leaf_names.values())):
            seen_l = set(); dups_l = []
            for nm in leaf_names.values():
                if nm in seen_l and nm not in dups_l: dups_l.append(nm)
                seen_l.add(nm)
            raise ValueError(f"Duplicate leaf label(s) in Newick tree: {dups_l[:5]}")
        # Suppress degree-2 root node cleanly while preserving total branch length & support!
        adj: Dict[int, List[Tuple[int, int]]] = {i: [] for i in range(n_nodes)}
        for ei, (u, v, _, _) in enumerate(edges):
            adj[u].append((v, ei))
            adj[v].append((u, ei))

        if root_id not in leaf_names and len(adj[root_id]) == 2:
            (n1, e1), (n2, e2) = adj[root_id]
            bl1, sup1 = edges[e1][2], edges[e1][3]
            bl2, sup2 = edges[e2][2], edges[e2][3]
            sup = sup1 or sup2
            keep_edges = [ed for idx, ed in enumerate(edges) if idx not in (e1, e2)]
            keep_hl = [hl for idx, hl in enumerate(edge_has_len) if idx not in (e1, e2)]
            keep_edges.append((n1, n2, bl1 + bl2, sup))
            keep_hl.append(edge_has_len[e1] or edge_has_len[e2])
            # Remap node IDs densely
            used = sorted({u for u, v, _, _ in keep_edges} | {v for u, v, _, _ in keep_edges})
            remap = {old: new for new, old in enumerate(used)}
            new_leaves = {remap[u]: nm for u, nm in leaf_names.items() if u in remap}
            new_edges = [(remap[u], remap[v], bl, sp) for u, v, bl, sp in keep_edges]
            new_adj: Dict[int, List[Tuple[int, int]]] = {i: [] for i in range(len(used))}
            for ei, (u, v, _, _) in enumerate(new_edges):
                new_adj[u].append((v, ei))
                new_adj[v].append((u, ei))
            return cls(leaf_names=new_leaves, edges=new_edges, adj=new_adj, edge_has_len=keep_hl)

        return cls(leaf_names=leaf_names, edges=edges, adj=adj, edge_has_len=edge_has_len)

    def subtree_leaves(self, start: int, blocked: int) -> Set[str]:
        res: Set[str] = set()
        stack = [(start, blocked)]
        while stack:
            u, par = stack.pop()
            if u in self.leaf_names:
                res.add(self.leaf_names[u])
            for nb, _ in self.adj[u]:
                if nb != par:
                    stack.append((nb, u))
        return res

    def _emit_rooted_on_edge(self, ei: int, frac_u: float = 0.5) -> str:
        u, v, bl, sup = self.edges[ei]
        bl_u = max(0.0, float(bl) * float(frac_u))
        bl_v = max(0.0, float(bl) * (1.0 - float(frac_u)))

        def fmt_node(top: int, away: int, top_bl: float, top_sup: str) -> str:
            order = [(top, away, top_bl, top_sup)]
            for cur, par, _, _ in order:
                if cur not in self.leaf_names:
                    order.extend((nb, cur, self.edges[k][2], self.edges[k][3]) for nb, k in self.adj[cur] if nb != par)
            text: Dict[int, List[str]] = {}
            for cur, par, edge_bl, edge_sup in reversed(order):
                if cur in self.leaf_names:
                    s = f"{_quote_newick_label(self.leaf_names[cur])}:{_length_text(edge_bl)}"
                else:
                    s = f"({','.join(sorted(text.pop(cur)))}){edge_sup}:{_length_text(edge_bl)}"
                text.setdefault(par, []).append(s)
            return text[away][0]

        u_int = u not in self.leaf_names
        v_int = v not in self.leaf_names
        if u_int and v_int and sup:
            lu_bare = fmt_node(u, v, bl_u, "")
            rv_bare = fmt_node(v, u, bl_v, "")
            if lu_bare <= rv_bare:
                left = fmt_node(u, v, bl_u, sup)
                right = rv_bare
            else:
                left = lu_bare
                right = fmt_node(v, u, bl_v, sup)
        else:
            left = fmt_node(u, v, bl_u, sup if u_int else "")
            right = fmt_node(v, u, bl_v, sup if (v_int and not u_int) else "")
        pair = sorted([left, right])
        return f"({pair[0]},{pair[1]});"


def scale_newick_supports(newick: str, scale: int = 1) -> str:
    """Structurally scale internal node support values in a Newick tree between [0,1] and [0,100]."""
    sc = int(scale)
    if sc == 1:
        return newick
    if sc != 100:
        raise ValueError(f"Unsupported support_scale={scale!r} (expected 1 or 100)")
    root = _parse_newick_tree(newick)
    stack = [root]
    while stack:
        node = stack.pop()
        stack.extend(node.children)
        if node.children and node.label:
            try:
                node.label = f"{float(node.label) * 100.0:.2f}"
            except ValueError:
                pass
    return _format_newick(root)


def patristic_distances(newick: str) -> Dict[Tuple[str, str], float]:
    """Compute exact pairwise leaf-to-leaf patristic distances from a Newick string."""
    ut = _UndirectedTree.from_newick(newick)
    dists: Dict[Tuple[str, str], float] = {}
    for src, nm_s in ut.leaf_names.items():
        stack = [(src, -1, 0.0)]
        while stack:
            u, par, d = stack.pop()
            if u in ut.leaf_names and u != src:
                nm_t = ut.leaf_names[u]
                if nm_s < nm_t:
                    dists[(nm_s, nm_t)] = d
            for nb, ei in ut.adj[u]:
                if nb != par:
                    stack.append((nb, u, d + ut.edges[ei][2]))
    return dists


def reroot_outgroup(newick: str, outgroup: Sequence[str] | str) -> str:
    """Reroot a Newick tree strictly on the named outgroup taxon or monophyletic clade."""
    if isinstance(outgroup, str):
        og_list = [x.strip() for x in outgroup.split(",") if x.strip()]
    else:
        og_list = [str(x).strip() for x in outgroup if str(x).strip()]
    if not og_list:
        raise ValueError("Outgroup must name at least one taxon.")
    ut = _UndirectedTree.from_newick(newick)
    all_taxa = set(ut.leaf_names.values())
    og_set = set(og_list)
    missing = sorted(og_set - all_taxa)
    if missing:
        raise ValueError(f"Outgroup taxon(s) not found in tree: {', '.join(missing[:5])}")
    if og_set == all_taxa:
        raise ValueError("Outgroup cannot contain every taxon in the tree.")
    for ei, (u, v, _, _) in enumerate(ut.edges):
        side_u = ut.subtree_leaves(u, v)
        if side_u == og_set or (all_taxa - side_u) == og_set:
            return ut._emit_rooted_on_edge(ei, frac_u=0.5)
    raise ValueError(
        f"Specified multi-taxon outgroup ({', '.join(sorted(og_set)[:5])}) is not monophyletic in the inferred tree."
    )


def reroot_midpoint(newick: str) -> str:
    """Reroot a Newick tree at the exact midpoint of its longest leaf-to-leaf patristic path."""
    ut = _UndirectedTree.from_newick(newick)
    if len(ut.leaf_names) < 2 or not ut.edges:
        return newick

    def farthest(start: int) -> Tuple[int, float, Dict[int, Tuple[int, int, float]]]:
        parent: Dict[int, Tuple[int, int, float]] = {start: (-1, -1, 0.0)}
        best_u, best_d = start, -1.0
        stack = [(start, -1, 0.0)]
        while stack:
            u, par, d = stack.pop()
            if u in ut.leaf_names and (d > best_d or (d == best_d and ut.leaf_names[u] < ut.leaf_names.get(best_u, ""))):
                best_u, best_d = u, d
            for nb, ei in ut.adj[u]:
                if nb != par:
                    bl = ut.edges[ei][2]
                    parent[nb] = (u, ei, bl)
                    stack.append((nb, u, d + bl))
        return best_u, best_d, parent

    seed = min(ut.leaf_names.keys(), key=lambda k: ut.leaf_names[k])
    end1, _, _ = farthest(seed)
    end2, diam, par_map = farthest(end1)
    if diam <= 0.0:
        return ut._emit_rooted_on_edge(0, frac_u=0.5)

    # Walk back from end2 -> end1 to find the edge crossing diam / 2
    half = 0.5 * diam
    acc = 0.0
    cur = end2
    while cur != end1:
        prev, ei, bl = par_map[cur]
        if acc + bl >= half - 1e-12:
            # Place root along edge `ei` at distance (half - acc) from `cur` toward `prev`
            u, v, ebl, _ = ut.edges[ei]
            d_from_cur = min(bl, max(0.0, half - acc))
            frac_u = (d_from_cur / ebl) if (cur == u and ebl > 0) else (1.0 - d_from_cur / ebl if ebl > 0 else 0.5)
            frac_u = min(1.0 - 1e-6, max(1e-6, frac_u))
            return ut._emit_rooted_on_edge(ei, frac_u=frac_u)
        acc += bl
        cur = prev
    return ut._emit_rooted_on_edge(0, frac_u=0.5)


def read_newick_text(path_or_nwk: str | os.PathLike[str]) -> str:
    s = str(path_or_nwk).strip()
    if s.endswith(";") and "(" in s:
        return s
    p = Path(path_or_nwk)
    if p.is_file():
        return p.read_text(encoding="utf-8-sig").strip()
    raise ValueError(f"Tree file not found and not a valid inline Newick string: {path_or_nwk!r}")


def newick_to_unrooted_edges(
    path_or_nwk: str | os.PathLike[str], taxon_names: Sequence[str]
) -> List[Tuple[int, int, float]]:
    """Parse a user starting tree (-t) and map it onto canonical unrooted binary edges (0..N-1 leaves, N..2N-3 internals)."""
    text = read_newick_text(path_or_nwk)
    ut = _UndirectedTree.from_newick(text)
    expected = set(taxon_names)
    found = set(ut.leaf_names.values())
    if found != expected:
        missing = sorted(expected - found)
        extra = sorted(found - expected)
        raise ValueError(
            f"Starting tree taxon set does not match alignment (missing={missing[:4]}, extra={extra[:4]})."
        )
    name_to_idx = {nm: i for i, nm in enumerate(taxon_names)}
    N = len(taxon_names)
    # Build mutable adjacency resolving any polytomy (deg > 3) deterministically into binary nodes!
    adj: Dict[int, List[Tuple[int, float]]] = {u: [] for u in ut.adj}
    for ei, (u, v, bl, _) in enumerate(ut.edges):
        has_l = ut.edge_has_len[ei] if ei < len(ut.edge_has_len) else (float(bl) > 0.0)
        eff_bl = max(1e-6, float(bl)) if has_l else 0.05
        adj[u].append((v, eff_bl))
        adj[v].append((u, eff_bl))
    while True:
        deg2 = [u for u, nbs in adj.items() if u not in ut.leaf_names and len(nbs) == 2]
        if not deg2:
            break
        u = deg2[0]
        (a, bla), (b, blb) = adj.pop(u)
        bl_new = max(1e-5, bla + blb)
        adj[a] = [(b if nb == u else nb, bl_new if nb == u else d) for nb, d in adj[a]]
        adj[b] = [(a if nb == u else nb, bl_new if nb == u else d) for nb, d in adj[b]]

    next_id = max(adj.keys()) + 1
    while True:
        poly = [u for u, nbs in adj.items() if len(nbs) > 3]
        if not poly:
            break
        u = poly[0]
        nbs = adj[u]
        # Peel off the last 2 neighbors onto a new internal node connected to u by a tiny edge 1e-5
        (a, bla) = nbs.pop()
        (b, blb) = nbs.pop()
        w = next_id
        next_id += 1
        adj[w] = [(u, 1e-5), (a, bla), (b, blb)]
        adj[u].append((w, 1e-5))
        adj[a] = [(w if nb == u else nb, d) for nb, d in adj[a]]
        adj[b] = [(w if nb == u else nb, d) for nb, d in adj[b]]

    # Remap leaves to 0..N-1 and internals to N..2N-3
    node_map: Dict[int, int] = {}
    for old_u, nm in ut.leaf_names.items():
        node_map[old_u] = name_to_idx[nm]
    cur_int = N
    for old_u in sorted(adj.keys()):
        if old_u not in node_map:
            node_map[old_u] = cur_int
            cur_int += 1
    edges_out: List[Tuple[int, int, float]] = []
    seen = set()
    for old_u, nbs in adj.items():
        mu = node_map[old_u]
        for old_v, bl in nbs:
            mv = node_map[old_v]
            key = (min(mu, mv), max(mu, mv))
            if key not in seen:
                seen.add(key)
                edges_out.append((key[0], key[1], bl))
    if len(edges_out) != 2 * N - 3:
        raise ValueError(f"Starting tree could not be converted to a valid binary unrooted tree (got {len(edges_out)} edges for N={N}).")
    return edges_out


def extract_constraint_splits(
    path_or_nwk: str | os.PathLike[str], taxon_names: Sequence[str]
) -> List[Tuple[int, int]]:
    """Extract & strictly validate non-trivial bipartitions (mask_bitint, side_bitint) from a constraint Newick (-g)."""
    text = read_newick_text(path_or_nwk)
    root = _parse_newick_tree(text)
    raw_leaves: List[str] = []
    stack = [root]
    while stack:
        nd = stack.pop()
        if nd.children:
            stack.extend(nd.children)
        elif nd.label:
            raw_leaves.append(nd.label)
    if len(raw_leaves) != len(set(raw_leaves)):
        raise ValueError("Constraint tree contains duplicate taxon labels.")
    ut = _UndirectedTree.from_newick(text)
    name_to_idx = {nm: i for i, nm in enumerate(taxon_names)}
    found = set(ut.leaf_names.values())
    missing = sorted(found - set(name_to_idx))
    if missing:
        raise ValueError(f"Constraint tree contains taxon(s) not in alignment: {', '.join(missing[:5])}")
    if len(found) < 4:
        return []
    mask_int = 0
    for nm in found:
        mask_int |= 1 << name_to_idx[nm]
    splits: Set[Tuple[int, int]] = set()
    for u, v, _, _ in ut.edges:
        side = ut.subtree_leaves(u, v)
        if 2 <= len(side) <= len(found) - 2:
            sb = 0
            for nm in side:
                sb |= 1 << name_to_idx[nm]
            comp = mask_int ^ sb
            canon = min(sb, comp)
            splits.add((mask_int, canon))
    out = sorted(splits)
    for i in range(len(out)):
        mi, si = out[i]
        for j in range(i + 1, len(out)):
            mj, sj = out[j]
            m_both = mi & mj
            a1 = (si & m_both) & (sj & m_both)
            a2 = (si & m_both) & ((mj ^ sj) & m_both)
            b1 = ((mi ^ si) & m_both) & (sj & m_both)
            b2 = ((mi ^ si) & m_both) & ((mj ^ sj) & m_both)
            if not (a1 == 0 or a2 == 0 or b1 == 0 or b2 == 0):
                raise ValueError("Constraint tree contains mutually incompatible splits.")
    return out


def _split_compatible(split_a: int, full_mask: int, c_mask: int, c_side: int) -> bool:
    a1 = split_a & c_side
    a2 = split_a & (c_mask ^ c_side)
    b = full_mask ^ split_a
    b1 = b & c_side
    b2 = b & (c_mask ^ c_side)
    return (a1 == 0) or (a2 == 0) or (b1 == 0) or (b2 == 0)


def check_tree_satisfies_constraints(
    newick: str, constraint_splits: Sequence[Tuple[int, int]], taxon_names: Sequence[str]
) -> bool:
    """Return True iff every non-trivial split of `newick` is compatible with AND displays all `constraint_splits`."""
    if not constraint_splits:
        return True
    ut = _UndirectedTree.from_newick(newick)
    name_to_idx = {nm: i for i, nm in enumerate(taxon_names)}
    N = len(taxon_names)
    full_mask = (1 << N) - 1
    tree_splits = []
    for u, v, _, _ in ut.edges:
        side = ut.subtree_leaves(u, v)
        if 2 <= len(side) <= N - 2:
            sb = 0
            for nm in side:
                sb |= 1 << name_to_idx[nm]
            tree_splits.append(sb)
    for c_mask, c_side in constraint_splits:
        c_other = c_mask ^ c_side
        # Check compatibility of every tree split with this constraint
        for ts in tree_splits:
            if not _split_compatible(ts, full_mask, c_mask, c_side):
                return False
        # And verify the constraint split is actually displayed in the tree!
        displayed = any(
            ((ts & c_mask) == c_side) or ((ts & c_mask) == c_other)
            for ts in tree_splits
        )
        if not displayed:
            return False
    return True


def build_constrained_starting_edges(
    taxon_names: Sequence[str],
    constraint_splits: Sequence[Tuple[int, int]],
    nearest: Callable[[int, List[int]], int],
) -> List[Tuple[int, int, float]]:
    """Construct a guaranteed binary unrooted tree (0..N-1 leaves, N..2N-3 internals) displaying every constraint split.
    Taxa outside the constraint join next to nearest(taxon, taxa in the tree)."""
    N = len(taxon_names)
    # Build rooted cluster hierarchy on constrained taxa first, then insert the remaining taxa next to their nearest neighbours.

    c_mask = constraint_splits[0][0]
    constrained_taxa = [i for i in range(N) if (c_mask >> i) & 1]
    unconstrained_taxa = [i for i in range(N) if not ((c_mask >> i) & 1)]

    # Pick canonical root taxon among constrained_taxa; orient each constraint split away from root_tax
    root_tax = constrained_taxa[0]
    clades: List[int] = []
    for _, c_side in constraint_splits:
        cl = (c_mask ^ c_side) if ((c_side >> root_tax) & 1) else c_side
        clades.append(cl)
    # Include the full-minus-root clade and all singleton clades
    full_minus_root = c_mask ^ (1 << root_tax)
    clades.append(full_minus_root)
    for t in constrained_taxa:
        if t != root_tax:
            clades.append(1 << t)
    clades = sorted(set(clades), key=lambda m: (m.bit_count(), m))

    # Build parent links for strict inclusion poset of clades
    parent_clade: Dict[int, int] = {}
    for cl in clades:
        if cl == full_minus_root:
            continue
        for cand in clades:
            if cand != cl and (cand & cl) == cl:
                parent_clade[cl] = cand
                break

    children: Dict[int, List[int]] = {cl: [] for cl in clades}
    for cl, par in parent_clade.items():
        children[par].append(cl)

    # Convert clade hierarchy into unrooted binary tree over `constrained_taxa`
    next_int = N
    adj: Dict[int, List[Tuple[int, float]]] = {}

    def add_edge(a: int, b: int, bl: float = 0.05) -> None:
        adj.setdefault(a, []).append((b, bl))
        adj.setdefault(b, []).append((a, bl))

    # Clades come smallest first, so the parts of each are there before it; multifurcations are resolved one part at a time.
    top: Dict[int, int] = {}
    for cl in clades:
        if cl.bit_count() == 1:
            top[cl] = cl.bit_length() - 1
            continue
        cur = top[children[cl][0]]
        for k in children[cl][1:]:
            u = next_int
            next_int += 1
            add_edge(u, cur, 0.05)
            add_edge(u, top[k], 0.05)
            cur = u
        top[cl] = cur
    add_edge(root_tax, top[full_minus_root], 0.05)

    # Splitting an edge leaves every split of the tree displayed, so the other taxa can go anywhere: next to the most similar one.
    present = list(constrained_taxa)
    for tx in unconstrained_taxa:
        u = nearest(tx, present)
        v, bl = adj[u][0]
        w = next_int
        next_int += 1
        adj[u] = [(nb, d) for nb, d in adj[u] if nb != v]
        adj[v] = [(nb, d) for nb, d in adj[v] if nb != u]
        add_edge(u, w, max(1e-4, 0.5 * bl))
        add_edge(w, v, max(1e-4, 0.5 * bl))
        add_edge(w, tx, 0.05)
        present.append(tx)

    # Densify internal IDs to N..2N-3
    internals = sorted(u for u in adj.keys() if u >= N)
    remap = {old: N + idx for idx, old in enumerate(internals)}
    edges_out: List[Tuple[int, int, float]] = []
    seen = set()
    for u, nbs in adj.items():
        mu = u if u < N else remap[u]
        for v, bl in nbs:
            mv = v if v < N else remap[v]
            k = (min(mu, mv), max(mu, mv))
            if k not in seen:
                seen.add(k)
                edges_out.append((k[0], k[1], bl))
    return edges_out


@dataclass
class PartitionSpec:
    name: str
    model: str        # "DNA", "GTR", "LG", "WAG", "JTT", "Q.pfam", "AUTO", etc.
    sites: List[int]  # 0-based site column indices


def _parse_site_spec(spec: str, n_sites: int) -> List[int]:
    sites: List[int] = []
    for tok in re.split(r"[,\s]+", spec.strip()):
        if not tok:
            continue
        stride = 1
        if "\\" in tok:
            tok, st_s = tok.split("\\", 1)
            stride = int(st_s)
            if stride < 1:
                raise ValueError(f"Invalid partition stride in {tok}\\{st_s}")
        if "-" in tok:
            a_s, b_s = tok.split("-", 1)
            a = int(a_s)
            b = n_sites if b_s.strip() in (".", "") else int(b_s)
            if a < 1 or b < a or b > n_sites:
                raise ValueError(f"Partition site range {a}-{b} out of bounds for alignment length {n_sites}.")
            sites.extend(range(a - 1, b, stride))
        else:
            pos = int(tok)
            if pos < 1 or pos > n_sites:
                raise ValueError(f"Partition site index {pos} out of bounds for alignment length {n_sites}.")
            sites.append(pos - 1)
    if not sites:
        raise ValueError(f"Empty partition site specification: {spec!r}")
    return sites


# Empirical amino-acid matrices that partition files name. Only the ones CLADON has are fitted; for the others the best of those is chosen.
PROTEIN_MATRICES = frozenset((
    "LG", "WAG", "JTT", "Q.PFAM", "DAYHOFF", "DCMUT", "JTTDCMUT", "VT", "BLOSUM62", "PMB", "FLU", "FLAVI", "HIVB", "HIVW",
    "MTREV", "MTMAM", "MTART", "MTZOA", "MTMET", "MTVER", "MTINV", "CPREV", "RTREV", "GONNET", "POISSON", "GTR20",
))


def normalize_partition_model(model_str: str) -> Tuple[str, str]:
    """Alphabet and exchangeabilities of an IQ-TREE/RAxML model string (e.g. 'LG+F+G4', 'GTR+F+I+G4', 'HKY+G4', 'DNA', 'AUTO').
    Rates always follow four Gamma categories, and nucleotides the general reversible model, which contains the simpler ones."""
    m = model_str.strip().upper()
    if not m or m == "AUTO":
        return "auto", "AUTO"
    toks = [t.strip() for t in m.split("+") if t.strip()]
    base = toks[0] if toks else m
    has_f = "F" in toks[1:]
    if base in ("RNA",):
        return "rna", "GTR"
    if base in ("DNA", "GTR", "JC", "JC69", "K80", "K2P", "F81", "HKY", "HKY85", "TN93", "TIM", "TIM2", "TIM3", "TVM", "SYM"):
        return "dna", "GTR"
    if base in ("PROTEIN", "AA"):
        return "protein", "AUTO"
    canon = "Q.PFAM" if base == "QPFAM" else base
    full = f"{canon}+F" if has_f else canon
    if canon in PROTEIN_MATRICES or canon.startswith("Q."):
        return "protein", full
    return "auto", full


def parse_partition_file(path: str | os.PathLike[str], n_sites: int) -> List[PartitionSpec]:
    """Parse NEXUS SETS (CHARSET/CHARPARTITION) or RAxML/IQ-TREE partition files, rejecting duplicate/overlapping sites."""
    txt = Path(path).read_text(encoding="utf-8-sig")
    up = txt.upper()
    parts: List[PartitionSpec] = []
    if "#NEXUS" in up or "BEGIN SETS" in up or "CHARSET" in up:
        out_ch: List[str] = []
        depth = 0
        for ch in txt:
            if ch == "[":
                depth += 1
            elif ch == "]":
                if depth > 0:
                    depth -= 1
            elif depth == 0:
                out_ch.append(ch)
        clean = "".join(out_ch)
        charsets: Dict[str, List[int]] = {}
        order: List[str] = []
        models: Dict[str, str] = {}
        for m in re.finditer(r"CHARSET\s+([^\s=]+)\s*=\s*([^;]+);", clean, flags=re.IGNORECASE):
            nm = m.group(1).strip().strip("'\"")
            sites = _parse_site_spec(m.group(2), n_sites)
            charsets[nm] = sites
            if nm not in order:
                order.append(nm)
        for m in re.finditer(r"CHARPARTITION\s+[^\s=]+\s*=\s*([^;]+);", clean, flags=re.IGNORECASE):
            for item in re.sub(r"\{[^}]*\}", "", m.group(1)).split(","):      # fitted values, e.g. GTR{1.2,0.8,..}+G4{0.5}: gene{0.7}
                item = item.strip()
                if ":" in item:
                    mod, cname = item.split(":", 1)
                    models[cname.strip().strip("'\"")] = mod.strip().upper()
        for nm in order:
            parts.append(PartitionSpec(name=nm, model=models.get(nm, "AUTO"), sites=charsets[nm]))
    else:
        for raw in txt.splitlines():
            ln = raw.strip()
            if not ln or ln.startswith("#"):
                continue
            if "=" not in ln:
                raise ValueError(f"Malformed RAxML partition line (expected 'MODEL, name = range'): {ln!r}")
            lhs, rhs = ln.split("=", 1)
            if "," in lhs:
                mod, nm = lhs.split(",", 1)
                mod = mod.strip().upper()
                nm = nm.strip()
            else:
                mod = "AUTO"
                nm = lhs.strip()
            sites = _parse_site_spec(rhs, n_sites)
            parts.append(PartitionSpec(name=nm, model=mod, sites=sites))
    if not parts:
        raise ValueError(f"No partitions found in {path!r}")
    seen_sites: Set[int] = set()
    for p in parts:
        local_seen: Set[int] = set()
        for s in p.sites:
            if s in local_seen:
                raise ValueError(f"Partition {p.name!r} contains duplicate site index {s + 1}.")
            if s in seen_sites:
                raise ValueError(f"Overlapping site index {s + 1} across partitions (conflict in {p.name!r}).")
            local_seen.add(s)
            seen_sites.add(s)
    return parts


def build_codon_partitions(n_sites: int) -> List[PartitionSpec]:
    """Build 3 codon-position partitions (1st, 2nd, 3rd codon positions) for --alphabet codon."""
    if n_sites < 3:
        raise ValueError(f"Codon-partitioned tree inference requires >= 3 alignment columns (got {n_sites}).")
    out = []
    for pos in range(3):
        cols = list(range(pos, n_sites, 3))
        if cols:
            out.append(PartitionSpec(name=f"codon_pos{pos + 1}", model="DNA", sites=cols))
    return out
