"""Pure helpers for building paper-neighbourhood graph data."""
from collections.abc import Callable, Mapping, Sequence
from itertools import zip_longest

Node = dict[str, str]
Edge = dict[str, str]


def _author_node(item: Mapping[str, str]) -> Node | None:
    name = item.get("name", "").strip()
    return {"id": f"author:{name}", "label": name, "kind": "author"} if name else None


def _paper_node(item: Mapping[str, str]) -> Node | None:
    arxiv_id = item.get("arxiv_id", "").strip()
    if not arxiv_id:
        return None
    return {"id": f"paper:{arxiv_id}", "label": item.get("title") or arxiv_id, "kind": "paper"}


def _entries(
    items: Sequence[Mapping[str, str]],
    to_node: Callable[[Mapping[str, str]], Node | None],
    to_edge: Callable[[str], Edge],
) -> list[tuple[Node, Edge]]:
    """Pair each valid neighbour node with the edge that links it to the centre."""
    entries = []
    for item in items:
        node = to_node(item)
        if node:
            entries.append((node, to_edge(node["id"])))
    return entries


def build_neighborhood_graph(
    paper: Mapping[str, str],
    authors: Sequence[Mapping[str, str]],
    cited: Sequence[Mapping[str, str]],
    citing: Sequence[Mapping[str, str]],
    max_nodes: int = 50,
) -> tuple[list[Node], list[Edge]]:
    """Build PyVis-compatible nodes and edges for a one-hop paper neighbourhood.

    When there are more than `max_nodes`, neighbours are taken in turn from
    authors, cited papers and citing papers so every relation stays represented.
    """
    if max_nodes < 1:
        raise ValueError("max_nodes must be at least one")

    center_id = f"paper:{paper['arxiv_id']}"
    nodes = [{
        "id": center_id,
        "label": paper.get("title") or paper["arxiv_id"],
        "kind": "paper",
    }]
    groups = [
        _entries(authors, _author_node,
                 lambda node_id: {"from": node_id, "to": center_id, "label": "WROTE"}),
        _entries(cited, _paper_node,
                 lambda node_id: {"from": center_id, "to": node_id, "label": "CITES"}),
        _entries(citing, _paper_node,
                 lambda node_id: {"from": node_id, "to": center_id, "label": "CITES"}),
    ]

    selected_ids = {center_id}
    for round_entries in zip_longest(*groups):
        for entry in round_entries:
            if entry is None or len(nodes) >= max_nodes:
                continue
            node = entry[0]
            if node["id"] not in selected_ids:
                nodes.append(node)
                selected_ids.add(node["id"])

    edges: list[Edge] = []
    seen: set[tuple[str, str, str]] = set()
    for group in groups:
        for node, edge in group:
            key = (edge["from"], edge["to"], edge["label"])
            if node["id"] in selected_ids and key not in seen:
                edges.append(edge)
                seen.add(key)
    return nodes, edges