"""Tree-Edit-Distance-based Similarity (TEDS, Zhong et al. 2020).

``TEDS = 1 - EditDist(T_pred, T_gt) / max(|T_pred|, |T_gt|)`` on the HTML trees of the two
tables. With ``structure_only=True`` (S-TEDS) cell contents are ignored. Location tokens
``<x_i><y_j>`` are removed before parsing.
"""

from __future__ import annotations

from apted import APTED, Config
from apted.helpers import Tree
from lxml import html as lxml_html

from fasttab.data.html_parsing import strip_location_tokens


class _TableTree(Tree):
    def __init__(self, tag, colspan=None, rowspan=None, content=None, *children):
        self.tag = tag
        self.colspan = colspan
        self.rowspan = rowspan
        self.content = content
        self.children = list(children)

    def bracket(self) -> str:
        if self.tag == "td":
            result = f'"tag": {self.tag}, "colspan": {self.colspan}, "rowspan": {self.rowspan}, "text": {self.content}'
        else:
            result = f'"tag": {self.tag}'
        return "{" + result + "".join(child.bracket() for child in self.children) + "}"


def _levenshtein(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


class _TEDSConfig(Config):
    def rename(self, node1, node2):
        if node1.tag != node2.tag or node1.colspan != node2.colspan or node1.rowspan != node2.rowspan:
            return 1.0
        if node1.tag == "td" and (node1.content or node2.content):
            return _levenshtein(node1.content, node2.content) / max(len(node1.content), len(node2.content))
        return 0.0


def _span(node, name: str) -> int:
    value = node.attrib.get(name, "1")
    return int(value) if str(value).isdigit() else 1


def _tokens(node) -> list[str]:
    tokens = [f"<{node.tag}>"]
    if node.text:
        tokens += list(node.text)
    for child in node:
        tokens += _tokens(child)
        if child.tail:
            tokens += list(child.tail)
    tokens.append(f"</{node.tag}>")
    return tokens


def _convert(node, structure_only: bool) -> _TableTree:
    if node.tag == "td":  # same convention as the official PubTabNet implementation
        content = [] if structure_only else _tokens(node)[1:-1]
        return _TableTree("td", _span(node, "colspan"), _span(node, "rowspan"), content)
    tree = _TableTree(node.tag)
    tree.children = [_convert(child, structure_only) for child in node if isinstance(child.tag, str)]
    return tree


def _parse(source: str):
    source = strip_location_tokens(source or "")
    if "<table" not in source.lower():
        source = f"<table>{source}</table>"
    root = lxml_html.fromstring(f"<html><body>{source}</body></html>")
    tables = root.xpath("//table")
    return tables[0] if tables else None


def teds(gt_html: str, pred_html: str, structure_only: bool = True) -> float:
    gt, pred = _parse(gt_html), _parse(pred_html)
    if gt is None or pred is None:
        return 0.0
    n_nodes = max(len(gt.xpath(".//*")), len(pred.xpath(".//*")), 1)
    distance = APTED(_convert(pred, structure_only), _convert(gt, structure_only), _TEDSConfig()).compute_edit_distance()
    return 1.0 - float(distance) / n_nodes


def s_teds(gt_html: str, pred_html: str) -> float:
    return teds(gt_html, pred_html, structure_only=True)
