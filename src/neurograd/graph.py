"""Graph utilities shared by both engines (``Value`` and ``Tensor``)."""

from __future__ import annotations


def topological_order(root) -> list:
    """All nodes reachable from ``root``, each placed after the nodes it depends on.

    Works for any node type with a ``_children`` tuple. Iterative on purpose: a long
    chain of operations would overflow Python's recursion limit (and the much
    smaller stack available inside WebAssembly).
    """
    order = []
    visited = {id(root)}
    stack = [(root, iter(root._children))]
    while stack:
        node, children = stack[-1]
        for child in children:
            if id(child) not in visited:
                visited.add(id(child))
                stack.append((child, iter(child._children)))
                break
        else:
            order.append(node)
            stack.pop()
    return order
