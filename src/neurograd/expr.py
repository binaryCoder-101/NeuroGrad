"""Turn a small formula language into a graph of ``Value`` nodes.

Example::

    n = x1*w1 + x2*w2 + b
    o = tanh(n)

Each line either names an intermediate result (``n = ...``) or, on the last line
only, is a bare expression. The last line is the output. Names that are used but
never assigned are inputs, and their numbers come from ``values``.

The source is parsed with :mod:`ast`, and only an allow-list of syntax is
accepted. Nothing the user types is ever executed.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass

from neurograd.scalar.engine import Value
from neurograd.viz import wrap_label

FUNCTIONS = {
    "tanh": Value.tanh,
    "exp": Value.exp,
    "log": Value.log,
    "relu": Value.relu,
    "sigmoid": Value.sigmoid,
}

MAX_SOURCE_LENGTH = 1000
MAX_SYNTAX_NODES = 300  # bounds recursion depth while building
MAX_GRAPH_NODES = 150  # beyond this the graph is unreadable
DEFAULT_INPUT_VALUE = 1.0

_BINARY_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
}


class ExpressionError(ValueError):
    """A problem with the formula, with the 1-based line and column it points at."""

    def __init__(self, message: str, line: int | None = None, col: int | None = None):
        super().__init__(message)
        self.message = message
        self.line = line
        self.col = col

    def to_dict(self) -> dict:
        return {"message": self.message, "line": self.line, "col": self.col}


@dataclass
class ParsedExpression:
    output: Value
    inputs: dict[str, Value]  # input name -> leaf node, in order of first use


def parse_expression(src: str, values: Mapping[str, float] | None = None) -> ParsedExpression:
    """Build the graph for ``src``. Inputs missing from ``values`` default to 1.0."""
    if not src.strip():
        raise ExpressionError("Type a formula, for example: tanh(x*w + b)")
    if len(src) > MAX_SOURCE_LENGTH:
        raise ExpressionError(f"Formulas are limited to {MAX_SOURCE_LENGTH} characters.")
    try:
        tree = ast.parse(src, mode="exec")
    except SyntaxError as e:
        raise ExpressionError(f"Syntax error: {e.msg}", e.lineno, e.offset) from None
    if sum(isinstance(n, ast.expr) for n in ast.walk(tree)) > MAX_SYNTAX_NODES:
        raise ExpressionError("This formula is too long to draw. Try simplifying it.")

    builder = _Builder(values or {})
    output = builder.run(tree)

    order = output.topological_order()
    if len(order) > MAX_GRAPH_NODES:
        raise ExpressionError(
            f"This formula makes {len(order)} nodes; the graph view shows at most "
            f"{MAX_GRAPH_NODES}."
        )
    _label_unnamed_nodes(order)
    return ParsedExpression(output=output, inputs=builder.inputs)


class _Builder:
    def __init__(self, values: Mapping[str, float]):
        self.values = values
        self.inputs: dict[str, Value] = {}
        self.assigned: dict[str, Value] = {}

    def run(self, tree: ast.Module) -> Value:
        if not tree.body:
            raise ExpressionError("Type a formula, for example: tanh(x*w + b)")
        output = None
        last = len(tree.body) - 1
        for i, stmt in enumerate(tree.body):
            if isinstance(stmt, ast.Assign):
                output = self._assign(stmt)
            elif isinstance(stmt, ast.Expr):
                if i != last:
                    raise _error(
                        stmt, "Only the last line can be a bare expression. Name it: `y = ...`"
                    )
                output = self._eval(stmt.value)
            else:
                raise _error(stmt, "Each line must be `name = expression` or, last, an expression.")
        return output

    def _assign(self, stmt: ast.Assign) -> Value:
        if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
            raise _error(stmt, "Assign to a single name, like `n = x * w`.")
        name = stmt.targets[0].id
        self._check_name(stmt.targets[0])
        node = self._eval(stmt.value)
        if name in self.assigned:
            raise _error(stmt, f"`{name}` is already defined. Pick a new name.")
        if name in self.inputs:
            raise _error(stmt, f"`{name}` is already used as an input. Pick a new name.")
        if node in self.inputs.values() or node in self.assigned.values():
            raise _error(
                stmt, f"`{name} = {ast.unparse(stmt.value)}` only renames a node. Use it directly."
            )
        node.label = name
        self.assigned[name] = node
        return node

    def _check_name(self, node: ast.Name):
        if node.id in FUNCTIONS:
            raise _error(node, f"`{node.id}` is a function. Call it like `{node.id}(x)`.")

    def _eval(self, node: ast.expr) -> Value:
        if isinstance(node, ast.Constant):
            return Value(float(_number(node)), label=ast.unparse(node))

        if isinstance(node, ast.Name):
            self._check_name(node)
            if node.id in self.assigned:
                return self.assigned[node.id]
            if node.id not in self.inputs:
                raw = self.values.get(node.id, DEFAULT_INPUT_VALUE)
                try:
                    value = float(raw)
                except (TypeError, ValueError):
                    raise _error(node, f"The value of `{node.id}` must be a number.") from None
                self.inputs[node.id] = Value(value, label=node.id)
            return self.inputs[node.id]

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            operand = self._eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return operand
            return self._labelled(node, lambda: -operand)

        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                base = self._eval(node.left)
                exponent = _constant_exponent(node.right)
                return self._labelled(node, lambda: base**exponent)
            op = _BINARY_OPS.get(type(node.op))
            if op is None:
                raise _error(node, "Only + - * / and ** are supported.")
            left, right = self._eval(node.left), self._eval(node.right)
            return self._labelled(node, lambda: op(left, right))

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
                raise _error(node, f"Unknown function. Available: {', '.join(FUNCTIONS)}.")
            if len(node.args) != 1 or node.keywords:
                raise _error(node, f"`{node.func.id}` takes exactly one argument.")
            arg = self._eval(node.args[0])
            fn = FUNCTIONS[node.func.id]
            return self._labelled(node, lambda: fn(arg))

        raise _error(node, f"`{ast.unparse(node)}` isn't supported here.")

    def _labelled(self, node: ast.expr, compute) -> Value:
        """Run one operation, turning math failures into errors that point at ``node``."""
        try:
            out = compute()
        except ZeroDivisionError:
            raise _error(node, f"`{ast.unparse(node)}` divides by zero.") from None
        except OverflowError:
            raise _error(node, f"`{ast.unparse(node)}` is too large to compute.") from None
        except ValueError:  # math domain error, e.g. log(-1)
            raise _error(node, f"`{ast.unparse(node)}` is undefined for these inputs.") from None
        if isinstance(out.data, complex):
            raise _error(
                node, f"`{ast.unparse(node)}` takes a fractional power of a negative number."
            )
        if not out.label:
            out.label = ast.unparse(node)
        return out


def _number(node: ast.Constant):
    if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
        raise _error(node, f"`{ast.unparse(node)}` isn't a number.")
    return node.value


def _constant_exponent(node: ast.expr) -> float:
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if not isinstance(node, ast.Constant):
        raise _error(node, "Exponents must be plain numbers, like `x**2` or `x**-1`.")
    exponent = sign * _number(node)
    return int(exponent) if float(exponent).is_integer() else exponent


def _error(node: ast.AST, message: str) -> ExpressionError:
    line = getattr(node, "lineno", None)
    col = getattr(node, "col_offset", None)
    return ExpressionError(message, line, None if col is None else col + 1)


def _label_unnamed_nodes(order: list[Value]):
    """Name the helper nodes the engine creates internally.

    ``a - b`` is computed as ``a + b * -1`` and ``a / b`` as ``a * b**-1``, so the
    graph contains nodes and constants with no source text of their own.
    """
    for node in order:
        if node.label:
            continue
        if not node._children:
            node.label = f"{node.data:g}"
            continue
        names = [wrap_label(c.label) for c in node._children]
        if node._op == "+":
            node.label = f"{names[0]} + {names[1]}"
        elif node._op == "*":
            node.label = f"{names[0]}*{names[1]}"
        elif node._op.startswith("**"):
            node.label = f"{names[0]}{node._op}"
        else:
            node.label = f"{node._op}({node._children[0].label})"

