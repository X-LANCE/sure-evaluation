"""Exact checks for bounded, explicitly written arithmetic equalities."""

import ast
import operator
import re
from fractions import Fraction

# Preserve offsets for decimal literals with ast.get_source_segment. Python's
# float representation never enters the arithmetic.
_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_NUMBER = re.compile(r"(?<![0-9.,])(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?(?![0-9.,])")
_LITERAL = re.compile(r"(?:[0-9]{1,18}(?:\.[0-9]{1,12})?|\.[0-9]{1,12})")
_FRAGMENTS = re.compile(r"<<([^<>\n]+)>>|\\\((.+?)\\\)|\\\[(.+?)\\\]|\$\$(.+?)\$\$")
_LATEX_OP = re.compile(r"\\(times|cdot|div)(?![A-Za-z])")
_TEX_FRAC = re.compile(r"\\frac\s*\{([+-]?[0-9]{1,18})\}\s*\{([+-]?[0-9]{1,18})\}")


def _expression(expr):
    expr = expr.strip()
    if not re.fullmatch(r"[0-9.+*/() \t-]+", expr):
        raise ValueError
    tree = ast.parse(expr, mode="eval").body
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and not _LITERAL.fullmatch(
            ast.get_source_segment(expr, node)
        ):
            raise ValueError
        if type(node) not in (
            ast.Constant,
            ast.BinOp,
            ast.UnaryOp,
            ast.USub,
            ast.UAdd,
            *_OPERATORS,
        ):
            raise ValueError

    def value(node):
        if isinstance(node, ast.Constant):
            token = ast.get_source_segment(expr, node)
            return Fraction(token)
        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.USub, ast.UAdd):
            operand = value(node.operand)
            return -operand if isinstance(node.op, ast.USub) else operand
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](value(node.left), value(node.right))
        raise ValueError

    return value(tree)


def _check(candidate):
    if "=" not in candidate or len(candidate) > 256:
        return None
    expr = candidate.translate(str.maketrans({"×": "*", "÷": "/", "−": "-"}))
    expr = _LATEX_OP.sub(lambda m: "/" if m[1] == "div" else "*", expr)
    expr = _TEX_FRAC.sub(r"(\1/\2)", expr)
    expr = expr.replace(r"\!", "").replace(r"\,", " ").replace(r"\$", "$")
    expr = _NUMBER.sub(lambda m: m[0].replace(",", ""), expr)
    # Dollar symbols directly before a number can denote a currency amount.
    expr = re.sub(r"(?<![0-9.)])\$(?=[0-9])", "", expr)
    if not re.search(r"[0-9)]\s*[-+*/]", expr):
        return None
    sides = expr.split("=")
    # Validate every side first, so unsupported suffixes never turn into a
    # reported division error for a partial equation.
    undefined = False
    values = []
    for side in sides:
        try:
            values.append(_expression(side))
        except ZeroDivisionError:
            undefined = True
        except (ValueError, SyntaxError):
            return None
    if undefined:
        return {"equation": candidate, "exact_equality": False, "reason": "division_by_zero"}
    return {"equation": candidate, "exact_equality": all(v == values[0] for v in values[1:])}


def arithmetic_steps(text):
    steps = []
    for line in text.splitlines():
        if "=" not in line:
            continue
        fragments = [match[match.lastindex].strip() for match in _FRAGMENTS.finditer(line)]
        if not fragments and re.match(r"^-\s", line.strip()):
            # A Markdown bullet and an algebraic unary minus are ambiguous here.
            continue
        candidates = fragments or [line.strip()]
        for candidate in candidates:
            if result := _check(candidate):
                steps.append(result)
    return steps
