"""A minimal Proxy Auto Config (PAC) evaluator.

The goal is to answer one question: given a PAC file's source and a URL, what
proxy should be used?  A real PAC file is JavaScript, and the standard entry
point is a function named ``FindProxyForURL(url, host)`` that returns a string
such as ``"PROXY proxy.example:8080; DIRECT"``.

Rather than embed a JavaScript engine (which would be a third-party dependency)
this module parses the small, expression-oriented subset of JavaScript that
practical PAC files use, evaluates it with a hand-written interpreter, and
implements the handful of helper functions that PAC authors rely on.

Design decisions worth calling out:

* The parser is deliberately small.  It understands ``function`` declarations,
  ``var``/``let``/``const`` declarations, assignment, ``if``/``else``,
  ``return``, the usual binary and unary operators, string/number/boolean/null
  literals, array and object literals, member access, calls, and the ternary
  operator.  It does not understand loops, ``switch``, exceptions, or regular
  expressions.  A PAC file that needs those cannot be evaluated here.
* Only the PAC helper functions that are actually required by the specification
  are provided.  Unknown identifiers resolve to ``undefined`` rather than
  raising, because PAC files frequently reference browser-specific helpers we
  do not implement and are expected to keep running.
* The evaluator is a tree-walking interpreter.  This is slower than compiling,
  but PAC evaluation happens once per request and correctness is easier to
  reason about.
* The return value of ``find_proxy`` is the raw string returned by
  ``FindProxyForURL``.  It is up to the caller to interpret the ``PROXY``,
  ``SOCKS`` and ``DIRECT`` directives; parsing them is a separate concern.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Tuple


class PacError(Exception):
    """Raised when a PAC file cannot be parsed or evaluated."""


# ---------------------------------------------------------------------------
# Lexer
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"""
    (?P<WS>\s+)
  | (?P<COMMENT>//[^\n]*|/\*.*?\*/)
  | (?P<NUMBER>\d+(?:\.\d+)?)
  | (?P<STRING>'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")
  | (?P<IDENT>[A-Za-z_$][A-Za-z0-9_$]*)
  | (?P<OP>===|!==|==|!=|<=|>=|&&|\|\||[-+*/%<>=!&|?:.,;(){}\[\]])
    """,
    re.VERBOSE | re.DOTALL,
)


class _Token:
    __slots__ = ("kind", "value", "pos")

    def __init__(self, kind: str, value: Any, pos: int) -> None:
        self.kind = kind
        self.value = value
        self.pos = pos

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"_Token({self.kind!r}, {self.value!r}, {self.pos})"


def _unescape(raw: str) -> str:
    """Turn a JavaScript string literal body into its runtime value.

    Only the escapes that appear in real PAC files are handled.  Unknown
    escapes keep the backslash, matching JavaScript's behaviour for e.g. ``\\q``.
    """
    out: List[str] = []
    i = 0
    while i < len(raw):
        ch = raw[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        if i + 1 >= len(raw):
            out.append("\\")
            break
        nxt = raw[i + 1]
        if nxt == "n":
            out.append("\n")
        elif nxt == "t":
            out.append("\t")
        elif nxt == "r":
            out.append("\r")
        elif nxt == "b":
            out.append("\b")
        elif nxt == "f":
            out.append("\f")
        elif nxt == "v":
            out.append("\v")
        elif nxt == "0":
            out.append("\0")
        elif nxt in ("'", '"', "\\"):
            out.append(nxt)
        else:
            out.append("\\")
            out.append(nxt)
        i += 2
    return "".join(out)


def tokenize(source: str) -> List[_Token]:
    """Split *source* into tokens, dropping whitespace and comments."""
    tokens: List[_Token] = []
    pos = 0
    while pos < len(source):
        m = _TOKEN_RE.match(source, pos)
        if m is None:
            raise PacError(f"unexpected character at offset {pos}: {source[pos]!r}")
        kind = m.lastgroup
        text = m.group()
        if kind in ("WS", "COMMENT"):
            pos = m.end()
            continue
        if kind == "NUMBER":
            value: Any = float(text) if "." in text else int(text)
        elif kind == "STRING":
            value = _unescape(text[1:-1])
        else:
            value = text
        tokens.append(_Token(kind, value, pos))
        pos = m.end()
    tokens.append(_Token("EOF", None, len(source)))
    return tokens


# ---------------------------------------------------------------------------
# AST nodes
# ---------------------------------------------------------------------------


class _Node:
    __slots__ = ()


class _Program(_Node):
    __slots__ = ("body",)

    def __init__(self, body: List[_Node]) -> None:
        self.body = body


class _FuncDecl(_Node):
    __slots__ = ("name", "params", "body")

    def __init__(self, name: str, params: List[str], body: List[_Node]) -> None:
        self.name = name
        self.params = params
        self.body = body


class _VarDecl(_Node):
    __slots__ = ("name", "init")

    def __init__(self, name: str, init: Optional[_Node]) -> None:
        self.name = name
        self.init = init


class _Return(_Node):
    __slots__ = ("value",)

    def __init__(self, value: Optional[_Node]) -> None:
        self.value = value


class _If(_Node):
    __slots__ = ("cond", "then", "orelse")

    def __init__(self, cond: _Node, then: List[_Node], orelse: Optional[List[_Node]]) -> None:
        self.cond = cond
        self.then = then
        self.orelse = orelse


class _Block(_Node):
    __slots__ = ("body",)

    def __init__(self, body: List[_Node]) -> None:
        self.body = body


class _ExprStmt(_Node):
    __slots__ = ("expr",)

    def __init__(self, expr: _Node) -> None:
        self.expr = expr


class _Assign(_Node):
    __slots__ = ("target", "value")

    def __init__(self, target: _Node, value: _Node) -> None:
        self.target = target
        self.value = value


class _Binary(_Node):
    __slots__ = ("op", "left", "right")

    def __init__(self, op: str, left: _Node, right: _Node) -> None:
        self.op = op
        self.left = left
        self.right = right


class _Unary(_Node):
    __slots__ = ("op", "operand")

    def __init__(self, op: str, operand: _Node) -> None:
        self.op = op
        self.operand = operand


class _Conditional(_Node):
    __slots__ = ("cond", "then", "orelse")

    def __init__(self, cond: _Node, then: _Node, orelse: _Node) -> None:
        self.cond = cond
        self.then = then
        self.orelse = orelse


class _Call(_Node):
    __slots__ = ("callee", "args")

    def __init__(self, callee: _Node, args: List[_Node]) -> None:
        self.callee = callee
        self.args = args


class _Member(_Node):
    __slots__ = ("obj", "name")

    def __init__(self, obj: _Node, name: str) -> None:
        self.obj = obj
        self.name = name


class _Index(_Node):
    __slots__ = ("obj", "index")

    def __init__(self, obj: _Node, index: _Node) -> None:
        self.obj = obj
        self.index = index


class _Identifier(_Node):
    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name


class _Literal(_Node):
    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        self.value = value


class _Array(_Node):
    __slots__ = ("elements",)

    def __init__(self, elements: List[_Node]) -> None:
        self.elements = elements


class _ObjectLiteral(_Node):
    __slots__ = ("properties",)

    def __init__(self, properties: List[Tuple[str, _Node]]) -> None:
        self.properties = properties


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


class _Parser:
    def __init__(self, tokens: List[_Token]) -> None:
        self.tokens = tokens
        self.i = 0

    # -- token helpers --------------------------------------------------

    def peek(self) -> _Token:
        return self.tokens[self.i]

    def next(self) -> _Token:
        tok = self.tokens[self.i]
        self.i += 1
        return tok

    def at(self, kind: str, value: Optional[str] = None) -> bool:
        tok = self.peek()
        if tok.kind != kind:
            return False
        return value is None or tok.value == value

    def eat(self, kind: str, value: Optional[str] = None) -> _Token:
        if not self.at(kind, value):
            tok = self.peek()
            raise PacError(
                f"expected {kind} {value!r} but found {tok.kind} {tok.value!r} "
                f"at offset {tok.pos}"
            )
        return self.next()

    def match_op(self, *ops: str) -> Optional[str]:
        tok = self.peek()
        if tok.kind == "OP" and tok.value in ops:
            self.i += 1
            return tok.value
        return None

    # -- entry point ----------------------------------------------------

    def parse_program(self) -> _Program:
        body: List[_Node] = []
        while not self.at("EOF"):
            body.append(self.parse_statement())
        return _Program(body)

    # -- statements -----------------------------------------------------

    def parse_statement(self) -> _Node:
        tok = self.peek()
        if tok.kind == "OP" and tok.value == ";":
            self.next()
            return _Block([])
        if tok.kind == "OP" and tok.value == "{":
            return _Block(self.parse_block())
        if tok.kind == "IDENT":
            if tok.value == "function":
                return self.parse_function()
            if tok.value in ("var", "let", "const"):
                return self.parse_var_decl()
            if tok.value == "return":
                return self.parse_return()
            if tok.value == "if":
                return self.parse_if()
        return self.parse_expression_statement()

    def parse_block(self) -> List[_Node]:
        self.eat("OP", "{")
        body: List[_Node] = []
        while not self.at("OP", "}"):
            if self.at("EOF"):
                raise PacError("unterminated block")
            body.append(self.parse_statement())
        self.eat("OP", "}")
        return body

    def parse_function(self) -> _FuncDecl:
        self.eat("IDENT", "function")
        name = self.eat("IDENT").value
        self.eat("OP", "(")
        params: List[str] = []
        if not self.at("OP", ")"):
            params.append(self.eat("IDENT").value)
            while self.match_op(","):
                params.append(self.eat("IDENT").value)
        self.eat("OP", ")")
        body = self.parse_block()
        return _FuncDecl(name, params, body)

    def parse_var_decl(self) -> _VarDecl:
        self.next()  # var / let / const
        name = self.eat("IDENT").value
        init: Optional[_Node] = None
        if self.match_op("="):
            init = self.parse_expression()
        self.eat("OP", ";")
        return _VarDecl(name, init)

    def parse_return(self) -> _Return:
        self.eat("IDENT", "return")
        if self.at("OP", ";"):
            self.next()
            return _Return(None)
        value = self.parse_expression()
        self.eat("OP", ";")
        return _Return(value)

    def parse_if(self) -> _If:
        self.eat("IDENT", "if")
        self.eat("OP", "(")
        cond = self.parse_expression()
        self.eat("OP", ")")
        then = self.parse_statement_or_block()
        orelse: Optional[List[_Node]] = None
        if self.at("IDENT", "else"):
            self.next()
            if self.at("IDENT", "if"):
                orelse = [self.parse_if()]
            else:
                orelse = self.parse_statement_or_block()
        return _If(cond, then, orelse)

    def parse_statement_or_block(self) -> List[_Node]:
        if self.at("OP", "{"):
            return self.parse_block()
        return [self.parse_statement()]

    def parse_expression_statement(self) -> _ExprStmt:
        expr = self.parse_expression()
        self.eat("OP", ";")
        return _ExprStmt(expr)

    # -- expressions ----------------------------------------------------

    def parse_expression(self) -> _Node:
        return self.parse_assignment()

    def parse_assignment(self) -> _Node:
        left = self.parse_conditional()
        if self.at("OP", "="):
            self.next()
            right = self.parse_assignment()
            return _Assign(left, right)
        return left

    def parse_conditional(self) -> _Node:
        cond = self.parse_binary(0)
        if self.at("OP", "?"):
            self.next()
            then = self.parse_assignment()
            self.eat("OP", ":")
            orelse = self.parse_assignment()
            return _Conditional(cond, then, orelse)
        return cond

    _BINARY_LEVELS = [
        ("||",),
        ("&&",),
        ("==", "!=", "===", "!=="),
        ("<", ">", "<=", ">="),
        ("+", "-"),
        ("*", "/", "%"),
    ]

    def parse_binary(self, level: int) -> _Node:
        if level >= len(self._BINARY_LEVELS):
            return self.parse_unary()
        left = self.parse_binary(level + 1)
        while True:
            tok = self.peek()
            if tok.kind != "OP" or tok.value not in self._BINARY_LEVELS[level]:
                break
            op = self.next().value
            right = self.parse_binary(level + 1)
            left = _Binary(op, left, right)
        return left

    def parse_unary(self) -> _Node:
        tok = self.peek()
        if tok.kind == "OP" and tok.value in ("!", "-", "+"):
            self.next()
            return _Unary(tok.value, self.parse_unary())
        return self.parse_postfix()

    def parse_postfix(self) -> _Node:
        expr = self.parse_primary()
        while True:
            tok = self.peek()
            if tok.kind == "OP" and tok.value == "(":
                self.next()
                args: List[_Node] = []
                if not self.at("OP", ")"):
                    args.append(self.parse_expression())
                    while self.match_op(","):
                        args.append(self.parse_expression())
                self.eat("OP", ")")
                expr = _Call(expr, args)
            elif tok.kind == "OP" and tok.value == ".":
                self.next()
                name = self.eat("IDENT").value
                expr = _Member(expr, name)
            elif tok.kind == "OP" and tok.value == "[":
                self.next()
                index = self.parse_expression()
                self.eat("OP", "]")
                expr = _Index(expr, index)
            else:
                break
        return expr

    def parse_primary(self) -> _Node:
        tok = self.peek()
        if tok.kind == "NUMBER":
            self.next()
            return _Literal(tok.value)
        if tok.kind == "STRING":
            self.next()
            return _Literal(tok.value)
        if tok.kind == "IDENT":
            if tok.value == "true":
                self.next()
                return _Literal(True)
            if tok.value == "false":
                self.next()
                return _Literal(False)
            if tok.value == "null":
                self.next()
                return _Literal(None)
            if tok.value == "undefined":
                self.next()
                return _Literal(_UNDEFINED)
            self.next()
            return _Identifier(tok.value)
        if tok.kind == "OP" and tok.value == "(":
            self.next()
            expr = self.parse_expression()
            self.eat("OP", ")")
            return expr
        if tok.kind == "OP" and tok.value == "[":
            self.next()
            elements: List[_Node] = []
            if not self.at("OP", "]"):
                elements.append(self.parse_expression())
                while self.match_op(","):
                    if self.at("OP", "]"):
                        break
                    elements.append(self.parse_expression())
            self.eat("OP", "]")
            return _Array(elements)
        if tok.kind == "OP" and tok.value == "{":
            self.next()
            props: List[Tuple[str, _Node]] = []
            if not self.at("OP", "}"):
                while True:
                    key_tok = self.peek()
                    if key_tok.kind in ("IDENT", "STRING"):
                        self.next()
                        key = key_tok.value
                    elif key_tok.kind == "NUMBER":
                        self.next()
                        key = str(key_tok.value)
                    else:
                        raise PacError(f"invalid object key at offset {key_tok.pos}")
                    self.eat("OP", ":")
                    value = self.parse_expression()
                    props.append((key, value))
                    if not self.match_op(","):
                        break
                    if self.at("OP", "}"):
                        break
            self.eat("OP", "}")
            return _ObjectLiteral(props)
        raise PacError(f"unexpected token {tok.kind} {tok.value!r} at offset {tok.pos}")


# ---------------------------------------------------------------------------
# Runtime values
# ---------------------------------------------------------------------------


class _Undefined:
    """Singleton representing JavaScript ``undefined``.

    A dedicated sentinel is used instead of ``None`` because PAC files
    distinguish between ``null`` and ``undefined`` in comparisons.
    """

    _instance: Optional[_Undefined] = None

    def __new__(cls) -> _Undefined:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "undefined"


_UNDEFINED = _Undefined()


class _JSFunction:
    __slots__ = ("name", "params", "body", "closure")

    def __init__(
        self,
        name: str,
        params: List[str],
        body: List[_Node],
        closure: "_Scope",
    ) -> None:
        self.name = name
        self.params = params
        self.body = body
        self.closure = closure


class _NativeFunction:
    __slots__ = ("name", "fn")

    def __init__(self, name: str, fn: Callable[..., Any]) -> None:
        self.name = name
        self.fn = fn


class _Scope:
    __slots__ = ("vars", "parent")

    def __init__(self, parent: Optional["_Scope"] = None) -> None:
        self.vars: Dict[str, Any] = {}
        self.parent = parent

    def get(self, name: str) -> Any:
        scope: Optional[_Scope] = self
        while scope is not None:
            if name in scope.vars:
                return scope.vars[name]
            scope = scope.parent
        return _UNDEFINED

    def declare(self, name: str, value: Any) -> None:
        self.vars[name] = value

    def assign(self, name: str, value: Any) -> None:
        scope: Optional[_Scope] = self
        while scope is not None:
            if name in scope.vars:
                scope.vars[name] = value
                return
            scope = scope.parent
        # JavaScript in non-strict mode creates a global on assignment.
        root = self
        while root.parent is not None:
            root = root.parent
        root.vars[name] = value


class _ReturnSignal(Exception):
    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        super().__init__()
        self.value = value


# ---------------------------------------------------------------------------
# Interpreter
# ---------------------------------------------------------------------------


def _to_bool(value: Any) -> bool:
    """JavaScript truthiness."""
    if value is _UNDEFINED or value is None:
        return False
    if value is False:
        return False
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return len(value) > 0
    return True


def _to_number(value: Any) -> float:
    """JavaScript ``Number()`` coercion for the values PAC files produce."""
    if value is _UNDEFINED:
        return float("nan")
    if value is None:
        return 0.0
    if value is True:
        return 1.0
    if value is False:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if text == "":
            return 0.0
        try:
            return float(text)
        except ValueError:
            return float("nan")
    return float("nan")


def _to_string(value: Any) -> str:
    """JavaScript ``String()`` coercion for the values PAC files produce."""
    if value is _UNDEFINED:
        return "undefined"
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, float):
        if value != value:  # NaN
            return "NaN"
        if value.is_integer():
            return str(int(value))
        return repr(value)
    if isinstance(value, int):
        return str(value)
    return str(value)


def _strict_eq(a: Any, b: Any) -> bool:
    if a is _UNDEFINED or b is _UNDEFINED:
        return a is b
    if a is None or b is None:
        return a is b
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    return a is b


def _loose_eq(a: Any, b: Any) -> bool:
    """JavaScript ``==``.

    Only the coercions that matter for PAC files are implemented.  Comparing a
    string to a number coerces the string, matching the specification.
    """
    if a is _UNDEFINED or a is None:
        return b is _UNDEFINED or b is None
    if b is _UNDEFINED or b is None:
        return False
    if isinstance(a, bool):
        return _loose_eq(_to_number(a), b)
    if isinstance(b, bool):
        return _loose_eq(a, _to_number(b))
    if isinstance(a, (int, float)) and isinstance(b, str):
        return _loose_eq(a, _to_number(b))
    if isinstance(a, str) and isinstance(b, (int, float)):
        return _loose_eq(_to_number(a), b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    return a is b


def _add(a: Any, b: Any) -> Any:
    """JavaScript ``+``: concatenate if either side is a string."""
    if isinstance(a, str) or isinstance(b, str):
        return _to_string(a) + _to_string(b)
    return _to_number(a) + _to_number(b)


def _numeric_binop(op: str, a: Any, b: Any) -> Any:
    x = _to_number(a)
    y = _to_number(b)
    if op == "-":
        return x - y
    if op == "*":
        return x * y
    if op == "/":
        if y == 0:
            if x == 0:
                return float("nan")
            return float("inf") if x > 0 else float("-inf")
        return x / y
    if op == "%":
        if y == 0:
            return float("nan")
        return x % y
    raise PacError(f"unknown numeric operator {op!r}")


def _compare(op: str, a: Any, b: Any) -> bool:
    x = _to_number(a)
    y = _to_number(b)
    if x != x or y != y:  # NaN comparisons are always false.
        return False
    if op == "<":
        return x < y
    if op == ">":
        return x > y
    if op == "<=":
        return x <= y
    if op == ">=":
        return x >= y
    raise PacError(f"unknown comparison operator {op!r}")


class _Interpreter:
    def __init__(self, globals_scope: _Scope) -> None:
        self.globals = globals_scope

    def run(self, program: _Program) -> None:
        self.exec_block(program.body, self.globals)

    def exec_block(self, body: List[_Node], scope: _Scope) -> None:
        for stmt in body:
            self.exec_stmt(stmt, scope)

    def exec_stmt(self, stmt: _Node, scope: _Scope) -> None:
        if isinstance(stmt, _FuncDecl):
            scope.declare(stmt.name, _JSFunction(stmt.name, stmt.params, stmt.body, scope))
            return
        if isinstance(stmt, _VarDecl):
            value = self.eval(stmt.init, scope) if stmt.init is not None else _UNDEFINED
            scope.declare(stmt.name, value)
            return
        if isinstance(stmt, _Return):
            value = self.eval(stmt.value, scope) if stmt.value is not None else _UNDEFINED
            raise _ReturnSignal(value)
        if isinstance(stmt, _If):
            if _to_bool(self.eval(stmt.cond, scope)):
                self.exec_block(stmt.then, scope)
            elif stmt.orelse is not None:
                self.exec_block(stmt.orelse, scope)
            return
        if isinstance(stmt, _Block):
            self.exec_block(stmt.body, scope)
            return
        if isinstance(stmt, _ExprStmt):
            self.eval(stmt.expr, scope)
            return
        raise PacError(f"cannot execute node {type(stmt).__name__}")

    def eval(self, node: Optional[_Node], scope: _Scope) -> Any:
        if node is None:
            return _UNDEFINED
        if isinstance(node, _Literal):
            return node.value
        if isinstance(node, _Identifier):
            return scope.get(node.name)
        if isinstance(node, _Array):
            return [self.eval(e, scope) for e in node.elements]
        if isinstance(node, _ObjectLiteral):
            return {key: self.eval(value, scope) for key, value in node.properties}
        if isinstance(node, _Assign):
            value = self.eval(node.value, scope)
            self.assign(node.target, value, scope)
            return value
        if isinstance(node, _Binary):
            return self.eval_binary(node, scope)
        if isinstance(node, _Unary):
            operand = self.eval(node.operand, scope)
            if node.op == "!":
                return not _to_bool(operand)
            if node.op == "-":
                return -_to_number(operand)
            if node.op == "+":
                return _to_number(operand)
            raise PacError(f"unknown unary operator {node.op!r}")
        if isinstance(node, _Conditional):
            if _to_bool(self.eval(node.cond, scope)):
                return self.eval(node.then, scope)
            return self.eval(node.orelse, scope)
        if isinstance(node, _Call):
            return self.eval_call(node, scope)
        if isinstance(node, _Member):
            obj = self.eval(node.obj, scope)
            return _member_get(obj, node.name)
        if isinstance(node, _Index):
            obj = self.eval(node.obj, scope)
            index = self.eval(node.index, scope)
            return _index_get(obj, index)
        raise PacError(f"cannot evaluate node {type(node).__name__}")

    def assign(self, target: _Node, value: Any, scope: _Scope) -> None:
        if isinstance(target, _Identifier):
            scope.assign(target.name, value)
            return
        if isinstance(target, _Member):
            obj = self.eval(target.obj, scope)
            if isinstance(obj, dict):
                obj[target.name] = value
                return
            raise PacError(f"cannot assign property {target.name!r}")
        if isinstance(target, _Index):
            obj = self.eval(target.obj, scope)
            index = self.eval(target.index, scope)
            if isinstance(obj, list):
                idx = int(_to_number(index))
                if 0 <= idx < len(obj):
                    obj[idx] = value
                    return
            if isinstance(obj, dict):
                obj[_to_string(index)] = value
                return
            raise PacError("cannot assign to index")
        raise PacError("invalid assignment target")

    def eval_binary(self, node: _Binary, scope: _Scope) -> Any:
        op = node.op
        if op == "&&":
            left = self.eval(node.left, scope)
            if not _to_bool(left):
                return left
            return self.eval(node.right, scope)
        if op == "||":
            left = self.eval(node.left, scope)
            if _to_bool(left):
                return left
            return self.eval(node.right, scope)
        left = self.eval(node.left, scope)
        right = self.eval(node.right, scope)
        if op == "+":
            return _add(left, right)
        if op in ("-", "*", "/", "%"):
            return _numeric_binop(op, left, right)
        if op == "==":
            return _loose_eq(left, right)
        if op == "!=":
            return not _loose_eq(left, right)
        if op == "===":
            return _strict_eq(left, right)
        if op == "!==":
            return not _strict_eq(left, right)
        if op in ("<", ">", "<=", ">="):
            return _compare(op, left, right)
        raise PacError(f"unknown binary operator {op!r}")

    def eval_call(self, node: _Call, scope: _Scope) -> Any:
        if isinstance(node.callee, _Member):
            obj = self.eval(node.callee.obj, scope)
            callee = _member_get(obj, node.callee.name)
        else:
            callee = self.eval(node.callee, scope)
        args = [self.eval(a, scope) for a in node.args]
        if isinstance(callee, _NativeFunction):
            return callee.fn(*args)
        if isinstance(callee, _JSFunction):
            local = _Scope(callee.closure)
            for i, name in enumerate(callee.params):
                local.declare(name, args[i] if i < len(args) else _UNDEFINED)
            try:
                self.exec_block(callee.body, local)
            except _ReturnSignal as signal:
                return signal.value
            return _UNDEFINED
        raise PacError("attempted to call a non-function")


def _member_get(obj: Any, name: str) -> Any:
    if isinstance(obj, str) and name == "length":
        return len(obj)
    if isinstance(obj, str):
        if name == "indexOf":
            return _NativeFunction("indexOf", lambda x: obj.find(_to_string(x)))
        if name == "substring":
            return _NativeFunction(
                "substring", lambda a, b=_UNDEFINED: _string_substring(obj, a, b)
            )
        if name == "charAt":
            return _NativeFunction("charAt", lambda i: _string_char_at(obj, i))
        if name == "toLowerCase":
            return _NativeFunction("toLowerCase", lambda: obj.lower())
        if name == "toUpperCase":
            return _NativeFunction("toUpperCase", lambda: obj.upper())
    if isinstance(obj, list):
        if name == "length":
            return len(obj)
        if name == "indexOf":
            return _NativeFunction("indexOf", lambda x: _list_index_of(obj, x))
        if name == "join":
            return _NativeFunction("join", lambda sep="",: _list_join(obj, sep))
    if isinstance(obj, dict):
        if name in obj:
            return obj[name]
        return _UNDEFINED
    return _UNDEFINED


def _index_get(obj: Any, index: Any) -> Any:
    if isinstance(obj, str):
        idx = int(_to_number(index))
        if 0 <= idx < len(obj):
            return obj[idx]
        return _UNDEFINED
    if isinstance(obj, list):
        idx = int(_to_number(index))
        if 0 <= idx < len(obj):
            return obj[idx]
        return _UNDEFINED
    if isinstance(obj, dict):
        return obj.get(_to_string(index), _UNDEFINED)
    return _UNDEFINED


def _list_index_of(items: List[Any], needle: Any) -> int:
    for i, item in enumerate(items):
        if _strict_eq(item, needle):
            return i
    return -1


def _list_join(items: List[Any], sep: Any) -> str:
    separator = _to_string(sep) if sep is not _UNDEFINED else ","
    return separator.join(_to_string(item) for item in items)


def _string_substring(text: str, start: Any, end: Any) -> str:
    n = len(text)
    a = int(_to_number(start))
    if a != a:  # NaN
        a = 0
    a = max(0, min(n, a))
    if end is _UNDEFINED:
        b = n
    else:
        b = int(_to_number(end))
        if b != b:  # NaN
            b = 0
        b = max(0, min(n, b))
    if a > b:
        a, b = b, a
    return text[a:b]


def _string_char_at(text: str, index: Any) -> str:
    i = int(_to_number(index))
    if 0 <= i < len(text):
        return text[i]
    return ""


# ---------------------------------------------------------------------------
# PAC helper functions
# ---------------------------------------------------------------------------


def _dnsDomainIs(host: Any, domain: Any) -> bool:
    h = _to_string(host)
    d = _to_string(domain)
    if not d.startswith("."):
        d = "." + d
    return h.endswith(d)


def _isPlainHostName(host: Any) -> bool:
    return "." not in _to_string(host)


def _localHostOrDomainIs(host: Any, hostdom: Any) -> bool:
    h = _to_string(host)
    hd = _to_string(hostdom)
    if h == hd:
        return True
    if hd.startswith(h + "."):
        return True
    return False


def _dnsDomainLevels(host: Any) -> int:
    return _to_string(host).count(".")


def _shExpMatch(text: Any, pattern: Any) -> bool:
    """Shell-style glob matching used by PAC files.

    The translation is deliberately conservative: ``*`` and ``?`` become
    wildcards, everything else is escaped.  This mirrors the common behaviour of
    browser implementations without pulling in a regex engine dependency.
    """
    import fnmatch

    return fnmatch.fnmatchcase(_to_string(text), _to_string(pattern))


def _hostname_from_url(url: str) -> str:
    """Extract the host from a URL string.

    A full URL parser is overkill here; PAC files only ever need the authority
    component, and the scheme can be anything (``http``, ``https``, ``ftp``,
    ``ws``).  We strip the scheme, then the path, query and fragment, then the
    userinfo and port.
    """
    rest = url
    scheme_end = rest.find("://")
    if scheme_end != -1:
        rest = rest[scheme_end + 3 :]
    for sep in ("/", "?", "#"):
        idx = rest.find(sep)
        if idx != -1:
            rest = rest[:idx]
    if "@" in rest:
        rest = rest.rsplit("@", 1)[1]
    # IPv6 literals are bracketed, so a colon inside brackets is not a port.
    if rest.startswith("["):
        end = rest.find("]")
        if end != -1:
            return rest[1:end]
    if ":" in rest:
        rest = rest.split(":", 1)[0]
    return rest


def _dnsResolve(host: Any) -> Any:
    """DNS resolution is not available in this evaluator.

    Returning ``undefined`` lets scripts that guard on the result fall through
    to a ``DIRECT`` branch instead of crashing.  Callers who need real DNS can
    pre-populate this by subclassing or by rewriting the PAC source.
    """
    return _UNDEFINED


def _isResolvable(host: Any) -> bool:
    return False


def _myIpAddress() -> str:
    """Return the loopback address.

    The real function returns the machine's local IP, but that value is not
    available without network access and is rarely load-bearing in PAC files.
    """
    return "127.0.0.1"


def _weekdayRange(*args: Any) -> bool:
    """Date-dependent helper.

    Time is not available to the evaluator, so this always returns ``False``.
    Callers who need date-sensitive behaviour should rewrite the PAC file.
    """
    return False


def _dateRange(*args: Any) -> bool:
    return False


def _timeRange(*args: Any) -> bool:
    return False


def _alert(*args: Any) -> Any:
    return _UNDEFINED


def _default_globals() -> _Scope:
    scope = _Scope()
    scope.declare("dnsDomainIs", _NativeFunction("dnsDomainIs", _dnsDomainIs))
    scope.declare("isPlainHostName", _NativeFunction("isPlainHostName", _isPlainHostName))
    scope.declare(
        "localHostOrDomainIs", _NativeFunction("localHostOrDomainIs", _localHostOrDomainIs)
    )
    scope.declare("dnsDomainLevels", _NativeFunction("dnsDomainLevels", _dnsDomainLevels))
    scope.declare("shExpMatch", _NativeFunction("shExpMatch", _shExpMatch))
    scope.declare("dnsResolve", _NativeFunction("dnsResolve", _dnsResolve))
    scope.declare("isResolvable", _NativeFunction("isResolvable", _isResolvable))
    scope.declare("myIpAddress", _NativeFunction("myIpAddress", _myIpAddress))
    scope.declare("weekdayRange", _NativeFunction("weekdayRange", _weekdayRange))
    scope.declare("dateRange", _NativeFunction("dateRange", _dateRange))
    scope.declare("timeRange", _NativeFunction("timeRange", _timeRange))
    scope.declare("alert", _NativeFunction("alert", _alert))
    return scope


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def find_proxy(pac_source: str, url: str) -> str:
    """Evaluate *pac_source* and return the proxy string for *url*.

    The PAC file must declare a ``FindProxyForURL(url, host)`` function.  The
    returned value is coerced to a string, matching the behaviour of browsers
    when a PAC script returns a non-string value.

    Raises ``PacError`` if the source cannot be parsed, if the entry point is
    missing, or if evaluation fails.
    """
    tokens = tokenize(pac_source)
    program = _Parser(tokens).parse_program()
    scope = _default_globals()
    interpreter = _Interpreter(scope)
    interpreter.run(program)
    entry = scope.get("FindProxyForURL")
    if not isinstance(entry, _JSFunction):
        raise PacError("PAC file does not define FindProxyForURL")
    host = _hostname_from_url(url)
    try:
        result = interpreter.eval_call(
            _Call(_Literal(entry), [_Literal(url), _Literal(host)]), scope
        )
    except _ReturnSignal as signal:  # pragma: no cover - defensive
        result = signal.value
    if result is _UNDEFINED or result is None:
        return ""
    return _to_string(result)
