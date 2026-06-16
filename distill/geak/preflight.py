"""Static preflight checks for generated ModelNew code.

This catches obvious pure-Triton rule violations before a candidate consumes
remote NPU sandbox time.
"""
import ast


TENSOR_COMPUTE_METHODS = {
    "sum", "mean", "max", "min", "softmax", "relu", "abs", "clamp",
    "tanh", "sigmoid", "matmul", "exp", "log", "sqrt", "rsqrt", "pow",
    "sin", "cos", "erf", "gelu", "silu", "mul", "add", "sub", "div",
    "conv1d", "conv2d", "conv3d",
}
TORCH_COMPUTE_FUNCS = {
    "relu", "abs", "clamp", "matmul", "mm", "bmm", "sum", "mean", "max",
    "min", "softmax", "tanh", "sigmoid", "conv1d", "conv2d", "conv3d",
    "exp", "log", "sqrt", "rsqrt", "pow", "sin", "cos", "erf", "gelu",
    "silu", "mul", "add", "sub", "div",
}
NN_ALLOWED_CLASSES = {"Module", "Parameter"}
TORCH_ALLOWED_FUNCS = {"empty", "empty_like", "zeros", "zeros_like", "randn", "randint"}
NON_TENSOR_METHOD_ROOTS = {"tl", "math", "triton"}


def _attr_path(node):
    parts = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    if isinstance(cur, ast.Call):
        inner = _attr_path(cur.func)
        return inner + "." + ".".join(reversed(parts)) if inner else ".".join(reversed(parts))
    return ""


def _call_text(node):
    try:
        return ast.unparse(node)
    except Exception:
        return "<unparseable call>"


def _violation(node, text):
    return {"line": getattr(node, "lineno", 0), "text": text}


def _attr_root(path):
    return path.split(".", 1)[0] if path else ""


def _is_forbidden_nn_path(path):
    return (
        path.startswith("nn.")
        or path.startswith("torch.nn.")
    ) and path.split(".")[-1] not in NN_ALLOWED_CLASSES


class _Visitor(ast.NodeVisitor):
    def __init__(self):
        self.violations = []
        self._in_forward = False
        self._module_attrs = set()
        self._aliases = {}

    def _resolve_alias(self, path):
        if not path:
            return path
        root, _, rest = path.partition(".")
        alias = self._aliases.get(root)
        if not alias:
            return path
        return alias + ("." + rest if rest else "")

    def visit_Import(self, node):
        for alias in node.names:
            if alias.asname:
                self._aliases[alias.asname] = alias.name
            elif "." not in alias.name:
                self._aliases[alias.name] = alias.name
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        if not node.module:
            self.generic_visit(node)
            return
        for alias in node.names:
            if alias.name == "*":
                continue
            local = alias.asname or alias.name
            self._aliases[local] = node.module + "." + alias.name
        self.generic_visit(node)

    def visit_Assign(self, node):
        if isinstance(node.value, ast.Call):
            path = self._resolve_alias(_attr_path(node.value.func))
            if _is_forbidden_nn_path(path):
                for target in node.targets:
                    if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
                        if target.value.id == "self":
                            self._module_attrs.add(target.attr)
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        old = self._in_forward
        self._in_forward = node.name == "forward"
        self.generic_visit(node)
        self._in_forward = old

    def visit_Call(self, node):
        path = self._resolve_alias(_attr_path(node.func))
        name = path.split(".")[-1] if path else ""
        if _is_forbidden_nn_path(path):
            self.violations.append(_violation(node, _call_text(node)))
        elif path.startswith("F.") or path.startswith("torch.nn.functional."):
            self.violations.append(_violation(node, _call_text(node)))
        elif path.startswith("torch.") and name in TORCH_COMPUTE_FUNCS and name not in TORCH_ALLOWED_FUNCS:
            self.violations.append(_violation(node, _call_text(node)))
        elif self._in_forward and path.startswith("self.") and name in self._module_attrs:
            self.violations.append(_violation(node, _call_text(node)))
        elif (
            isinstance(node.func, ast.Attribute)
            and name in TENSOR_COMPUTE_METHODS
            and _attr_root(path) not in NON_TENSOR_METHOD_ROOTS
        ):
            self.violations.append(_violation(node, _call_text(node)))
        self.generic_visit(node)

    def visit_BinOp(self, node):
        if isinstance(node.op, ast.MatMult):
            self.violations.append(_violation(node, _call_text(node)))
        self.generic_visit(node)

    def visit_AugAssign(self, node):
        if isinstance(node.op, ast.MatMult):
            self.violations.append(_violation(node, _call_text(node)))
        self.generic_visit(node)


def check_kernel_code(kernel_code):
    try:
        tree = ast.parse(kernel_code)
    except SyntaxError as e:
        return {"status": "failed", "violations": [{"line": e.lineno or 0, "text": str(e)}]}
    visitor = _Visitor()
    visitor.visit(tree)
    if visitor.violations:
        return {"status": "failed", "violations": visitor.violations}
    return {"status": "passed", "violations": []}


def make_preflight_verdict(result):
    if result.get("status") != "failed":
        raise ValueError("make_preflight_verdict requires a failed preflight result")
    violations = [f"line {v.get('line', 0)}: {v.get('text', '')}" for v in result.get("violations", [])]
    return {
        "correct": False,
        "ast_compliant": False,
        "speedup": None,
        "compiled": None,
        "decoy_kernel": True,
        "error_message": "Static preflight rejected forbidden compute: " + "; ".join(violations[:8]),
        "diff": None,
        "ast_violations": violations,
        "raw": None,
    }
