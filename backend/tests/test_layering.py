"""分层约束：用 AST 扫 import，钉住 Web / 助手运行时内部的依赖方向。

``app/engine`` 是问答助手（``assistant/``）与共享底座（config/core/infra/
ingestion/ml/trace）的父包。判定规则：

- ``app.engine.<layer>`` 且第三段属于已知子包 → 该子包层；
- 其余 ``app.engine.*``（包根模块）→ pipeline。

``app/web`` 是组合根，可以依赖所有层；但 ``web/api`` 只能经 ``web/services``，
不得直接 import 任何 ``app.engine``。``eval/`` 只允许依赖共享底座与
``assistant.search``（线上检索实现），不得依赖助手的图与工具。
"""

from __future__ import annotations

import ast
from collections.abc import Iterable
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = BACKEND_ROOT / "app"
ENGINE_ROOT = APP_ROOT / "engine"
EVAL_ROOT = BACKEND_ROOT / "eval"

ENGINE_LAYERS = {
    "assistant",
    "config",
    "core",
    "infra",
    "ingestion",
    "ml",
    "trace",
}

# app/engine 内：各层不得 import 的层；config/core/trace 是横切层，不限制。
# assistant 是问答运行时（依赖共享底座），底座不得反向 import 它。
FORBIDDEN = {
    "pipeline": {"ingestion", "web"},
    "assistant": {"ingestion", "web"},
    "ingestion": {"assistant", "web"},
    "infra": {"assistant", "ingestion", "web"},
    "ml": {"assistant", "ingestion", "web"},
}

# eval/rag 复用线上检索实现，只放行 assistant.search 子包；助手图与工具仍不得被 eval 依赖
EVAL_ALLOWED_ASSISTANT_PREFIX = "app.engine.assistant.search"

# web 内部分层：api → services → repo → models；下层不得反向 import 上层
WEB_SUBLAYER_FORBIDDEN = {
    "services": {"app.web.api"},
    "repo": {"app.web.api", "app.web.services"},
    "models": {"app.web.api", "app.web.services", "app.web.repo"},
    "schemas": {"app.web.api", "app.web.services", "app.web.repo"},
}


def _imported_modules(path: Path) -> set[str]:
    """收集文件里所有 ``app.*`` 导入的绝对模块名。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
        elif isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
    return {m for m in modules if m.startswith("app.")}


def _engine_layer(module: str) -> str | None:
    """把 ``app.engine.*`` 模块映射到运行时层；非 engine 模块返回 None。"""
    parts = module.split(".")
    if len(parts) < 3 or parts[0] != "app" or parts[1] != "engine":
        return None
    return parts[2] if parts[2] in ENGINE_LAYERS else "pipeline"


def _iter_engine_files(package: str) -> Iterable[Path]:
    if package == "pipeline":
        yield from (ENGINE_ROOT.glob("*.py"))
        return
    yield from (ENGINE_ROOT / package).rglob("*.py")


def _collect_engine_violations(package: str, forbidden: set[str]) -> list[str]:
    violations: list[str] = []
    for path in _iter_engine_files(package):
        if "__pycache__" in path.parts:
            continue
        for module in _imported_modules(path):
            if _engine_layer(module) in forbidden:
                violations.append(f"{path.relative_to(BACKEND_ROOT)}: {package} -> {module}")
    return violations


def test_engine_layers_follow_direction() -> None:
    violations: list[str] = []
    for package, forbidden in FORBIDDEN.items():
        violations += _collect_engine_violations(package, forbidden)

    assert not violations, "Engine 运行时跨层 import 违反依赖方向：\n" + "\n".join(violations)


def test_web_api_does_not_import_engine_runtime() -> None:
    violations: list[str] = []
    for path in (APP_ROOT / "web" / "api").rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        for module in _imported_modules(path):
            if module.startswith("app.engine"):
                violations.append(f"{path.relative_to(BACKEND_ROOT)}: api -> {module}")

    assert not violations, "web/api 绕过 services 直接依赖 Engine 运行时：\n" + "\n".join(violations)


def test_web_sublayers_follow_direction() -> None:
    violations: list[str] = []
    for package, forbidden_prefixes in WEB_SUBLAYER_FORBIDDEN.items():
        for path in (APP_ROOT / "web" / package).rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            for module in _imported_modules(path):
                if any(
                    module == prefix or module.startswith(prefix + ".")
                    for prefix in forbidden_prefixes
                ):
                    violations.append(f"{path.relative_to(BACKEND_ROOT)}: {package} -> {module}")

    assert not violations, "web 内部分层反向依赖：\n" + "\n".join(violations)


def test_eval_does_not_import_runtime_pipelines() -> None:
    violations: list[str] = []
    for path in EVAL_ROOT.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        for module in _imported_modules(path):
            if module.startswith("app.web"):
                violations.append(f"{path.relative_to(BACKEND_ROOT)}: eval -> {module}")
                continue
            layer = _engine_layer(module)
            if layer in {"pipeline", "ingestion"}:
                violations.append(f"{path.relative_to(BACKEND_ROOT)}: eval -> {module}")
            elif layer == "assistant" and not (
                module == EVAL_ALLOWED_ASSISTANT_PREFIX
                or module.startswith(EVAL_ALLOWED_ASSISTANT_PREFIX + ".")
            ):
                violations.append(f"{path.relative_to(BACKEND_ROOT)}: eval -> {module}")

    assert not violations, "eval 反向依赖运行时编排：\n" + "\n".join(violations)
