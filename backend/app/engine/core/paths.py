"""项目内固定路径常量：web 与 agent 共用，避免 web 反向依赖 agent 工具。"""

from pathlib import Path

# 文件落盘根目录：任务文件落在 {MATERIAL_ROOT}/{教材名}/{task_id}/ 下
MATERIAL_ROOT = Path(__file__).resolve().parents[3] / "study"
