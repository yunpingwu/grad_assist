"""项目内固定路径常量：web 与 assistant 共用，避免 web 反向依赖助手工具。"""

from pathlib import Path

# 文件落盘根目录：任务文件落在 {MATERIAL_ROOT}/u{user_id}/{task_id}/ 下
MATERIAL_ROOT = Path(__file__).resolve().parents[3] / "assistant"

# 知识库上传根目录：{UPLOAD_ROOT}/{owner_id}/{kb_id}/{task_id}/{files,work}
UPLOAD_ROOT = Path(__file__).resolve().parents[3] / "uploads"
