"""Agent 公开常量：供流水线内部与 web 编排层共用，避免 web import 具体工具模块。"""

# 取消澄清的 resume 标记：前端/服务端在「新问题撞上澄清挂起」时发送 → 工具返回空答案，模型自行兜底
CANCEL_MARKER = "cancelled"
