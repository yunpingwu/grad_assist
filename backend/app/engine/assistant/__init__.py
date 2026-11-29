"""问答助手运行时：图装配、状态、中间件、压缩、事件流与工具。

共享底座（config/core/infra/trace/ml/retrieval）留在 ``app.engine`` 根，本包只依赖它们，
不被它们反向依赖；摄入流水线与离线评测不经过本包。
"""
