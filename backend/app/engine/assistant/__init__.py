"""问答助手运行时：图装配、状态、中间件、压缩、事件流、工具与知识库检索。

共享底座（config/core/infra/trace/ml）留在 ``app.engine`` 根，本包只依赖它们；
摄入流水线不经过本包。``search/`` 是线上检索实现，eval/rag 直接复用它。
"""
