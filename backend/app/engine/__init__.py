"""业务运行时包（engine）：问答助手 + 摄入/检索能力 + 底座。

问答助手自身的图、状态、中间件、工具与提示词都在 ``assistant/``；config、core、infra、
ingestion、ml、prompts、retrieval、trace 是共享底座与能力层，放在包根。Web 层是组合根，
只允许依赖本包，反向依赖由 ``tests/test_layering.py`` 钉住。
"""
