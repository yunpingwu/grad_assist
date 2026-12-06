"""业务运行时包（engine）：问答助手 + 摄入流水线 + 共享底座。

问答助手自身的图、状态、中间件、工具、提示词与检索能力（``assistant/search/``）都在
``assistant/``；config、core、infra、ingestion、ml、trace 是共享底座，放在包根。Web 层
是组合根，只允许依赖本包，反向依赖由 ``tests/test_layering.py`` 钉住。
"""
