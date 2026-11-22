"""业务运行时包（engine）：问答 Agent 流水线 + 摄入/检索/意图能力 + 底座。

包根目录保留问答 Agent 自身的模块（graph / middleware / tools 等）；config、core、
infra、ingestion、intent、ml、prompts、retrieval、trace 作为子包放在这里。Web 层
是组合根，只允许依赖本包，反向依赖由 ``tests/test_layering.py`` 钉住。
"""
