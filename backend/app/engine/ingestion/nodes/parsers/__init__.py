"""格式并行节点包：每个模块导出 ``parse_<fmt>`` LangGraph 节点函数。

这里不是注册表；节点名就是 ``source_type``，由 ``graph.py`` 直接 add_node。
"""
