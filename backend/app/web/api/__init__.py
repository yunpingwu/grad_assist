"""HTTP 路由层：按业务域分包（auth / assistant / ingest）。

每个域包只做参数校验、依赖注入与响应封装，业务逻辑在 ``app/web/services``；
``router.py`` 只负责把三个域的路由挂到同一个 FastAPI。
"""
