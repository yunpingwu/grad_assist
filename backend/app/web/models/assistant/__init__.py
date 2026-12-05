"""问答助手域 ORM：暂无业务表。

会话状态由 LangGraph checkpoint 管理（PostgreSQL ``assistant`` schema，表由
``AsyncPostgresSaver.setup()`` 创建），不属于 Web 业务表；这里保留域包占位，
后续若有助手侧配置/收藏等持久化实体再落位。
"""
