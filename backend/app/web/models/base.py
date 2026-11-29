"""Web 业务 ORM 基类。

auth 与 knowledge 共用同一份 metadata：knowledge.knowledge_bases.owner_id 要
声明到 ``auth.users.id`` 的外键，跨 Base 会导致 mapper 配置时找不到目标表。
表结构仍由 ``sql/init.sql`` 管理，进程内不建表。
"""

from __future__ import annotations

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass
