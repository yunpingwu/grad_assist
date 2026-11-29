"""问答助手域响应模型：暂无 HTTP JSON 响应模型。

对话走 SSE 帧（``done`` 事件附带 request_id / retrieved_chunk_ids / answer_content），
会话列表与产物文件以 ``list[dict]`` 直接返回；后续要加收藏/导出等 JSON 接口时再落位。
"""
