"""HyDE 假设文档生成：让模型先写一段假设回答，再交给调用方做第二路召回。"""

from __future__ import annotations

from pathlib import Path

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.engine.core import load_prompt, logger
from app.engine.infra.llm import get_llm_client

# HyDE 提示词随检索能力一起演进，放在本包内，不再占用 engine/prompts
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"


async def hyde_doc_generate(search_query: str) -> str:
    """用 LLM 生成假设性回答文档（HyDE）。"""
    if not search_query:
        raise ValueError("检索问句为空")
    template = load_prompt("hyde_doc_generate", prompts_dir=PROMPTS_DIR)
    prompt = ChatPromptTemplate.from_template(template)
    llm = get_llm_client(max_retries=3, enable_thinking=False)
    chain = prompt | llm | StrOutputParser()
    output = await chain.ainvoke(
        {
            "search_query": search_query,
        },
        config={"tags": ["trace_role:hyde"]},
    )
    hyde_doc = output.strip()
    logger.info(f"假设性文档预览：{hyde_doc[:100]}")

    return hyde_doc
