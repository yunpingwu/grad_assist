"""离线评测子包：``retrieval``（检索消融）与 ``rag``（端到端 RAG 指标）两条独立线。

入口按模块运行，如 ``python -m eval.retrieval.run_ablation`` 或 ``python -m eval.rag.rag``。
"""

from eval.retrieval.channels import (
    run_deep,
    run_dense,
    run_fast,
    run_hybrid,
    run_hyde_rrf,
    run_sparse,
)
from eval.retrieval.dataset import load_dataset
from eval.retrieval.metrics import aggregate_metrics, compute_metrics

__all__ = [
    "load_dataset",
    "compute_metrics",
    "aggregate_metrics",
    "run_fast",
    "run_dense",
    "run_sparse",
    "run_hybrid",
    "run_hyde_rrf",
    "run_deep",
]
