"""SQT — Static-Q Transformer.

Drop the content projection ``Q = W_q(x)`` and replace it with a
learnable per-position-and-head table ``Q_table[t, h]``. Keys and
values stay content-based.

Motivation: ablation experiments on small character-level Transformers
show that replacing Q with a single learnable constant raises
perplexity by only ~2%. SQT formalises this observation as an
architecture: each position carries its own fixed query "role" that
does not depend on the token at that position.

If perplexity stays close to the standard baseline at 1M and 10M
parameters, SQT becomes a real architectural simplification:
``q_proj`` is gone, the runtime saves a matmul, and the table is small
when ``max_seq_len`` is moderate.

This package is research scaffolding: a single benchmark
(``sqt.bench.sweep``) trains baseline and SQT side by side at three
parameter scales and reports perplexity, parameter count, and time.
"""

__version__ = "0.1.0"

from sqt.model import LMConfig, BaselineLM, SQTLM, HybridLM  # noqa: F401
