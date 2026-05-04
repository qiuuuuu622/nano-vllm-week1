"""Workload construction utilities for Week 1 benchmarks.

Goal: produce reproducible long prompts with controllable prefix-sharing
structure, so that each benchmark highlights a specific cache behavior.

Design choices:
- Content comes from a small pool of real, long text (so decode output is
  meaningful, not garbage). We use a handful of public-domain long
  documents bundled as plain strings. You can swap these for your own
  files by editing DOCS below.
- Token length is enforced by tokenizing with the model's own tokenizer
  and slicing. This way "50K tokens" is exactly 50K model tokens.
- Determinism: seed everything so that two baseline runs give the same
  cache lookup keys.
"""

from __future__ import annotations
import hashlib
import random
from dataclasses import dataclass, field
from typing import Callable
import numpy as np

# A tiny built-in corpus. In practice replace with ``open('file.txt').read()``.
# These are intentionally distinct in topic so the tokenizer yields different
# token sequences and cache lookups across documents DO miss.
_DOC_SEEDS = {
    "ml": (
        "Machine learning systems in production rarely match the clean "
        "abstractions found in textbooks. Data pipelines break in subtle "
        "ways, features drift, and the cost of a wrong prediction is "
        "context-dependent. Practitioners learn quickly that monitoring is "
        "more important than modeling, and that a boring gradient boosted "
        "tree often outperforms a carefully tuned neural network when the "
        "signal is weak and the label is noisy. "
    ),
    "history": (
        "The decline of the Roman Republic was neither sudden nor the fault "
        "of any single figure. Senatorial factions competed for patronage, "
        "the urban poor swelled as small farms were consolidated, and the "
        "professionalisation of the legions meant soldiers felt loyalty to "
        "their commanders rather than the state. Each reform bill that "
        "passed carried unintended second-order effects that later reformers "
        "had to unwind. "
    ),
    "biology": (
        "Protein folding involves a search over an astronomical "
        "configuration space, yet most proteins reliably find the same "
        "native state within milliseconds. The paradox is resolved by the "
        "funnel-shaped energy landscape: the surface is biased toward the "
        "native conformation, so even random thermal motion guides the "
        "chain downhill. Misfolded intermediates exist, and chaperone "
        "proteins shepherd them back. "
    ),
    "economics": (
        "Monetary policy operates through channels that are harder to see "
        "than to feel. A rate change affects mortgage payments, corporate "
        "borrowing, currency parity and inflation expectations on different "
        "timescales. Central banks therefore speak carefully: a single "
        "adjective in a statement can move markets more than the policy "
        "change itself. Forward guidance is thus a policy instrument in "
        "its own right. "
    ),
    "engineering": (
        "Reliability engineering begins with the acceptance that components "
        "will fail. The job is not to prevent every failure but to ensure "
        "that no single failure causes catastrophic loss. Redundancy, "
        "graceful degradation, and human override are the classic tools. "
        "When these are absent from the design, no amount of process "
        "discipline will save the operator from a bad day. "
    ),
}


def _inflate(seed: str, target_chars: int, rng: random.Random) -> str:
    """Expand a seed string to roughly target_chars characters by repeating
    it with small stylistic variations so the tokenizer produces many
    different tokens (not just the same ones over and over)."""
    out = []
    variants = [seed, seed.replace(". ", ".\n"), seed.upper(), seed.lower()]
    while sum(len(s) for s in out) < target_chars:
        out.append(rng.choice(variants))
    return "".join(out)[:target_chars]


@dataclass
class Document:
    doc_id: str
    text: str
    token_ids: list[int] = field(default_factory=list)

    @property
    def n_tokens(self) -> int:
        return len(self.token_ids)


def build_documents(
    tokenizer,
    num_docs: int = 5,
    tokens_per_doc: int = 50_000,
    seed: int = 0,
) -> list[Document]:
    """Produce a small pool of long documents, each exactly ``tokens_per_doc``
    tokens long. Re-running with the same seed returns the same docs."""
    rng = random.Random(seed)
    keys = list(_DOC_SEEDS.keys())
    # target chars: assume ~3.5 chars per token as a safe upper bound
    target_chars = int(tokens_per_doc * 5)
    docs: list[Document] = []
    for i in range(num_docs):
        k = keys[i % len(keys)]
        text = _inflate(_DOC_SEEDS[k], target_chars, rng)
        ids = tokenizer.encode(text)
        if len(ids) < tokens_per_doc:
            # inflate more
            text = _inflate(_DOC_SEEDS[k], target_chars * 2, rng)
            ids = tokenizer.encode(text)
        ids = ids[:tokens_per_doc]
        # variant id so that docs with the same seed key still differ
        docs.append(Document(doc_id=f"doc_{i}_{k}", text=tokenizer.decode(ids), token_ids=ids))
    return docs


SYSTEM_PROMPT_TEXT = (
    "You are a meticulous research assistant. When answering questions, "
    "you ground every claim in the document provided above. If the "
    "document does not contain the information needed, you say so "
    "explicitly rather than guess. Keep answers concise. "
)


def build_system_prompt_ids(tokenizer, target_tokens: int = 2000) -> list[int]:
    """Produce a fixed system prompt of roughly target_tokens tokens.

    Repeats the base text to hit the target. Returned exactly trimmed."""
    base_ids = tokenizer.encode(SYSTEM_PROMPT_TEXT)
    out: list[int] = []
    while len(out) < target_tokens:
        out.extend(base_ids)
    return out[:target_tokens]


# --- query pools -----------------------------------------------------------

_RAG_QUERIES = [
    "What is the main argument of this document?",
    "Summarize the document in three bullet points.",
    "Identify two specific claims the author makes.",
    "What evidence does the document cite?",
    "Who is the intended audience of this text?",
    "Does the document present a counter-argument? If so, what is it?",
    "Rewrite the central idea in a single sentence.",
    "List the key terms the author relies on and define each briefly.",
    "What would you ask the author to clarify?",
    "What is one consequence the document does not discuss?",
]


def rag_query_pool(tokenizer, n: int, seed: int = 0) -> list[list[int]]:
    """Return n query token-id lists. Each query is short (~15-30 tokens).

    The query is deliberately varied so that the prefix differs across
    requests for the same document, forcing the engine to produce a new
    *tail* block per request while hopefully hitting the document prefix.
    """
    rng = random.Random(seed)
    out = []
    for i in range(n):
        q = rng.choice(_RAG_QUERIES)
        # append a random number to make it slightly unique, so the final
        # block hash of the full prompt never collides across requests
        q = f"{q} (query #{i})"
        out.append(tokenizer.encode(q))
    return out


_MULTI_TURN_TURNS = [
    "I'd like to study this topic. Where should I start?",
    "Thanks. Can you elaborate on the second point you just made?",
    "Give me an example.",
    "What are common misconceptions about this?",
    "How would I apply this to a real-world problem?",
]


def multi_turn_session_turns(
    tokenizer, num_turns: int, seed: int = 0
) -> list[list[int]]:
    """Return ``num_turns`` turn-token-id lists. Each turn is the *user*
    message only; the multi-turn driver is responsible for concatenating
    history."""
    rng = random.Random(seed)
    out = []
    for i in range(num_turns):
        t = _MULTI_TURN_TURNS[i % len(_MULTI_TURN_TURNS)]
        out.append(tokenizer.encode(f"[Turn {i}] {t}"))
    return out


# --- prompt composition helpers -------------------------------------------

def compose_prompt_ids(*parts: list[int]) -> list[int]:
    """Concatenate several token-id lists into one prompt."""
    out = []
    for p in parts:
        out.extend(p)
    return out


def prompt_fingerprint(token_ids: list[int]) -> str:
    """Stable short id for a prompt, for logging across runs."""
    arr = np.asarray(token_ids, dtype=np.int32)
    h = hashlib.sha1(arr.tobytes()).hexdigest()
    return h[:12]
