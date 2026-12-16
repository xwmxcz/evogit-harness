"""Five-stratum persistent memory store with hybrid lexical-utility retrieval and consolidation.

Implements Topic 4.3 Dimension ① (Memory):
- Clean empty initialization (zero preloaded answers or domain cheats).
- Five strata: EPISODIC, WORLD_RULE, REFLECTION, META_PLAYBOOK, ANTI_PATTERN.
- Bilingual & code-friendly tokenization (word tokens + character bigrams).
- Utility-weighted hybrid retrieval + periodic consolidation/merging & forgetting.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Callable

from ..types import MemoryItem, MemoryKind
from .embeddings import HybridSemanticEmbedder, extract_concept_tags

_WORD_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")


def _tokenize(text: str) -> list[str]:
    """Tokenize mixed English, code identifiers, and CJK characters."""
    lowered = text.lower()
    raw = _WORD_RE.findall(lowered)
    tokens = list(raw)
    # Add CJK bigrams for accurate Chinese phrase matching without heavy dependencies
    cjk_seq = [t for t in raw if "\u4e00" <= t <= "\u9fff"]
    for idx in range(len(cjk_seq) - 1):
        tokens.append(cjk_seq[idx] + cjk_seq[idx + 1])
    return tokens


class HierarchicalMemoryStore:
    """Persistent multi-stratum memory engine spanning general tasks and games."""

    def __init__(
        self,
        storage_path: Path | None = None,
        max_episodic: int = 40,
        embedder: HybridSemanticEmbedder | None = None,
    ) -> None:
        self.storage_path = storage_path
        self.max_episodic = max_episodic
        self.embedder = embedder or HybridSemanticEmbedder()
        self._items: dict[str, MemoryItem] = {}
        self._vectors: dict[str, list[float]] = {}
        if self.storage_path and self.storage_path.exists():
            self.load()

    def __len__(self) -> int:
        return len(self._items)

    @property
    def items(self) -> list[MemoryItem]:
        return list(self._items.values())

    def count_by_kind(self, kind: MemoryKind, domain_tag: str | None = None) -> int:
        total = 0
        for item in self._items.values():
            if item.kind != kind:
                continue
            if domain_tag is not None and item.domain_tag not in (domain_tag, "*"):
                continue
            total += 1
        return total

    def add(
        self,
        kind: MemoryKind,
        content: str,
        *,
        domain_tag: str = "*",
        tags: list[str] | None = None,
        episode_index: int = 0,
        source_commit: str = "",
        initial_utility: float = 0.55,
    ) -> MemoryItem:
        """Insert or merge a memory item if a near-duplicate already exists."""
        norm_content = " ".join(content.strip().split())
        if not norm_content:
            raise ValueError("Cannot store empty memory item.")

        concept_tags = extract_concept_tags(norm_content)
        merged_tags = sorted(set(tags or []) | set(concept_tags))
        cand_vec = self.embedder.embed(norm_content, extra_tags=merged_tags)

        # Deduplicate or reinforce near-identical existing items (lexical OR high semantic similarity)
        for existing in self._items.values():
            if existing.kind == kind and existing.domain_tag == domain_tag:
                ex_vec = self._get_vector(existing)
                if (
                    self._jaccard(norm_content, existing.content) >= 0.76
                    or (self.embedder.cosine(cand_vec, ex_vec) >= 0.92 and self._jaccard(norm_content, existing.content) >= 0.50)
                ):
                    existing.utility_score = min(1.0, existing.utility_score + 0.08)
                    existing.last_used_episode = max(existing.last_used_episode, episode_index)
                    existing.tags = sorted(set(existing.tags) | set(merged_tags))
                    self._vectors[existing.memory_id] = self.embedder.embed(existing.content, extra_tags=existing.tags)
                    self.save()
                    return existing

        digest = hashlib.sha1(f"{kind.value}:{domain_tag}:{norm_content}".encode("utf-8")).hexdigest()[:10]
        mem_id = f"mem_{kind.value[:4]}_{digest}"
        item = MemoryItem(
            memory_id=mem_id,
            kind=kind,
            content=norm_content,
            domain_tag=domain_tag,
            tags=merged_tags,
            utility_score=initial_utility,
            retrieve_count=0,
            created_episode=episode_index,
            last_used_episode=episode_index,
            source_commit=source_commit,
        )
        self._items[mem_id] = item
        self._vectors[mem_id] = cand_vec
        self.consolidate_and_prune(current_episode=episode_index)
        self.save()
        return item

    def retrieve(
        self,
        query: str,
        *,
        domain_tag: str,
        current_episode: int = 0,
        kinds: list[MemoryKind] | None = None,
        limit: int = 6,
        scorer_fn: Callable[[float, float, float, str, bool], float] | None = None,
        is_unseen_domain: bool = False,
    ) -> list[MemoryItem]:
        """Hybrid BM25-like + utility + recency retrieval (supports evolved meta-scorer)."""
        candidates = [
            it
            for it in self._items.values()
            if (kinds is None or it.kind in kinds)
            and (it.domain_tag in (domain_tag, "*") or it.kind == MemoryKind.META_PLAYBOOK)
        ]
        if not candidates:
            return []

        q_tokens = _tokenize(query)
        q_vec = self.embedder.embed(query, extra_tags=extract_concept_tags(query))
        doc_tokens_map = {it.memory_id: _tokenize(it.content + " " + " ".join(it.tags)) for it in candidates}

        # Document frequency for IDF weighting
        n_docs = len(candidates)
        df: Counter[str] = Counter()
        avg_dl = 0.0
        for toks in doc_tokens_map.values():
            avg_dl += len(toks)
            for tok in set(toks):
                df[tok] += 1
        avg_dl = max(1.0, avg_dl / n_docs)

        scored: list[tuple[float, MemoryItem]] = []
        for item in candidates:
            d_toks = doc_tokens_map[item.memory_id]
            tf = Counter(d_toks)
            dl = max(1, len(d_toks))
            bm25 = 0.0
            for qt in q_tokens:
                if qt not in tf:
                    continue
                idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
                freq = tf[qt]
                k1, b = 1.4, 0.75
                bm25 += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / avg_dl))

            # Hybrid lexical BM25 + dense semantic concept cosine similarity
            bm25_norm = 1.0 - math.exp(-0.35 * bm25) if bm25 > 0 else 0.05
            vec_sim = self.embedder.cosine(q_vec, self._get_vector(item))
            lexical = 0.52 * bm25_norm + 0.48 * vec_sim
            age = max(0, current_episode - item.last_used_episode)
            recency = math.exp(-0.08 * age)

            if scorer_fn is not None:
                try:
                    score = float(
                        scorer_fn(lexical, item.utility_score, recency, item.kind.value, is_unseen_domain)
                    )
                except Exception:
                    score = 0.50 * lexical + 0.32 * item.utility_score + 0.18 * recency
            else:
                stratum_boost = {
                    MemoryKind.ANTI_PATTERN: 0.18,
                    MemoryKind.WORLD_RULE: 0.14,
                    MemoryKind.META_PLAYBOOK: 0.12,
                    MemoryKind.REFLECTION: 0.06,
                    MemoryKind.EPISODIC: 0.0,
                }[item.kind]
                score = 0.50 * lexical + 0.32 * item.utility_score + 0.18 * recency + stratum_boost
            scored.append((score, item))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        selected = [it for _, it in scored[:limit]]
        for it in selected:
            it.retrieve_count += 1
            it.last_used_episode = max(it.last_used_episode, current_episode)
        return selected

    def update_utility(self, memory_ids: list[str], episode_success: bool, reward_delta: float = 0.0) -> None:
        """Credit assignment: reinforce memories present in winning runs, decay unhelpful ones."""
        target = 0.85 if episode_success else max(0.15, 0.45 + 0.15 * math.tanh(reward_delta))
        alpha = 0.25
        for mid in memory_ids:
            item = self._items.get(mid)
            if item is None or item.kind == MemoryKind.ANTI_PATTERN:
                continue
            item.utility_score = round((1.0 - alpha) * item.utility_score + alpha * target, 4)
        self.save()

    def consolidate_and_prune(self, current_episode: int = 0) -> int:
        """Forget stale low-utility episodic memories while preserving high-value abstractions."""
        episodic = [it for it in self._items.values() if it.kind == MemoryKind.EPISODIC]
        if len(episodic) <= self.max_episodic:
            return 0

        # Rank episodic memories by utility + recency; drop bottom overflow
        episodic.sort(
            key=lambda it: (
                0.65 * it.utility_score + 0.35 * math.exp(-0.1 * max(0, current_episode - it.last_used_episode))
            )
        )
        overflow = len(episodic) - self.max_episodic
        removed = 0
        for stale in episodic[:overflow]:
            self._items.pop(stale.memory_id, None)
            self._vectors.pop(stale.memory_id, None)
            removed += 1
        return removed

    def remove_if_prunable(self, memory_id: str) -> bool:
        """Remove a noisy/obsolete memory identified during Sleep Consolidation (protects ANTI_PATTERN)."""
        item = self._items.get(memory_id)
        if item is None or item.kind == MemoryKind.ANTI_PATTERN:
            return False
        self._items.pop(memory_id, None)
        self._vectors.pop(memory_id, None)
        self.save()
        return True

    def _get_vector(self, item: MemoryItem) -> list[float]:
        vec = self._vectors.get(item.memory_id)
        if vec is None:
            vec = self.embedder.embed(item.content, extra_tags=item.tags)
            self._vectors[item.memory_id] = vec
        return vec

    @staticmethod
    def _jaccard(a: str, b: str) -> float:
        ta, tb = set(_tokenize(a)), set(_tokenize(b))
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / len(ta | tb)

    def save(self) -> None:
        if not self.storage_path:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [it.to_dict() for it in self._items.values()]
        self.storage_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self) -> None:
        if not self.storage_path or not self.storage_path.exists():
            return
        raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
        self._items = {entry["memory_id"]: MemoryItem.from_dict(entry) for entry in raw}
