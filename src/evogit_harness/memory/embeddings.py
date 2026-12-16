"""Hybrid semantic concept + signed random-projection vector index (with optional live Embeddings API).

Bridges cross-domain vocabulary gaps (e.g. '服务器超时指数退避重试' <-> '游戏武器技能冷却等待')
even in closed-season environments where only frozen chat models (and no external
embedding server) are provided.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.request
from typing import Any

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")

# 16 domain-agnostic systems & decision-making archetypes bridging Engineering, Data, Ops, and Games
CONCEPT_ONTOLOGY: list[tuple[str, tuple[str, ...]]] = [
    (
        "cooldown_backoff",
        (
            "cooldown", "backoff", "retry", "throttle", "rate", "wait", "delay", "recharge", "stamina",
            "冷却", "退避", "重试", "限流", "超时", "等待", "充能", "体力", "间隔",
        ),
    ),
    (
        "probe_before_commit",
        (
            "probe", "scout", "inspect", "scan", "recon", "explore", "telemetry", "diagnose", "hypothesis",
            "探测", "侦察", "检查", "日志", "扫描", "试探", "诊断", "摸清", "先探",
        ),
    ),
    (
        "prerequisite_invariant",
        (
            "prerequisite", "dry_run", "shield", "precondition", "invariant", "before", "ready", "calibrated",
            "前置", "预检", "护盾", "演练", "先决", "条件", "校验后", "准备就绪",
        ),
    ),
    (
        "exact_code_offload",
        (
            "modulo", "crc", "checksum", "formula", "skill", "calculate", "arithmetic", "exact", "hash",
            "取模", "校验码", "公式", "技能", "精确计算", "算术", "函数", "脚本计算",
        ),
    ),
    (
        "checkpoint_rollback",
        (
            "rollback", "revert", "canary", "snapshot", "backup", "undo", "recover", "fallback",
            "回退", "回滚", "快照", "备份", "撤销", "恢复", "金丝雀", "兜底",
        ),
    ),
    (
        "resource_budgeting",
        (
            "energy", "budget", "token", "ammo", "mana", "chip", "stack", "quota", "capacity", "memory",
            "能量", "预算", "筹码", "弹药", "资源", "额度", "容量", "开销",
        ),
    ),
    (
        "cover_risk_mitigation",
        (
            "cover", "bush", "defend", "hedge", "fold", "ambush", "evade", "safe", "guard",
            "掩体", "草丛", "防守", "规避", "弃牌", "埋伏", "安全", "防护",
        ),
    ),
    (
        "schema_contract",
        (
            "json", "schema", "format", "type", "contract", "parse", "mask", "legal", "valid",
            "格式", "结构", "解析", "掩码", "合法动作", "字段", "契约",
        ),
    ),
    (
        "loop_anti_stagnation",
        (
            "loop", "repeat", "stuck", "stagnant", "duplicate", "cycle", "deadlock", "switch",
            "死循环", "重复", "卡住", "停滞", "切换策略", "死锁",
        ),
    ),
    (
        "adversarial_adaptation",
        (
            "opponent", "enemy", "aggressive", "counter", "bluff", "stance", "competitor",
            "对手", "敌方", "激进", "反制", "博弈", "姿态", "对抗",
        ),
    ),
    (
        "verification_test",
        (
            "verify", "assert", "unittest", "test", "health", "confirm", "validate",
            "验证", "断言", "单测", "测试", "健康检查", "确认",
        ),
    ),
    (
        "hierarchical_decomposition",
        (
            "subgoal", "phase", "plan", "decompose", "pipeline", "stage", "sequence",
            "子目标", "阶段", "规划", "拆解", "流水线", "步骤", "顺序",
        ),
    ),
]


def extract_concept_tags(text: str) -> list[str]:
    """Extract canonical cross-domain concept primitives activated by `text`."""
    lowered = text.lower()
    matched: list[str] = []
    for concept_id, keywords in CONCEPT_ONTOLOGY:
        if any(kw in lowered for kw in keywords):
            matched.append(concept_id)
    return matched


class HybridSemanticEmbedder:
    """Computes L2-normalized semantic vectors (concept dims + signed LSH projection, or live API)."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = max(64, dim)
        self.live_model = os.environ.get("EVOGIT_EMBEDDING_MODEL", "").strip()
        self.api_base = os.environ.get("EVOGIT_API_BASE", "https://api-inference.modelscope.cn/v1").rstrip("/")
        self.api_key = os.environ.get("EVOGIT_API_KEY") or os.environ.get("MODELSCOPE_API_TOKEN") or ""

    def embed(self, text: str, extra_tags: list[str] | None = None) -> list[float]:
        if self.live_model and self.api_key:
            live_vec = self._try_live_embedding(text)
            if live_vec:
                return live_vec
        return self._local_semantic_embed(text, extra_tags=extra_tags)

    def _local_semantic_embed(self, text: str, extra_tags: list[str] | None = None) -> list[float]:
        vec = [0.0] * self.dim
        n_concepts = len(CONCEPT_ONTOLOGY)
        lowered = text.lower()

        # 1. High-weight canonical cross-domain concept dimensions (dims 0 .. n_concepts-1)
        active_concepts = set(extract_concept_tags(lowered))
        if extra_tags:
            for t in extra_tags:
                active_concepts.update(extract_concept_tags(t))
                for idx, (cid, _) in enumerate(CONCEPT_ONTOLOGY):
                    if t == cid:
                        active_concepts.add(cid)

        for idx, (cid, keywords) in enumerate(CONCEPT_ONTOLOGY):
            if cid in active_concepts:
                hits = sum(1 for kw in keywords if kw in lowered)
                vec[idx] += 2.2 + 0.35 * min(4, hits)

        # 2. Signed random projection of word tokens + character n-grams (dims n_concepts .. dim-1)
        proj_span = self.dim - n_concepts
        tokens = _TOKEN_RE.findall(lowered)
        features = list(tokens)
        # Add character 2-grams & 3-grams for morphological / CJK compound robustness
        compact = "".join(tokens)
        for k in (2, 3):
            for i in range(max(0, len(compact) - k + 1)):
                features.append(compact[i : i + k])

        for feat in features:
            digest = hashlib.md5(feat.encode("utf-8")).digest()
            bucket = n_concepts + (int.from_bytes(digest[:2], "little") % proj_span)
            sign = 1.0 if (digest[2] & 1) == 0 else -1.0
            weight = 0.45 if len(feat) <= 2 else 0.75
            vec[bucket] += sign * weight

        return self._l2_normalize(vec)

    def _try_live_embedding(self, text: str) -> list[float] | None:
        req = urllib.request.Request(
            f"{self.api_base}/embeddings",
            data=json.dumps({"model": self.live_model, "input": [text[:2000]]}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "EvoGit-Harness/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                payload: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
                raw = [float(x) for x in payload["data"][0]["embedding"]]
                return self._l2_normalize(raw)
        except Exception:
            return None

    @staticmethod
    def cosine(vec_a: list[float], vec_b: list[float]) -> float:
        if not vec_a or not vec_b or len(vec_a) != len(vec_b):
            return 0.0
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        return max(0.0, min(1.0, dot))

    @staticmethod
    def _l2_normalize(vec: list[float]) -> list[float]:
        norm = math.sqrt(sum(v * v for v in vec))
        if norm < 1e-9:
            return vec
        return [round(v / norm, 5) for v in vec]
