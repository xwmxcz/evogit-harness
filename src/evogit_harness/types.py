"""Core domain types and data structures for EvoGit-Harness."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class ModelTier(str, Enum):
    """Frozen foundation model capacity tier detected by behavioral micro-probes."""

    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


class MemoryKind(str, Enum):
    """Five-stratum memory hierarchy for long-horizon cross-domain transfer."""

    EPISODIC = "episodic"            # Short-term compressed episode summaries
    WORLD_RULE = "world_rule"        # Environment-specific verified rules/mechanics
    REFLECTION = "reflection"        # Causal post-mortem diagnosis of failures/wins
    META_PLAYBOOK = "meta_playbook"  # De-contextualized cross-domain principles
    ANTI_PATTERN = "anti_pattern"    # Rolled-back self-edits or toxic action patterns


@dataclass
class EnvironmentSpec:
    """Metadata provided when a task or AGX game is dispatched to the harness."""

    env_id: str
    domain: str  # e.g. "code_eng", "data_analysis", "auto_ops", "agx_game"
    description: str
    available_actions: list[str] = field(default_factory=list)
    is_realtime: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ActionStep:
    """Single interaction step recorded during an unattended episode."""

    step_index: int
    observation: str
    thought: str
    action: str
    action_args: dict[str, Any] = field(default_factory=dict)
    strategy_mode: str = "exploit"
    skill_invoked: str | None = None
    skill_output: str | None = None
    reward: float = 0.0
    error: str | None = None
    is_probe_step: bool = False


@dataclass
class EpisodeTrace:
    """Complete trajectory and objective metrics for one task or game match."""

    episode_id: str
    env_spec: EnvironmentSpec
    commit_id: str
    model_tier: ModelTier
    steps: list[ActionStep] = field(default_factory=list)
    total_reward: float = 0.0
    success: bool = False
    malformed_outputs: int = 0
    tool_errors: int = 0
    elapsed_sec: float = 0.0
    summary: str = ""


@dataclass
class MemoryItem:
    """A structured memory record with empirical utility tracking."""

    memory_id: str
    kind: MemoryKind
    content: str
    domain_tag: str  # "*" for cross-domain meta-playbooks
    tags: list[str] = field(default_factory=list)
    utility_score: float = 0.5
    retrieve_count: int = 0
    created_episode: int = 0
    last_used_episode: int = 0
    source_commit: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["kind"] = self.kind.value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryItem:
        payload = dict(data)
        payload["kind"] = MemoryKind(payload["kind"])
        return cls(**payload)


@dataclass
class SkillSpec:
    """Self-synthesized, sandbox-verified executable Python skill."""

    name: str
    description: str
    signature: str
    python_code: str
    test_code: str
    domain_tag: str = "*"
    calls: int = 0
    successes: int = 0
    active: bool = True
    created_commit: str = ""

    @property
    def reliability(self) -> float:
        if self.calls == 0:
            return 0.75
        return self.successes / self.calls

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SkillSpec:
        return cls(**data)


@dataclass
class HarnessPolicyConfig:
    """Mutable harness prompt & budget parameters versioned inside EvolutionGitTree."""

    system_directive: str = (
        "You are an autonomous self-improving agent. Observe carefully, verify "
        "hypotheses before committing to irreversible actions, reuse verified "
        "skills when applicable, and emit valid structured JSON decisions."
    )
    context_token_budget: int = 3200
    exploration_rate: float = 0.20
    cold_start_probe_steps: int = 2
    max_memory_items: int = 6
    prefer_compiled_skills: bool = True
    reflection_depth: int = 2

    def clone(self) -> HarnessPolicyConfig:
        return HarnessPolicyConfig(**asdict(self))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HarnessPolicyConfig:
        return cls(**data)


@dataclass
class PolicyPatch:
    """Candidate self-modification proposed by CausalReflector (prompts, skills, and meta-code)."""

    rationale: str
    config_overrides: dict[str, Any] = field(default_factory=dict)
    meta_code_patches: dict[str, str] = field(default_factory=dict)  # component_name -> new python code
    new_meta_rules: list[str] = field(default_factory=list)
    new_world_rules: list[str] = field(default_factory=list)
    candidate_skills: list[SkillSpec] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not (
            self.config_overrides
            or self.meta_code_patches
            or self.new_meta_rules
            or self.new_world_rules
            or self.candidate_skills
        )


@dataclass
class EvolutionCommit:
    """Immutable Git-like commit tracking prompt, skill, AND meta-component code evolution."""

    commit_id: str
    parent_id: str | None
    episode_index: int
    message: str
    config_snapshot: dict[str, Any]
    active_skills: list[str]
    meta_code_snapshot: dict[str, str] = field(default_factory=dict)
    modified_components: list[str] = field(default_factory=list)
    code_diff: str = ""
    status: str = "ACTIVE"  # ACTIVE | SUPERSEDED | ROLLED_BACK
    window_rewards: list[float] = field(default_factory=list)
    window_errors: list[int] = field(default_factory=list)
    rollback_reason: str | None = None

    @property
    def mean_reward(self) -> float:
        if not self.window_rewards:
            return 0.0
        return sum(self.window_rewards) / len(self.window_rewards)

    @property
    def mean_errors(self) -> float:
        if not self.window_errors:
            return 0.0
        return sum(self.window_errors) / len(self.window_errors)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvolutionCommit:
        return cls(**data)
