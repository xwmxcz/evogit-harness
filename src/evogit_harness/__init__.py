"""EvoGit-Harness: Transactional, Scale-Aware Recursive Self-Improving Agent Harness."""

from .types import (
    ActionStep,
    EnvironmentSpec,
    EpisodeTrace,
    EvolutionCommit,
    HarnessPolicyConfig,
    MemoryItem,
    MemoryKind,
    ModelTier,
    PolicyPatch,
    SkillSpec,
)
from .evolution.harness import EvoGitHarness

__version__ = "0.1.0"
__all__ = [
    "ActionStep",
    "EnvironmentSpec",
    "EpisodeTrace",
    "EvoGitHarness",
    "EvolutionCommit",
    "HarnessPolicyConfig",
    "MemoryItem",
    "MemoryKind",
    "ModelTier",
    "PolicyPatch",
    "SkillSpec",
]
