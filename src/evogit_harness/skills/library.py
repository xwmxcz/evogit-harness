"""Self-growing skill registry with empirical reliability gating and commit sync.

Implements Topic 4.3 Dimension ③ (Skill Library):
Starts 100% empty, admits only AST-safe skills that pass unit assertions, tracks
live execution reliability, auto-quarantines flaky skills, and supports rollback.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..types import SkillSpec
from .sandbox import SkillSandbox


class SelfGrowingSkillLibrary:
    """Persistent registry of verified reusable Python skills."""

    def __init__(
        self,
        storage_path: Path | None = None,
        sandbox: SkillSandbox | None = None,
        quarantine_threshold: float = 0.35,
    ) -> None:
        self.storage_path = storage_path
        self.sandbox = sandbox or SkillSandbox()
        self.quarantine_threshold = quarantine_threshold
        self._skills: dict[str, SkillSpec] = {}
        if self.storage_path and self.storage_path.exists():
            self.load()

    def __len__(self) -> int:
        return len(self._skills)

    def active_skills(self, domain_tag: str | None = None) -> list[SkillSpec]:
        out = [
            sk
            for sk in self._skills.values()
            if sk.active and (domain_tag is None or sk.domain_tag in (domain_tag, "*"))
        ]
        out.sort(key=lambda s: (s.reliability, s.calls), reverse=True)
        return out

    def active_skill_names(self) -> list[str]:
        return sorted(sk.name for sk in self._skills.values() if sk.active)

    def get(self, name: str) -> SkillSpec | None:
        return self._skills.get(name)

    def register(self, skill: SkillSpec) -> tuple[bool, str]:
        """Verify in sandbox and register into the library."""
        ok, reason = self.sandbox.verify_skill(skill)
        if not ok:
            return False, reason
        skill.active = True
        self._skills[skill.name] = skill
        self.save()
        return True, "registered"

    def invoke(self, name: str, kwargs: dict[str, Any] | Any) -> tuple[bool, Any, str]:
        """Execute a registered skill and update reliability statistics."""
        skill = self._skills.get(name)
        if skill is None or not skill.active:
            return False, None, f"Skill '{name}' is not active or registered."

        ok, result, err = self.sandbox.execute_skill(skill, kwargs)
        skill.calls += 1
        if ok:
            skill.successes += 1
        elif skill.calls >= 3 and skill.reliability < self.quarantine_threshold:
            skill.active = False
            err = f"{err} [Skill auto-quarantined due to low reliability]"
        self.save()
        return ok, result, err

    def sync_active_set(self, allowed_names: list[str]) -> None:
        """Synchronize active skill flags during EvolutionGitTree commit rollback."""
        allowed = set(allowed_names)
        for sk in self._skills.values():
            sk.active = sk.name in allowed
        self.save()

    def save(self) -> None:
        if not self.storage_path:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [sk.to_dict() for sk in self._skills.values()]
        self.storage_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self) -> None:
        if not self.storage_path or not self.storage_path.exists():
            return
        raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
        self._skills = {entry["name"]: SkillSpec.from_dict(entry) for entry in raw}
