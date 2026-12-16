"""Official AGX (`https://agx.cool/api/v1`) multiplayer game arena integration for EvoGit-Harness."""

from .client import AGX_KNOWN_GAMES, AGXArenaClient, AGXGameProfile, MatchTelemetryDigest
from .evolver import AGXBotEvolutionResult, AGXBotEvolutionRunner
from .validator import AGXLocalPreFlightValidator, PreFlightReport

__all__ = [
    "AGX_KNOWN_GAMES",
    "AGXArenaClient",
    "AGXBotEvolutionResult",
    "AGXBotEvolutionRunner",
    "AGXGameProfile",
    "AGXLocalPreFlightValidator",
    "MatchTelemetryDigest",
    "PreFlightReport",
]
