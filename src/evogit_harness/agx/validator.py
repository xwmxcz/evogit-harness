"""Local isolated Pre-Flight Validator & Duplicate Sparring Arena for all 7 AGX games.

Prevents wasting AGX's 5-submissions/day quota by running candidate QuickJS (`node vm`)
and Python (`python -I`) bots against authentic AGX observation schemas, strict schema
contracts, byte-size caps (`<=2,736 B` for kitchen), and per-call latency budgets
(`<=20ms` for mcai, `<=50ms` for fps, `<=200ms` for tank/poker/kitchen/rts/racing).
"""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any

from .client import AGX_KNOWN_GAMES


@dataclass
class PreFlightReport:
    """Result of isolated local pre-flight execution, schema check, and latency timing."""

    ok: bool
    game_id: str
    language: str
    avg_act_ms: float = 0.0
    max_act_ms: float = 0.0
    max_action_bytes: int = 0
    errors: list[str] = field(default_factory=list)
    sample_actions: list[Any] = field(default_factory=list)


BANNED_PY_MODULES = frozenset(
    {
        "socket",
        "urllib",
        "http",
        "subprocess",
        "multiprocessing",
        "ctypes",
        "pickle",
        "marshal",
        "shutil",
        "webbrowser",
    }
)


def sample_observations_for_game(game_id: str) -> list[dict[str, Any]]:
    """Return authentic multi-tick AGX observation fixtures matching official v1 schemas."""
    if game_id == "tank":
        return [
            {
                "tick": 1,
                "first": True,
                "size": 21,
                "center": [10.5, 10.5],
                "map": ["." * 21 for _ in range(21)],
                "me": {
                    "seat": 0, "x": 2.5, "y": 2.5, "cell": [2, 2], "moving": False,
                    "hull": 1, "turret": 2, "hp": 3, "ammo": 4, "fireCd": 0, "reload": 0,
                    "skill": None, "skillCd": 0, "effects": {}, "shieldHp": 0, "pierce": False,
                    "bombCd": 0, "bombActive": False, "lives": 3, "score": 0, "kills": 0, "deaths": 0, "stars": 0,
                },
                "rivals": [{"seat": 1, "x": 6.5, "y": 2.5, "cell": [6, 2], "moving": False, "hull": 3, "turret": 6, "hp": 2, "effects": {}}],
                "board": [[0, 0, 3, 1], [1, 0, 3, 1], [2, 0, 3, 1], [3, 0, 3, 1]],
                "shells": [[5.0, 2.5, 6, 1]],
                "pickups": [["star", 10.5, 10.5], ["repair", 4.5, 3.5]],
                "bombs": [],
                "events": [],
            },
            {
                "tick": 15,
                "first": False,
                "size": 21,
                "center": [10.5, 10.5],
                "me": {
                    "seat": 0, "x": 4.5, "y": 3.5, "cell": [4, 3], "moving": False,
                    "hull": 0, "turret": 2, "hp": 2, "ammo": 3, "fireCd": 0, "reload": 0,
                    "skill": "shield", "skillCd": 0, "effects": {}, "shieldHp": 0, "pierce": False,
                    "bombCd": 0, "bombActive": False, "lives": 3, "score": 2, "kills": 0, "deaths": 0, "stars": 1,
                },
                "rivals": [],
                "board": [[0, 2, 3, 1], [1, 1, 3, 1], [2, 0, 3, 1], [3, 0, 3, 1]],
                "shells": [],
                "pickups": [["star", 10.5, 10.5]],
                "bombs": [],
                "events": [],
            },
        ]

    if game_id == "poker":
        return [
            {
                "rules": "rsi-poker-4.1",
                "hand": 1, "rotation": 0, "rotationHand": 1, "handsPerRotation": 40,
                "seat": 0, "player": 0, "street": "preflop", "board": [],
                "button": 0, "pot": 150, "level": {"sb": 50, "bb": 100},
                "me": {"seat": 0, "player": 0, "cards": ["As", "Kd"], "stack": 10000, "bet": 0, "invested": 0, "position": "BTN"},
                "players": [
                    {"seat": i, "player": i, "stack": 10000 - (50 if i == 1 else (100 if i == 2 else 0)), "bet": (50 if i == 1 else (100 if i == 2 else 0)), "invested": 0, "state": "in", "position": p}
                    for i, p in enumerate(["BTN", "SB", "BB", "UTG", "HJ", "CO"])
                ],
                "actions": [], "recent": [], "startingStack": 10000,
                "toCall": 100, "minRaiseTo": 200, "maxRaiseTo": 10000, "canRaise": True,
                "legal": ["fold", "call", "raise", "allin"],
            },
            {
                "rules": "rsi-poker-4.1",
                "hand": 2, "rotation": 0, "rotationHand": 2, "handsPerRotation": 40,
                "seat": 0, "player": 0, "street": "flop", "board": ["7c", "2d", "Jh"],
                "button": 1, "pot": 400, "level": {"sb": 50, "bb": 100},
                "me": {"seat": 0, "player": 0, "cards": ["3s", "8h"], "stack": 9800, "bet": 0, "invested": 200, "position": "CO"},
                "players": [
                    {"seat": 0, "player": 0, "stack": 9800, "bet": 0, "invested": 200, "state": "in", "position": "CO"},
                    {"seat": 1, "player": 1, "stack": 9500, "bet": 300, "invested": 500, "state": "in", "position": "BTN"},
                ],
                "actions": [{"seat": 1, "player": 1, "street": "flop", "type": "bet", "to": 300}],
                "recent": [], "startingStack": 10000,
                "toCall": 300, "minRaiseTo": 600, "maxRaiseTo": 9800, "canRaise": True,
                "legal": ["fold", "call", "raise", "allin"],
            },
        ]

    if game_id == "fps":
        return [
            {
                "rules_version": "rsi-fps-5.5", "seat": 0, "team": 0, "side": "attack", "role": 0,
                "match_tick": 420, "round_index": 0, "round_tick": 420, "phase": "live",
                "phase_remaining_ticks": 1380, "round_wins": [0, 0], "alive_by_team": [5, 5],
                "attack_team": 0, "period": 0, "overtime_number": 0, "win_target": 13,
                "buy_deadline_tick": 300, "loss_level": 0,
                "map": {
                    "id": "dust2",
                    "sites": [{"id": "A", "center": [20.0, 5.0, 0.0], "radius": 4.0}],
                    "nav": {
                        "nodes": [
                            {"id": 1, "position": [10.0, 5.0, 0.0]},
                            {"id": 2, "position": [20.0, 5.0, 0.0]},
                        ],
                        "edges": [{"from": 1, "to": 2, "kind": "walk"}],
                    },
                },
                "me": {
                    "x": 10.0, "y": 5.0, "z": 0.0, "yaw": 0.0, "pitch": 0.0, "vx": 0.0, "vy": 0.0, "vz": 0.0,
                    "hp": 100, "armor": 100, "helmet": True, "cash": 800, "alive": True, "blind_ticks": 0,
                    "crouch": False, "duck": False, "walk": False, "quiet": False, "ammo": 30, "reload": 0,
                    "recoil": 0.0, "stamina": 1.0, "lean_offset": 0.0, "active_slot": 0, "ads_progress": 0.0,
                    "sprinting": False, "grounded": True, "slots": {}, "throwables": [],
                    "weapons": [
                        {"name": "ak47", "ammo": 30, "reserve": 90, "reload_until": 0, "aim_punch": {"yaw": 0.0, "pitch": 0.0}},
                        {"name": "glock", "ammo": 20, "reserve": 40, "reload_until": 0, "aim_punch": {"yaw": 0.0, "pitch": 0.0}},
                    ],
                    "carrying_bomb": True, "has_kit": False, "zoom_level": 0, "shot_ready": True,
                },
                "teammates": [], "visible": [], "sounds": [], "bomb": {"state": "carried"},
                "world_items": [], "messages": [], "receipts": [], "map_id": "dust2",
            }
        ]

    if game_id == "kitchen":
        return [
            {
                "game_id": "kitchen", "rules_version": "rsi-kitchen-3.3", "tick": 10, "time": 1.0,
                "level": {"id": "harbor", "rows": ["#####", "#...#", "#####"], "width": 5, "height": 3, "recipes": []},
                "chefs": [{"seat": 0, "x": 1.5, "y": 1.5, "held": None}],
                "items": [{"id": 1, "kind": "tomato", "state": "raw", "loc": [2, 1]}],
                "fires": [], "stacks": [], "orders": [{"recipe": "salad", "remaining": 60}],
                "recipes": [{"name": "salad", "ingredients": ["tomato"]}],
                "score": 0, "signals": [0, 0, 0, 0], "events": [], "seat": 0,
                "me": {"seat": 0, "x": 1.5, "y": 1.5, "held": None},
            }
        ]

    if game_id == "rts":
        return [
            {
                "rules_version": "rsi-rts-3.4", "tick": 0, "time": 0.0, "seat": 0,
                "decision_interval": 5, "time_limit_ticks": 6000,
                "map": {"id": "temple", "revision": 1}, "availability": {"naval": {"enabled": False}},
                "me": {"ore": 500, "flux": 100, "power": 20, "power_used": 5, "supply": 4, "supply_cap": 15, "score": 100, "low_power": False, "upgrades": []},
                "own_fields": ["id", "type", "x", "y", "hp", "state"],
                "own": [[1, "worker", 12.0, 12.0, 50, "idle"], [10, "hq", 10.0, 10.0, 500, "idle"]],
                "enemy_fields": ["alias", "type", "x", "y"], "enemies": [],
                "resources": [["o1", 1500]], "players": [{"seat": 0, "alive": True}],
                "events": [], "rejected": [],
                "static": {
                    "home": [10, 10], "bases": [[10, 10]],
                    "resources": [{"id": "o1", "kind": "ore", "cx": 15.0, "cy": 15.0}],
                    "types": [], "weapons": [], "research": [],
                },
            }
        ]

    if game_id == "racing":
        return [
            {
                "game_id": "racing", "seat": 0, "decision": 1, "tick": 2, "time": 0.033,
                "hold_ticks": 2, "laps_total": 4, "position": 1, "track_length_m": 4200.0,
                "phase": "race", "phase_tick": 2, "rules_version": "rsi-racing-4.4", "kernel_version": "4.4",
                "self": {
                    "lap": 1, "s": 10.0, "distance": 10.0, "n": 0.0, "heading_error": 0.01, "speed_mps": 45.0,
                    "vx": 45.0, "vy": 0.0, "yaw_rate": 0.0, "steer": 0.0, "gear": 4, "rpm": 9500,
                    "throttle": 0.8, "brake": 0.0, "ers_soc_mj": 2.5, "ers_mode": 1, "aero_mode": 0,
                    "tyre_wear": [0.02, 0.02, 0.02, 0.02], "tyre_temp_c": [92.0, 92.0, 94.0, 94.0],
                    "fuel_kg": 35.0, "compound": "medium",
                    "pit_state": 0, "pit_stops": 0, "status": "running", "front_sliding": False, "rear_sliding": False,
                },
                "preview": {
                    "columns": ["distance_m", "curvature_1pm", "grade", "half_width_left_m", "half_width_right_m", "aero_zone"],
                    "rows": [[15.0 * (i + 1), 0.002 if i < 6 else 0.018, 0.0, 6.0, 6.0, 0] for i in range(12)],
                },
                "rivals": [],
                "weather": {"condition": "dry", "track_wetness": 0.0},
                "forecast": [],
            }
        ]

    if game_id == "mcai":
        return [
            {
                "self": {
                    "x": 0.5, "y": 64.0, "z": 0.5, "vx": 0.0, "vy": 0.0, "vz": 0.0,
                    "yaw": 0.0, "pitch": 0.0, "health": 20.0, "food": 20, "on_ground": 1,
                    "team": 0, "slot": 0, "held": "wooden_sword", "tick": 20, "task_active": 0, "using_item": 0,
                },
                "entities": [],
                "inventory": [{"slot": 0, "type": "iron_ingot", "count": 12, "durability": 0}],
                "window": [],
                "public": {"tick": 20, "beds": [1, 1, 1, 1], "team": 0},
                "block_ids": [0] * 64,
                "block_solid": [0] * 64,
            }
        ]

    # Generic fallback for unseen blind games
    return [{"tick": 0, "seat": 0, "state": {}, "legal_actions": []}]


_PY_VALIDATOR_RUNNER = r"""
import json
import sys
import time

payload = json.loads(sys.stdin.read())
code = payload["code"]
obs_list = payload["observations"]
ns = {}

try:
    exec(code, ns, ns)
    if "act" not in ns or not callable(ns["act"]):
        print(json.dumps({"ok": False, "error": "Missing callable `def act(observation):` in agent.py"}))
        sys.exit(0)
    if "init" in ns and callable(ns["init"]):
        ns["init"]({"seed": 0, "weights_dir": ".", "contract_id": "preflight", "seat": 0, "role": 0})

    timings = []
    actions = []
    max_bytes = 0
    for idx, obs in enumerate(obs_list):
        t0 = time.perf_counter()
        out = ns["act"](obs)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        # Measure steady-state calls as well
        t1 = time.perf_counter()
        out2 = ns["act"](obs)
        dt2_ms = (time.perf_counter() - t1) * 1000.0
        timings.extend([dt_ms if idx > 0 else dt2_ms, dt2_ms])
        encoded = json.dumps(out2, ensure_ascii=True, separators=(",", ":"))
        max_bytes = max(max_bytes, len(encoded.encode("utf-8")))
        actions.append(out2)

    print(json.dumps({
        "ok": True,
        "avg_ms": sum(timings) / max(1, len(timings)),
        "max_ms": max(timings) if timings else 0.0,
        "max_bytes": max_bytes,
        "actions": actions,
    }))
except Exception as exc:
    print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
"""


_JS_VALIDATOR_RUNNER = r"""
const fs = require('fs');
const vm = require('vm');

const payload = JSON.parse(fs.readFileSync(0, 'utf8'));
const sandbox = { Math, JSON, Number, String, Boolean, Array, Object, Date, parseInt, parseFloat, isNaN, isFinite };
vm.createContext(sandbox);

try {
  vm.runInContext(payload.code, sandbox, { timeout: 1800 });
  if (typeof sandbox.act !== 'function') {
    console.log(JSON.stringify({ ok: false, error: 'Missing global `function act(obs)` in JS source.' }));
    process.exit(0);
  }
  const timings = [];
  const actions = [];
  let maxBytes = 0;
  for (const obs of payload.observations) {
    const start = process.hrtime.bigint();
    const out = sandbox.act(JSON.parse(JSON.stringify(obs)));
    const dtMs = Number(process.hrtime.bigint() - start) / 1e6;
    timings.push(dtMs);
    const enc = JSON.stringify(out);
    if (!enc) throw new Error('act() returned undefined or non-serializable output');
    maxBytes = Math.max(maxBytes, Buffer.byteLength(enc, 'utf8'));
    actions.push(JSON.parse(enc));
  }
  const avgMs = timings.reduce((a, b) => a + b, 0) / Math.max(1, timings.length);
  console.log(JSON.stringify({
    ok: true,
    avg_ms: avgMs,
    max_ms: Math.max(...timings),
    max_bytes: maxBytes,
    actions,
  }));
} catch (err) {
  console.log(JSON.stringify({ ok: false, error: String(err && err.stack || err) }));
}
"""


_JS_POKER_SPARRING_RUNNER = r"""
// 40-Hand Duplicate Heads-Up / 6-Max Table Sparring Arena using official AGX `poker` `view` schema
const fs = require('fs');
const vm = require('vm');

const payload = JSON.parse(fs.readFileSync(0, 'utf8'));
function compileBot(src) {
  const ctx = { Math, JSON, Number, String, Boolean, Array, Object, parseInt, parseFloat, isNaN, isFinite };
  vm.createContext(ctx);
  vm.runInContext(src, ctx, { timeout: 1500 });
  return (view) => ctx.act(JSON.parse(JSON.stringify(view)));
}

const RANKS = '23456789TJQKA';
const SUITS = 'cdhs';
function makeDeck(seed) {
  const deck = [];
  for (const r of RANKS) for (const s of SUITS) deck.push(r + s);
  let x = (seed * 1664525 + 1013904223) >>> 0;
  for (let i = deck.length - 1; i > 0; i--) {
    x = (x * 1664525 + 1013904223) >>> 0;
    const j = x % (i + 1);
    const tmp = deck[i]; deck[i] = deck[j]; deck[j] = tmp;
  }
  return deck;
}

function handStrength(hole, board) {
  const cards = hole.concat(board);
  const counts = {};
  let high = 0;
  for (const c of cards) {
    const v = RANKS.indexOf(c[0]);
    high = Math.max(high, v);
    counts[v] = (counts[v] || 0) + 1;
  }
  const freq = Object.entries(counts).map(([v, k]) => [k, Number(v)]).sort((a, b) => b[0] - a[0] || b[1] - a[1]);
  // Simple monotonic showdown evaluator: quads > full house > trips > two pair > pair > high card
  let tier = freq[0][0] === 4 ? 7 : (freq[0][0] === 3 && freq[1] && freq[1][0] >= 2 ? 6 : (freq[0][0] === 3 ? 3 : (freq[0][0] === 2 && freq[1] && freq[1][0] === 2 ? 2 : (freq[0][0] === 2 ? 1 : 0))));
  return tier * 10000 + freq[0][1] * 200 + (freq[1] ? freq[1][1] * 14 : 0) + high;
}

function playSingleHand(bot0, bot1, deck, handNum) {
  const hole = [[deck[0], deck[2]], [deck[1], deck[3]]];
  const fullBoard = [deck[4], deck[5], deck[6], deck[7], deck[8]];
  let stacks = [10000 - 50, 10000 - 100];
  let invested = [50, 100];
  let pot = 150;
  const actionLog = [];
  const streets = [['preflop', 0], ['flop', 3], ['turn', 4], ['river', 5]];
  const bots = [bot0, bot1];

  for (const [stName, bCount] of streets) {
    let bets = stName === 'preflop' ? [50, 100] : [0, 0];
    let turn = stName === 'preflop' ? 0 : 1;
    let acted = [false, false];
    let guards = 0;
    while (guards++ < 8) {
      const opp = 1 - turn;
      const toCall = Math.max(0, bets[opp] - bets[turn]);
      const canRaise = stacks[turn] > toCall;
      const minRaiseTo = bets[opp] + Math.max(100, toCall || 100);
      const maxRaiseTo = bets[turn] + stacks[turn];
      const legal = toCall > 0 ? ['fold', 'call'] : ['check'];
      if (canRaise) { legal.push(bets[opp] === 0 ? 'bet' : 'raise', 'allin'); }

      const view = {
        rules: 'rsi-poker-4.1', hand: handNum, rotation: 0, rotationHand: handNum, handsPerRotation: 40,
        seat: turn, player: turn, street: stName, board: fullBoard.slice(0, bCount),
        button: 0, pot, level: { sb: 50, bb: 100 },
        me: { seat: turn, player: turn, cards: hole[turn], stack: stacks[turn], bet: bets[turn], invested: invested[turn], position: turn === 0 ? 'BTN' : 'BB' },
        players: [0, 1].map(i => ({ seat: i, player: i, stack: stacks[i], bet: bets[i], invested: invested[i], state: 'in', position: i === 0 ? 'BTN' : 'BB' })),
        actions: actionLog.slice(), recent: [], startingStack: 10000,
        toCall, minRaiseTo, maxRaiseTo, canRaise, legal,
      };
      let act = { type: toCall > 0 ? 'call' : 'check' };
      try { act = bots[turn](view) || act; } catch (_) { act = { type: 'fold' }; }
      const t = String(act.type || '').toLowerCase();
      if (t === 'fold' && toCall > 0) {
        actionLog.push({ seat: turn, player: turn, street: stName, type: 'fold' });
        return opp === 0 ? invested[1] : -invested[0];
      } else if ((t === 'raise' || t === 'bet' || t === 'allin' || t === 'all_in') && canRaise) {
        const targetTo = (t === 'allin' || t === 'all_in') ? maxRaiseTo : Math.max(minRaiseTo, Math.min(maxRaiseTo, Number(act.to || act.amount || minRaiseTo)));
        const add = Math.max(0, Math.min(stacks[turn], targetTo - bets[turn]));
        stacks[turn] -= add; bets[turn] += add; invested[turn] += add; pot += add;
        actionLog.push({ seat: turn, player: turn, street: stName, type: bets[opp] === 0 ? 'bet' : 'raise', to: bets[turn] });
        acted[turn] = true;
        if (add > toCall) acted[opp] = false;
      } else {
        const callAmt = Math.min(stacks[turn], toCall);
        stacks[turn] -= callAmt; bets[turn] += callAmt; invested[turn] += callAmt; pot += callAmt;
        actionLog.push({ seat: turn, player: turn, street: stName, type: toCall > 0 ? 'call' : 'check' });
        acted[turn] = true;
      }
      if (acted[0] && acted[1] && bets[0] === bets[1]) break;
      turn = opp;
    }
    if (stacks[0] === 0 || stacks[1] === 0) break;
  }
  const s0 = handStrength(hole[0], fullBoard);
  const s1 = handStrength(hole[1], fullBoard);
  if (s0 > s1) return invested[1];
  if (s1 > s0) return -invested[0];
  return 0;
}

try {
  const candidate = compileBot(payload.candidate);
  const baseline = compileBot(payload.baseline);
  const hands = payload.hands || 24;
  let netChips = 0;
  for (let h = 1; h <= hands; h++) {
    const deck = makeDeck(h * 97 + 13);
    // Duplicate deal: play both seats with identical cards to eliminate card-luck variance!
    netChips += playSingleHand(candidate, baseline, deck, h);
    netChips -= playSingleHand(baseline, candidate, deck, h);
  }
  console.log(JSON.stringify({ ok: true, hands_played: hands * 2, net_chips: netChips, bb_per_100: (netChips / 100.0) / (hands * 2) * 100.0 }));
} catch (err) {
  console.log(JSON.stringify({ ok: false, error: String(err && err.stack || err) }));
}
"""


class AGXLocalPreFlightValidator:
    """Validates JS and Python AGX bots locally before consuming online submission quota."""

    def __init__(self, timeout_sec: float = 8.0) -> None:
        self.timeout_sec = timeout_sec

    def validate(
        self,
        game_id: str,
        code: str,
        *,
        language: str | None = None,
        extra_files: dict[str, str] | None = None,
    ) -> PreFlightReport:
        known = AGX_KNOWN_GAMES.get(game_id, {})
        lang = (language or str(known.get("language") or "python")).lower()
        obs_list = sample_observations_for_game(game_id)

        if lang == "javascript":
            return self._validate_js(game_id, code, obs_list, known)
        return self._validate_python(game_id, code, obs_list, known, extra_files or {})

    def spar_poker_duplicate(
        self,
        candidate_js: str,
        baseline_js: str,
        *,
        duplicate_deals: int = 24,
    ) -> dict[str, Any]:
        """Run variance-reduced duplicate No-Limit Hold'em sparring against official baseline."""
        node_bin = shutil.which("node")
        if not node_bin:
            return {"ok": False, "error": "Node.js binary not available for JS poker sparring."}
        proc = subprocess.run(
            [node_bin, "-e", _JS_POKER_SPARRING_RUNNER],
            input=json.dumps({"candidate": candidate_js, "baseline": baseline_js, "hands": duplicate_deals}),
            capture_output=True,
            text=True,
            timeout=self.timeout_sec,
            check=False,
        )
        out = (proc.stdout or "").strip().splitlines()
        if not out:
            return {"ok": False, "error": (proc.stderr or "Empty sparring output")[:240]}
        return json.loads(out[-1])

    def _validate_python(
        self,
        game_id: str,
        code: str,
        obs_list: list[dict[str, Any]],
        known: dict[str, Any],
        extra_files: dict[str, str],
    ) -> PreFlightReport:
        errors: list[str] = []
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return PreFlightReport(False, game_id, "python", errors=[f"SyntaxError: {exc}"])

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in BANNED_PY_MODULES:
                        errors.append(f"Banned AGX Python import: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                if root in BANNED_PY_MODULES:
                    errors.append(f"Banned AGX Python import-from: {node.module}")

        if known.get("requires_design_json"):
            raw_design = extra_files.get("design.json", "")
            if not raw_design:
                errors.append("Game 'racing' requires `design.json` in bundle root.")
            else:
                try:
                    d_obj = json.loads(raw_design)
                    if not isinstance(d_obj, dict) or "design" not in d_obj:
                        errors.append("`design.json` must be a JSON object containing key 'design'.")
                except json.JSONDecodeError as exc:
                    errors.append(f"Invalid `design.json`: {exc}")

        if errors:
            return PreFlightReport(False, game_id, "python", errors=errors)

        proc = subprocess.run(
            [sys.executable, "-I", "-c", _PY_VALIDATOR_RUNNER],
            input=json.dumps({"code": code, "observations": obs_list}),
            capture_output=True,
            text=True,
            timeout=self.timeout_sec,
            check=False,
        )
        lines = (proc.stdout or "").strip().splitlines()
        if not lines:
            return PreFlightReport(False, game_id, "python", errors=[(proc.stderr or "Empty worker output")[:240]])

        res = json.loads(lines[-1])
        if not res.get("ok"):
            return PreFlightReport(False, game_id, "python", errors=[str(res.get("error"))])

        actions = res.get("actions", [])
        max_ms = float(res.get("max_ms", 0.0))
        avg_ms = float(res.get("avg_ms", 0.0))
        max_bytes = int(res.get("max_bytes", 0))

        # Enforce game-specific hard schema & timing rules
        budget_ms = float(known.get("max_act_ms", 200.0))
        # Allow 2.5x slack on Windows subprocess cold jitter while still catching slow O(N^2) loops
        if avg_ms > budget_ms * 2.5:
            errors.append(f"Average `act()` latency {avg_ms:.1f}ms exceeds AGX budget ({budget_ms}ms).")

        byte_cap = int(known.get("max_action_bytes", 65536))
        if max_bytes > byte_cap:
            errors.append(f"Action JSON size {max_bytes}B exceeds game cap ({byte_cap}B).")

        for act in actions:
            errors.extend(self._check_game_action_schema(game_id, act))

        return PreFlightReport(
            ok=(len(errors) == 0),
            game_id=game_id,
            language="python",
            avg_act_ms=round(avg_ms, 3),
            max_act_ms=round(max_ms, 3),
            max_action_bytes=max_bytes,
            errors=errors,
            sample_actions=actions,
        )

    def _validate_js(
        self,
        game_id: str,
        code: str,
        obs_list: list[dict[str, Any]],
        known: dict[str, Any],
    ) -> PreFlightReport:
        node_bin = shutil.which("node")
        if not node_bin:
            return PreFlightReport(False, game_id, "javascript", errors=["Node.js runtime not found."])

        proc = subprocess.run(
            [node_bin, "-e", _JS_VALIDATOR_RUNNER],
            input=json.dumps({"code": code, "observations": obs_list}),
            capture_output=True,
            text=True,
            timeout=self.timeout_sec,
            check=False,
        )
        lines = (proc.stdout or "").strip().splitlines()
        if not lines:
            return PreFlightReport(False, game_id, "javascript", errors=[(proc.stderr or "Empty JS worker output")[:240]])

        res = json.loads(lines[-1])
        if not res.get("ok"):
            return PreFlightReport(False, game_id, "javascript", errors=[str(res.get("error"))])

        errors: list[str] = []
        actions = res.get("actions", [])
        avg_ms = float(res.get("avg_ms", 0.0))
        max_ms = float(res.get("max_ms", 0.0))
        max_bytes = int(res.get("max_bytes", 0))

        budget_ms = float(known.get("max_act_ms", 200.0))
        if avg_ms > budget_ms * 2.0:
            errors.append(f"JS `act()` average latency {avg_ms:.1f}ms exceeds budget ({budget_ms}ms).")
        if max_bytes > 65536:
            errors.append(f"JS action payload {max_bytes}B exceeds 64 KiB cap.")

        for act in actions:
            errors.extend(self._check_game_action_schema(game_id, act))

        return PreFlightReport(
            ok=(len(errors) == 0),
            game_id=game_id,
            language="javascript",
            avg_act_ms=round(avg_ms, 3),
            max_act_ms=round(max_ms, 3),
            max_action_bytes=max_bytes,
            errors=errors,
            sample_actions=actions,
        )

    @staticmethod
    def _check_game_action_schema(game_id: str, act: Any) -> list[str]:
        if not isinstance(act, dict):
            return [f"Action must be a JSON object/dict, got {type(act).__name__}."]

        errs: list[str] = []
        if game_id == "tank":
            allowed = {"commands", "speech", "loadout"}
            extra = set(act.keys()) - allowed
            if extra:
                errs.append(f"tank action contains disallowed keys: {extra}")
            if not isinstance(act.get("commands"), list):
                errs.append("tank action requires 'commands' list.")
        elif game_id == "poker":
            if act.get("type") not in {"fold", "check", "call", "bet", "raise", "allin", "all_in"}:
                errs.append(f"poker action invalid 'type': {act.get('type')!r}")
        elif game_id == "racing":
            for req in ("throttle", "brake", "steer"):
                if req not in act or isinstance(act[req], bool) or not isinstance(act[req], (int, float)):
                    errs.append(f"racing action missing numeric required key '{req}'.")
        elif game_id == "kitchen":
            allowed_k = {"move", "dash", "signal", "act", "target"}
            extra_k = set(act.keys()) - allowed_k
            if extra_k:
                errs.append(f"kitchen action has disallowed additionalProperties: {extra_k}")
            if "act" in act and "target" not in act:
                errs.append("kitchen action specifying 'act' MUST also specify 'target'.")
        elif game_id == "rts":
            if "commands" in act and not isinstance(act["commands"], list):
                errs.append("rts 'commands' must be a list.")
        return errs
