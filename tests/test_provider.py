"""Offline tests: a fake MCP bridge, no Hermes install, no palace.

Run with ``python3 -m pytest tests -q`` from the repo root.
"""

import importlib.util
import json
import os
import sys
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_plugin():
    spec = importlib.util.spec_from_file_location("mempalace_mcp_plugin", os.path.join(ROOT, "__init__.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules["mempalace_mcp_plugin"] = module  # dataclass/typing lookups need it registered
    spec.loader.exec_module(module)
    return module


mod = load_plugin()


class FakeBridge:
    """Stands in for ``ctx._plugin_context().call_mcp`` and records every call."""

    def __init__(self, rows=None, fail=False):
        self.calls = []
        self.rows = rows if rows is not None else [
            {"drawer_id": "d1", "text": "vzdump 每日 02:00 跑，保留 7 天。",
             "wing": "pve92", "room": "backup", "source_file": "backup.md", "distance": 0.42},
            {"drawer_id": "d2", "text": "sdb 盘 NCQ 限深 queue_depth=1。",
             "wing": "pve92", "room": "storage", "source_file": "ncq.md", "distance": 0.61},
            {"drawer_id": "d3", "text": "x" * 900, "wing": "pve92", "room": "misc",
             "source_file": "", "distance": 0.7},
        ]
        self.fail = fail

    def __call__(self, server, tool, arguments, timeout=30):
        self.calls.append((server, tool, dict(arguments or {})))
        if self.fail:
            return {"ok": False, "error": "boom"}
        if tool == "mempalace_search":
            return {"ok": True, "result": {"query": arguments.get("query"), "results": self.rows}}
        if tool == "mempalace_checkpoint":
            return {"ok": True, "result": {"success": True, "filed": len(arguments.get("items") or [])}}
        if tool == "mempalace_status":
            return {"ok": True, "result": {"total_drawers": 42}}
        return {"ok": True, "result": {"success": True}}

    def tools(self):
        return [c[1] for c in self.calls]


def provider(bridge, **overrides):
    settings = dict(mod.DEFAULTS)
    settings.update(overrides)
    p = mod.MempalaceMcpProvider(call_mcp=bridge, settings=settings)
    p.initialize("s1", agent_context="primary", platform="telegram")
    return p


def test_identity_and_tools():
    p = provider(FakeBridge())
    assert p.name == "mempalace-mcp"
    assert p.is_available() is True
    assert [s["name"] for s in p.get_tool_schemas()] == [
        "palace_search", "palace_add_drawer", "palace_status", "palace_kg_query"]


def test_no_bridge_is_unavailable():
    p = mod.MempalaceMcpProvider(call_mcp=None, settings=dict(mod.DEFAULTS))
    assert p.is_available() is False
    assert "MCP bridge" in p.unavailable_reason()


def test_empty_prompt_skips_recall():
    bridge = FakeBridge()
    p = provider(bridge)
    assert p.prefetch("   ") == ""
    assert bridge.calls == []


def test_first_turn_recall_and_status():
    bridge = FakeBridge()
    p = provider(bridge)
    block = p.prefetch("vzdump 保留策略")
    assert bridge.tools() == ["mempalace_search"]
    assert block.count("\n- ") == 3
    assert "…" in block  # the 900-char drawer is truncated
    status = p.recall_status()
    assert status is not None and status.count == 3


def test_search_args_carry_wing_and_cutoff():
    bridge = FakeBridge()
    p = provider(bridge, prefetch_wing="pve92", prefetch_max_distance=0.7, prefetch_limit=2)
    p.prefetch("anything")
    args = bridge.calls[0][2]
    assert args["wing"] == "pve92" and args["max_distance"] == 0.7 and args["limit"] == 2


def test_queue_prefetch_is_served_from_cache():
    bridge = FakeBridge()
    p = provider(bridge)
    p.queue_prefetch("wireguard 端口")
    for _ in range(50):
        if "mempalace_search" in bridge.tools():
            break
        time.sleep(0.05)
    time.sleep(0.2)
    before = len(bridge.calls)
    assert p.prefetch("wireguard 端口") != ""
    assert len(bridge.calls) == before  # cache hit, no second round-trip


def test_stale_cache_falls_back_and_is_rate_limited():
    """Regression: a 120 s TTL plus a 'first turn only' gate produced zero recall for a whole session."""
    bridge = FakeBridge()
    p = provider(bridge)
    p.prefetch("warm up")            # first-turn search, sets the rate-limit floor
    p._last_sync.clear()             # pretend a minute has passed
    p._recall_cache["s1"] = (time.monotonic() - 2000, [])  # stale entry
    before = len(bridge.calls)
    assert p.prefetch("proxmox 备份") != ""
    assert len(bridge.calls) == before + 1
    before = len(bridge.calls)
    p.prefetch("proxmox 备份")       # inside the 60 s floor
    assert len(bridge.calls) == before


def test_tool_dispatch_and_errors():
    bridge = FakeBridge()
    p = provider(bridge)
    out = json.loads(p.handle_tool_call("palace_status", {}))
    assert out["ok"] is True and out["result"]["total_drawers"] == 42
    out = json.loads(p.handle_tool_call("palace_add_drawer", {"content": "note"}))
    assert bridge.calls[-1][2]["wing"] == "hermes"
    assert bridge.calls[-1][2]["room"] == "conversations"
    assert "error" in json.loads(p.handle_tool_call("palace_nope", {}))

    broken = provider(FakeBridge(fail=True))
    assert "error" in json.loads(broken.handle_tool_call("palace_status", {}))


def test_write_mode_off_files_nothing():
    bridge = FakeBridge()
    p = provider(bridge)
    p.sync_turn("q", "a")
    p.on_memory_write("add", "memory", "note")
    time.sleep(0.3)
    assert "mempalace_checkpoint" not in bridge.tools()


def test_write_mode_memory_only_mirrors_memory_but_not_turns():
    bridge = FakeBridge()
    p = provider(bridge, write_mode="memory_only")
    p.sync_turn("q", "a")
    p.on_memory_write("add", "user", "用户偏好：非通用端口")
    items = []
    for _ in range(40):
        items = [i for c in bridge.calls if c[1] == "mempalace_checkpoint" for i in (c[2].get("items") or [])]
        if items:
            break
        time.sleep(0.1)
    assert len(items) == 1
    assert items[0]["room"] == "memory-user"


def test_write_mode_turns_files_conversation():
    bridge = FakeBridge()
    p = provider(bridge, write_mode="turns")
    p.sync_turn("user q", "assistant a")
    filed = 0
    for _ in range(40):
        filed = sum(len(c[2].get("items") or []) for c in bridge.calls if c[1] == "mempalace_checkpoint")
        if filed:
            break
        time.sleep(0.1)
    assert filed == 1


def test_legacy_write_enabled_means_turns():
    settings = dict(mod.DEFAULTS)
    settings["write_enabled"] = True
    assert mod._resolve_write_mode(settings) == "turns"
    assert mod._resolve_write_mode({"write_mode": "bogus"}) == "off"


def test_explicit_off_beats_legacy_write_enabled():
    settings = dict(mod.DEFAULTS)
    settings["write_enabled"] = True
    settings["write_mode"] = "off"
    assert mod._resolve_write_mode(settings) == "off"


class FakeCtx:
    """Stands in for the plugin API: ``ctx.get_config(key, default)``."""

    def __init__(self, values):
        self.values = values

    def get_config(self, key, default=None):
        return self.values.get(key, default)


def test_recall_defaults_to_the_write_wing():
    settings = mod.load_settings(FakeCtx({"wing": "pve92"}))
    assert settings["prefetch_wing"] == "pve92"


def test_recall_keeps_an_explicit_prefetch_wing():
    settings = mod.load_settings(FakeCtx({"wing": "pve92", "prefetch_wing": "general"}))
    assert settings["prefetch_wing"] == "general"


def test_mcp_caller_prefers_the_documented_ctx_call_mcp():
    class Direct:
        def call_mcp(self, *args, **kwargs):
            return {"ok": True}

        def _plugin_context(self):  # must not be needed when call_mcp is exposed
            raise AssertionError("private collector field used unnecessarily")

    fn, ctx = mod._resolve_mcp_caller(Direct())
    assert callable(fn)
    assert isinstance(ctx, Direct)


def test_mcp_caller_falls_back_to_the_wrapped_context():
    class Real:
        def call_mcp(self, *args, **kwargs):
            return {"ok": True}

    class Collector:
        def _plugin_context(self):
            return Real()

    fn, ctx = mod._resolve_mcp_caller(Collector())
    assert callable(fn)
    assert isinstance(ctx, Real)


def test_cron_context_is_inert():
    p = mod.MempalaceMcpProvider(call_mcp=FakeBridge(), settings=dict(mod.DEFAULTS))
    p.initialize("cron", agent_context="cron", platform="cron")
    assert p.get_tool_schemas() == []
    assert p.prefetch("anything") == ""
