# mempalace-mcp — MemPalace as a Hermes memory provider, over MCP

> Repository: `hermes-mempalace` · plugin / provider id: **`mempalace-mcp`**
> (the id is what `memory.provider` and `plugins.entries.*` use, so it never changes with the repo name)

A lightweight [Hermes Agent](https://hermes-agent.nousresearch.com/docs) memory provider that recalls from
and writes to a **MemPalace** server over **MCP** — HTTP or stdio — instead of importing `mempalace` as a
Python module.

MemPalace ships its own in-process provider (`mempalace/integrations/hermes`, since 3.10). That one is fine
when Hermes and the palace live on the same box. This plugin exists for the other case: **the palace runs
somewhere else** (a container on a NAS, a shared brain, another host), so the only contract between the two
is MCP.

```
Hermes agent ──(MemoryProvider ABC)── mempalace-mcp ──(ctx.call_mcp)── mempalace MCP server
```

---

## Install

```bash
hermes plugins install <owner>/<repo>          # e.g. hermes plugins install freedom-kode/hermes-mempalace
```

`owner/repo` shorthand resolves to **github.com**. For a self-hosted Gitea / GitLab / Forgejo, pass the
full clone URL instead — the shorthand has no host component:

```bash
hermes plugins install https://git.example.lan/<owner>/hermes-mempalace.git
# private server? give git credentials the way that server wants them (token in URL, ssh key, or a
# credential helper); `hermes plugins install` shells out to plain `git clone`.
```

Then point it at your palace:

```bash
# 1. register the mempalace MCP server (prompts for the Bearer token, stores it in ~/.hermes/.env)
hermes mcp add mempalace --url http://palace-host:8765/mcp --auth header

# 2. grant the provider permission to call that server (default is deny-all)
hermes config set plugins.entries.mempalace-mcp.mcp_allowlist '["mempalace"]'

# 3. make it the active memory backend (one external provider at a time)
hermes config set memory.provider mempalace-mcp

# 4. restart so the provider module and settings load
hermes gateway restart
```

Verify:

```bash
hermes memory status      # provider: mempalace-mcp, status available
hermes mcp list           # mempalace, N tools, enabled
```

MemPalace side (its own container) needs a reachable MCP endpoint:

```yaml
# mempalace docker-compose service, abbreviated
command: [serve, --host, "0.0.0.0", --port, "8765"]
environment:
  MEMPALACE_MCP_HTTP_TOKEN: <bearer token>      # the same one you pasted into `hermes mcp add`
  MEMPALACE_PALACE_PATH: /data/palace
```

`GET /healthz` answers without a token, so it works as a reachability probe.

---

## Settings

All under `plugins.entries.mempalace-mcp.settings` (`hermes config set plugins.entries.mempalace-mcp.settings.<key> <value>`).
Env overrides exist for the essentials: `MEMPALACE_MCP_SERVER`, `MEMPALACE_MCP_WING`, `MEMPALACE_MCP_ROOM`,
`MEMPALACE_MCP_WRITE`, `MEMPALACE_MCP_WRITE_MODE`.

| Key | Default | Meaning |
|---|---|---|
| `server` | `mempalace` | MCP server name as registered with `hermes mcp add` |
| `wing` | `hermes` | wing Hermes writes into |
| `room` | `conversations` | room for conversation writes (`turns` mode) |
| `prefetch_limit` | `3` | drawers injected per turn |
| `prefetch_max_distance` | `0.0` | cosine cutoff, `0` = off (lower = stricter) |
| `prefetch_wing` | same as `wing` | restrict recall to one wing; unset means "follow `wing`" (see **Wing coherence** below) |
| `first_turn_sync` | `true` | allow a bounded synchronous search when no cached recall exists |
| `first_turn_timeout` | `2.5` | seconds for that synchronous search |
| `queue_prefetch_timeout` | `15` | seconds for the background search |
| `tool_timeout` | `60` | seconds for tool calls (`palace_search` etc.) |
| `write_mode` | `off` | `off` \| `memory_only` \| `turns` |
| `write_max_chars` | `4000` | truncation for filed content |

### `write_mode`

| Mode | Behaviour |
|---|---|
| `off` | read-only. Hermes files nothing; use the `palace_add_drawer` tool when a conclusion is worth keeping. |
| `memory_only` | mirrors built-in `MEMORY.md` / `USER.md` edits as drawers (`room: memory-memory` / `memory-user`). **No per-turn conversation.** |
| `turns` | also files every completed turn through `mempalace_checkpoint` (server-side dedup) on a writer thread. |

Start with `memory_only`. A palace is usually shared with other agents, and per-turn conversation filing
dilutes recall: distance calibration done on distilled facts stops holding once raw transcripts land in the
same collection. `write_enabled: true` (the old boolean) is still accepted and means `turns`.

---

## How recall works (and why it is shaped this way)

One `mempalace_search` round-trip costs **~600–800 ms** on a CPU-embedding palace, which is far too slow to
run on the main thread of every turn. So:

1. `queue_prefetch()` searches **in the background** after a turn (thread spawned through Hermes'
   `spawn_context_thread`, so it inherits the profile's contextvars).
2. `prefetch()` on the next turn serves that result from cache — measured **0.2 ms**.
3. Cache TTL is **900 s**, because chat turns are minutes apart. When the cache is stale or missing, a
   **bounded synchronous search** runs (default 2.5 s) at most once per 60 s per session.

Point 3 is not hypothetical: an earlier build used a 120 s TTL and gated the sync search on "first turn
only", which silently produced **zero recall for an entire session** — every turn after the cache expired
returned `""`, with nothing in the logs. If you change this code, keep the fallback.

The first turn of a session pays one synchronous search (~700 ms); every other turn is free.

### Recall quality / `prefetch_max_distance`

Semantic distances are absolute, so a cutoff must be measured against *your* palace, not guessed. On the
palace this was built against (mixed Chinese/English ops notes), 5 representative queries gave:

| cutoff | top-3 relevant |
|---|---|
| `0.65` | 10/11 — **drops the best hit** on one query (0.66/0.68 vs cutoff) |
| `0.70` | **15/15** |
| `0.75` | 13/15 — lets one off-topic drawer in |

Recommendation: start at `0.70` with `prefetch_wing` set, and re-measure if you add a wing.

### Wing coherence (the trap)

`wing` (writes) and `prefetch_wing` (recall) must point at the same wing, or Hermes writes drawers it can
never recall. Both default to `hermes`; if you filter recall to a project wing, move writes there too.

---

## Tools exposed to the model

Only four, deliberately — the server has dozens and tool-surface bloat costs prompt tokens on every turn:

| Tool | Maps to |
|---|---|
| `palace_search` | `mempalace_search` |
| `palace_add_drawer` | `mempalace_add_drawer` (defaults `wing`/`room` from settings) |
| `palace_status` | `mempalace_status` |
| `palace_kg_query` | `mempalace_kg_query` |

Everything else stays reachable by registering the server directly (`hermes mcp add ...`) if you want it.

---

## Security notes

- **Requires in-process plugin isolation** (`plugins.isolation: in_process`, the default). The plugin host
  (`plugins.isolation: host`) exposes no `call_mcp` to plugins, so under it the provider loads but stays
  inert — it logs one warning at startup and `unavailable_reason()` says the same.

- **The provider never opens its own MCP connection.** It calls `ctx.call_mcp`, the gateway's native MCP
  client — same trust gates, circuit breaker and reconnect logic — and it is **default-deny** until the
  server is named in `plugins.entries.mempalace-mcp.mcp_allowlist`.
- A memory provider's registration context forwards only `register_*` calls, so `ctx.call_mcp` is tried
  first and, when it is absent, taken from the `PluginContext` that context wraps
  (`_resolve_mcp_caller`). Both routes reach the same gated client; a build that exposes `call_mcp` on
  the collector needs no change here.
- The Bearer token lives in `~/.hermes/.env` as `MCP_MEMPALACE_API_KEY`; `config.yaml` only stores the
  `Authorization: Bearer ${MCP_MEMPALACE_API_KEY}` template.
- Cron / `flush` contexts are inert: no recall, no writes (`agent_context in {"cron","flush"}`).

---

## Verifying it actually works

Config that *looks* right proves nothing — these two checks do:

**Recall.** Ask something that should hit the palace, then confirm the context really was injected:

```bash
python3 - <<'PY'
import sqlite3
c = sqlite3.connect("file:$HOME/.hermes/state.db?mode=ro", uri=True)
api = c.execute("select api_content from messages where role='user' order by id desc limit 1").fetchone()[0] or ""
print("memory-context injected:", "<memory-context>" in api)
PY
```

**Writes.** In `memory_only`, edit any built-in memory entry (even a wording tweak), wait a second, then:

```
palace_search("the text you just wrote")
```

A drawer under `wing=<your wing>` / `room=memory-memory` means the mode is live in the running gateway.

## Operational gotchas

- **A plugin code change needs a gateway restart.** `hermes plugins enable` reloads registrations, not a
  running agent's already-imported module.
- **`SOUL.md` / settings changes do not reach an existing session by themselves** — its system prompt is
  frozen for prompt-cache stability. Use `hermes sessions refresh-prompts [--session <id>]`.
- **The provider's system-prompt blurb is frozen too.** After changing `wing`, the text may still name the
  old wing while writes correctly use the new one — trust the drawer's wing, and refresh the prompt if the
  wording matters.
- **Duplicate deliveries.** A gateway retry can run the same turn twice concurrently; if a file changes
  under you, check `gateway.log` for `Transient agent failure` / `Skipping duplicate user turn` before
  blaming anything else.

---

## Tests

```bash
python3 -m pytest tests -q
```

The suite is offline: it injects a fake MCP bridge, so no Hermes install and no palace are needed. It covers
formatting, cache-then-fallback recall, the 60 s rate limit, tool dispatch, `write_mode` gates and the
cron-context rule. `__init__.py` falls back to a stub `MemoryProvider` when Hermes is absent, which is what
lets the tests import the module standalone.

## License

MIT — see [LICENSE](LICENSE).
