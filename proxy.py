#!/usr/bin/env python3
"""GPU-coordinator proxy: free VRAM cooperatively across LMStudio and Ollama.

Both runtimes load models into the same physical GPU but neither knows about
the other. Without coordination, a request to runtime A while runtime B's
model still occupies VRAM either OOMs or silently falls back to CPU and
times out. This proxy fronts BOTH runtimes on separate ports and serializes
their model loads through a single asyncio lock.

It listens on:
    :1235   →  LMStudio  (forwards to LMSTUDIO_UPSTREAM, default :1234)
    :11435  →  Ollama    (forwards to OLLAMA_UPSTREAM,   default :11434)

Coordinated endpoints (anything that triggers a model load):
    POST /v1/chat/completions     (both runtimes; OpenAI-compatible)
    POST /api/chat                (Ollama native — what OpenClaw uses)
    POST /api/generate            (Ollama native)
    POST /api/embed,/api/embeddings (Ollama native)
Other paths pass through unchanged.

Environment variables (human-readable):
    LMSTUDIO_UPSTREAM             URL of real LMStudio (default :1234)
    OLLAMA_UPSTREAM               URL of real Ollama   (default :11434)
    LMSTUDIO_PROXY_LISTEN_PORT    proxy port for LMStudio (default 1235)
    OLLAMA_PROXY_LISTEN_PORT      proxy port for Ollama   (default 11435)
    GPU_AUTO_FREE_ENABLED         master switch (default 1). When 0 the proxy
                                  becomes a pure pass-through.
    GPU_FREE_STRATEGY             "spare-target" (default) or "wipe-all".
                                  spare-target keeps the requested model warm
                                  and only unloads OTHER models across both
                                  runtimes. wipe-all unloads everything
                                  including the target — JIT reloads it cold
                                  (+5–15s/request, recovers from stuck VRAM).
    GPU_WIPE_ALL_ALLOWED          safety gate for wipe-all (default 0). If
                                  strategy=wipe-all is requested but this
                                  flag is off, the proxy silently downgrades
                                  to spare-target and warns at startup.
    GPU_FREE_SETTLE_MS            pause after eviction before forwarding
                                  (default 800). Lets the GPU driver actually
                                  reclaim VRAM before the next load.
    REQUEST_TIMEOUT_SECONDS       upstream request timeout (default 600).
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Iterable

from aiohttp import ClientSession, ClientTimeout, web

# ── Configuration ──────────────────────────────────────────────────────────


def _truthy(v: str) -> bool:
    return v.strip().lower() in {"1", "true", "yes", "on"}


LMSTUDIO_UPSTREAM = os.environ.get(
    "LMSTUDIO_UPSTREAM", "http://127.0.0.1:1234"
).rstrip("/")
OLLAMA_UPSTREAM = os.environ.get(
    "OLLAMA_UPSTREAM", "http://127.0.0.1:11434"
).rstrip("/")
LMSTUDIO_PROXY_LISTEN_PORT = int(
    os.environ.get("LMSTUDIO_PROXY_LISTEN_PORT", "1235")
)
OLLAMA_PROXY_LISTEN_PORT = int(
    os.environ.get("OLLAMA_PROXY_LISTEN_PORT", "11435")
)
GPU_FREE_SETTLE_MS = int(os.environ.get("GPU_FREE_SETTLE_MS", "800"))
REQUEST_TIMEOUT_SECONDS = int(os.environ.get("REQUEST_TIMEOUT_SECONDS", "600"))

# Master switch — when off, the proxy is a pure pass-through (no eviction).
GPU_AUTO_FREE_ENABLED = _truthy(os.environ.get("GPU_AUTO_FREE_ENABLED", "1"))

# wipe-all is heavy and can mask real bugs by papering over them, so it's
# gated by an explicit opt-in flag. Default OFF.
GPU_WIPE_ALL_ALLOWED = _truthy(os.environ.get("GPU_WIPE_ALL_ALLOWED", "0"))

_requested_strategy = (
    os.environ.get("GPU_FREE_STRATEGY", "spare-target").strip().lower()
)
if _requested_strategy not in {"spare-target", "wipe-all"}:
    _requested_strategy = "spare-target"
if _requested_strategy == "wipe-all" and not GPU_WIPE_ALL_ALLOWED:
    GPU_FREE_STRATEGY = "spare-target"
    _wipe_all_downgraded = True
else:
    GPU_FREE_STRATEGY = _requested_strategy
    _wipe_all_downgraded = False


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger("gpu-coord")

# Single global lock — only one model swap at a time across BOTH runtimes.
_vram_lock = asyncio.Lock()


# ── Helpers ────────────────────────────────────────────────────────────────


def _drop_hop_headers(headers: Iterable[tuple[str, str]]) -> dict[str, str]:
    drop = {
        "host",
        "content-length",
        "transfer-encoding",
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "upgrade",
    }
    return {k: v for k, v in headers if k.lower() not in drop}


# ── LMStudio runtime ───────────────────────────────────────────────────────


def _strip_lmstudio_prefix(model: str) -> str:
    return model[len("lmstudio/") :] if model.startswith("lmstudio/") else model


async def list_loaded_in_lmstudio(session: ClientSession) -> list[str]:
    try:
        async with session.get(f"{LMSTUDIO_UPSTREAM}/api/v0/models") as r:
            data = await r.json()
    except Exception as e:
        log.warning(f"list_loaded_in_lmstudio failed: {e}")
        return []
    out: list[str] = []
    for m in data.get("data", []):
        if (m.get("state") or "") == "loaded":
            mid = m.get("id") or ""
            if mid:
                out.append(mid)
    return out


async def unload_from_lmstudio(session: ClientSession, model_id: str) -> None:
    log.info(f"lmstudio unload {model_id}")
    try:
        async with session.post(
            f"{LMSTUDIO_UPSTREAM}/api/v0/models/{model_id}/unload",
            json={},
            timeout=ClientTimeout(total=30),
        ) as r:
            if r.status >= 400:
                log.warning(
                    f"lmstudio unload {model_id}: HTTP {r.status} "
                    f"{(await r.text())[:200]}"
                )
    except Exception as e:
        log.warning(f"lmstudio unload {model_id} raised: {e}")


async def unload_all_from_lmstudio(session: ClientSession) -> int:
    loaded = await list_loaded_in_lmstudio(session)
    for m in loaded:
        await unload_from_lmstudio(session, m)
    return len(loaded)


# ── Ollama runtime ─────────────────────────────────────────────────────────


async def list_loaded_in_ollama(session: ClientSession) -> list[str]:
    try:
        async with session.get(f"{OLLAMA_UPSTREAM}/api/ps") as r:
            data = await r.json()
    except Exception as e:
        log.warning(f"list_loaded_in_ollama failed: {e}")
        return []
    return [m["name"] for m in data.get("models", []) if m.get("name")]


async def unload_from_ollama(session: ClientSession, model_name: str) -> None:
    """Ollama unload via empty generate with keep_alive=0."""
    log.info(f"ollama unload {model_name}")
    try:
        async with session.post(
            f"{OLLAMA_UPSTREAM}/api/generate",
            json={"model": model_name, "prompt": "", "keep_alive": 0},
            timeout=ClientTimeout(total=30),
        ) as r:
            if r.status >= 400:
                log.warning(
                    f"ollama unload {model_name}: HTTP {r.status} "
                    f"{(await r.text())[:200]}"
                )
    except Exception as e:
        log.warning(f"ollama unload {model_name} raised: {e}")


async def unload_all_from_ollama(session: ClientSession) -> int:
    loaded = await list_loaded_in_ollama(session)
    for m in loaded:
        await unload_from_ollama(session, m)
    return len(loaded)


# ── Coordinated swap ───────────────────────────────────────────────────────


async def free_gpu_for_lmstudio(session: ClientSession, target: str) -> None:
    """Make room for an LMStudio target. Behavior depends on GPU_FREE_STRATEGY."""
    if not GPU_AUTO_FREE_ENABLED:
        return
    async with _vram_lock:
        ollama_evicted = await unload_all_from_ollama(session)
        if GPU_FREE_STRATEGY == "wipe-all":
            lmstudio_evicted = await unload_all_from_lmstudio(session)
            log.info(
                f"free→lmstudio[wipe-all]: ollama={ollama_evicted} "
                f"lmstudio={lmstudio_evicted}"
            )
        else:  # spare-target
            loaded = await list_loaded_in_lmstudio(session)
            others = [m for m in loaded if m != target]
            for m in others:
                await unload_from_lmstudio(session, m)
            if ollama_evicted or others:
                log.info(
                    f"free→lmstudio[spare-target]: ollama={ollama_evicted} "
                    f"lmstudio-others={len(others)}"
                )
        if GPU_FREE_SETTLE_MS > 0 and (
            ollama_evicted or GPU_FREE_STRATEGY == "wipe-all"
        ):
            await asyncio.sleep(GPU_FREE_SETTLE_MS / 1000.0)


async def free_gpu_for_ollama(session: ClientSession, target: str) -> None:
    """Make room for an Ollama target. Behavior depends on GPU_FREE_STRATEGY."""
    if not GPU_AUTO_FREE_ENABLED:
        return
    async with _vram_lock:
        lmstudio_evicted = await unload_all_from_lmstudio(session)
        if GPU_FREE_STRATEGY == "wipe-all":
            ollama_evicted = await unload_all_from_ollama(session)
            log.info(
                f"free→ollama[wipe-all]: lmstudio={lmstudio_evicted} "
                f"ollama={ollama_evicted}"
            )
        else:  # spare-target
            loaded = await list_loaded_in_ollama(session)
            others = [m for m in loaded if m != target]
            for m in others:
                await unload_from_ollama(session, m)
            if lmstudio_evicted or others:
                log.info(
                    f"free→ollama[spare-target]: lmstudio={lmstudio_evicted} "
                    f"ollama-others={len(others)}"
                )
        if GPU_FREE_SETTLE_MS > 0 and (
            lmstudio_evicted or GPU_FREE_STRATEGY == "wipe-all"
        ):
            await asyncio.sleep(GPU_FREE_SETTLE_MS / 1000.0)


# ── Request handlers ───────────────────────────────────────────────────────


async def _stream_forward(
    request: web.Request,
    session: ClientSession,
    url: str,
    body: dict,
    headers: dict,
) -> web.StreamResponse:
    async with session.post(url, json=body, headers=headers) as up:
        response = web.StreamResponse(
            status=up.status, headers=_drop_hop_headers(up.headers.items())
        )
        await response.prepare(request)
        async for chunk in up.content.iter_chunked(8192):
            await response.write(chunk)
        await response.write_eof()
        return response


async def lmstudio_chat(request: web.Request) -> web.StreamResponse:
    body = await request.json()
    raw_model = body.get("model")
    if not raw_model:
        raise web.HTTPBadRequest(reason="missing 'model' field")
    target = _strip_lmstudio_prefix(raw_model)
    if target != raw_model:
        body["model"] = target
    log.info(f"LMS chat → {target} (stream={body.get('stream', False)})")

    timeout = ClientTimeout(total=REQUEST_TIMEOUT_SECONDS)
    async with ClientSession(timeout=timeout) as session:
        await free_gpu_for_lmstudio(session, target)
        url = f"{LMSTUDIO_UPSTREAM}/v1/chat/completions"
        headers = _drop_hop_headers(request.headers.items())
        return await _stream_forward(request, session, url, body, headers)


async def _ollama_handle(
    request: web.Request, upstream_path: str
) -> web.StreamResponse:
    """Generic Ollama handler: coordinate then forward to upstream_path."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    target = body.get("model")
    if not target:
        raise web.HTTPBadRequest(reason="missing 'model' field")
    log.info(
        f"OLM {upstream_path} → {target} (stream={body.get('stream', False)})"
    )

    timeout = ClientTimeout(total=REQUEST_TIMEOUT_SECONDS)
    async with ClientSession(timeout=timeout) as session:
        await free_gpu_for_ollama(session, target)
        url = f"{OLLAMA_UPSTREAM}{upstream_path}"
        headers = _drop_hop_headers(request.headers.items())
        return await _stream_forward(request, session, url, body, headers)


async def ollama_chat_v1(request: web.Request) -> web.StreamResponse:
    """OpenAI-compatible /v1/chat/completions on the Ollama proxy."""
    return await _ollama_handle(request, "/v1/chat/completions")


async def ollama_chat_native(request: web.Request) -> web.StreamResponse:
    """Native Ollama /api/chat — the path OpenClaw actually uses."""
    return await _ollama_handle(request, "/api/chat")


async def ollama_generate_native(request: web.Request) -> web.StreamResponse:
    return await _ollama_handle(request, "/api/generate")


async def ollama_embed_native(request: web.Request) -> web.StreamResponse:
    return await _ollama_handle(request, request.path)


def _make_passthrough(upstream: str):
    async def handler(request: web.Request) -> web.Response:
        body = await request.read()
        headers = _drop_hop_headers(request.headers.items())
        url = f"{upstream}{request.path_qs}"
        timeout = ClientTimeout(total=REQUEST_TIMEOUT_SECONDS)
        async with ClientSession(timeout=timeout) as session:
            async with session.request(
                request.method, url, data=body, headers=headers
            ) as r:
                data = await r.read()
                return web.Response(
                    status=r.status,
                    body=data,
                    headers=_drop_hop_headers(r.headers.items()),
                )

    return handler


async def healthz(_: web.Request) -> web.Response:
    return web.json_response(
        {
            "ok": True,
            "lmstudio_upstream": LMSTUDIO_UPSTREAM,
            "ollama_upstream": OLLAMA_UPSTREAM,
            "auto_free_enabled": GPU_AUTO_FREE_ENABLED,
            "free_strategy": GPU_FREE_STRATEGY,
            "wipe_all_allowed": GPU_WIPE_ALL_ALLOWED,
            "free_settle_ms": GPU_FREE_SETTLE_MS,
        }
    )


def make_lmstudio_app() -> web.Application:
    app = web.Application(client_max_size=1024 * 1024 * 64)
    app.router.add_get("/healthz", healthz)
    app.router.add_post("/v1/chat/completions", lmstudio_chat)
    app.router.add_route("*", "/{path:.*}", _make_passthrough(LMSTUDIO_UPSTREAM))
    return app


def make_ollama_app() -> web.Application:
    app = web.Application(client_max_size=1024 * 1024 * 64)
    app.router.add_get("/healthz", healthz)
    # Coordinated routes — anything that triggers a model load goes through swap.
    app.router.add_post("/v1/chat/completions", ollama_chat_v1)
    app.router.add_post("/api/chat", ollama_chat_native)
    app.router.add_post("/api/generate", ollama_generate_native)
    app.router.add_post("/api/embed", ollama_embed_native)
    app.router.add_post("/api/embeddings", ollama_embed_native)
    # Everything else (models list, /api/tags, /api/ps, /api/show) pass through.
    app.router.add_route("*", "/{path:.*}", _make_passthrough(OLLAMA_UPSTREAM))
    return app


async def main() -> None:
    if _wipe_all_downgraded:
        log.warning(
            "GPU_FREE_STRATEGY=wipe-all was requested but "
            "GPU_WIPE_ALL_ALLOWED is off; downgrading to spare-target. "
            "Set GPU_WIPE_ALL_ALLOWED=1 to enable."
        )
    log.info(
        f"GPU-coord ready: LMStudio :{LMSTUDIO_PROXY_LISTEN_PORT} → "
        f"{LMSTUDIO_UPSTREAM} | Ollama :{OLLAMA_PROXY_LISTEN_PORT} → "
        f"{OLLAMA_UPSTREAM} | auto_free={GPU_AUTO_FREE_ENABLED} "
        f"strategy={GPU_FREE_STRATEGY} wipe_all_allowed={GPU_WIPE_ALL_ALLOWED} "
        f"settle={GPU_FREE_SETTLE_MS}ms"
    )

    lms_runner = web.AppRunner(make_lmstudio_app(), access_log=None)
    await lms_runner.setup()
    await web.TCPSite(
        lms_runner, "0.0.0.0", LMSTUDIO_PROXY_LISTEN_PORT
    ).start()

    ol_runner = web.AppRunner(make_ollama_app(), access_log=None)
    await ol_runner.setup()
    await web.TCPSite(ol_runner, "0.0.0.0", OLLAMA_PROXY_LISTEN_PORT).start()

    log.info("listeners up — accepting requests")
    await asyncio.Event().wait()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
