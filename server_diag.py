# Server health diagnostics. Quiet unless something is wrong; all output goes to comfyui.log.
#   [loop-diag]  event loop stalled > STALL_S: stacks of every thread (who blocked it)
#   [gc-diag]    full (gen2) gc.collect slower than GC_WARN_S: growing count of tracked objects = leak
#   [mem-diag]   every MEM_EVERY_PROMPTS prompts: process RAM + VRAM, to spot large-buffer leaks
#                that do not slow gc (tensors, pinned memory, native allocations)
# On demand:
#   GET /slowargo_api/gc_census                    tracked objects by type + delta vs previous call
#   GET /slowargo_api/gc_referrers?type=mod.Qual   who holds a few instances of that type
import gc
import logging
import sys
import threading
import time
import traceback
from collections import Counter

import psutil
import torch
from aiohttp import web
from server import PromptServer

STALL_S = 0.8
GC_WARN_S = 0.2
MEM_EVERY_PROMPTS = 50

_last_tick = time.perf_counter()
_gc_t0 = 0.0
_last_gc_s = 0.0


def _tick():
    global _last_tick
    _last_tick = time.perf_counter()


def _dump_stacks(lag):
    names = {t.ident: t.name for t in threading.enumerate()}
    out = [f"[loop-diag] event loop stalled {lag:.2f}s; thread stacks:"]
    for ident, frame in sys._current_frames().items():
        if ident == threading.get_ident():
            continue
        out.append(f"--- thread {names.get(ident, ident)}")
        out.extend(f"    {fs.filename}:{fs.lineno} {fs.name} | {(fs.line or '')[:100]}"
                   for fs in traceback.extract_stack(frame)[-12:])
    logging.info("\n".join(out))


def _log_memory(prompts):
    proc = psutil.Process()
    mi = proc.memory_info()
    line = (f"[mem-diag] prompt {prompts} started: RSS {mi.rss / 2**20:.0f}MB,"
            f" private {getattr(mi, 'private', mi.vms) / 2**20:.0f}MB")
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        line += (f", VRAM used {(total - free) / 2**20:.0f}MB"
                 f" (torch allocated {torch.cuda.memory_allocated() / 2**20:.0f}MB"
                 f" / reserved {torch.cuda.memory_reserved() / 2**20:.0f}MB)")
    line += f", last full gc {_last_gc_s:.2f}s"
    logging.info(line)


def _watchdog(server):
    dumped_for = None
    last_wake = time.perf_counter()
    last_prompt = None
    prompts = 0
    while True:
        time.sleep(0.05)
        now = time.perf_counter()
        starved = now - last_wake - 0.05
        last_wake = now
        try:
            server.loop.call_soon_threadsafe(_tick)
        except RuntimeError:  # loop closed: shutting down
            return
        try:
            lag = now - _last_tick
            if starved > 0.5:
                # Something held the GIL (e.g. a full gc.collect) and this thread could not run either:
                # stacks taken now would show where threads are after the stall, not what caused it.
                logging.info("[loop-diag] watchdog thread starved %.2fs (GIL held); full gc last took %.2fs",
                             starved, _last_gc_s)
                dumped_for = _last_tick
            elif lag > STALL_S and dumped_for != _last_tick:
                dumped_for = _last_tick
                _dump_stacks(lag)

            # main.py sets last_prompt_id when a prompt starts; prompts < 50ms apart count once.
            pid = getattr(server, "last_prompt_id", None)
            if pid is not None and pid != last_prompt:
                last_prompt = pid
                prompts += 1
                if prompts == 1 or prompts % MEM_EVERY_PROMPTS == 0:
                    _log_memory(prompts)
        except Exception:
            logging.exception("[loop-diag] watchdog iteration failed")


def _gc_cb(phase, info):
    global _gc_t0, _last_gc_s
    if info.get("generation") != 2:
        return
    if phase == "start":
        _gc_t0 = time.perf_counter()
        return
    _last_gc_s = time.perf_counter() - _gc_t0
    if _last_gc_s > GC_WARN_S:
        logging.info("[gc-diag] full gc %.3fs (collected %s); if this keeps growing, diff GET /slowargo_api/gc_census",
                     _last_gc_s, info.get("collected"))


# Hot reload re-imports this module: keep the first watchdog + gc hook (they share that copy's globals).
if not any(t.name == "server-diag" for t in threading.enumerate()):
    gc.callbacks.append(_gc_cb)
    threading.Thread(target=_watchdog, args=(PromptServer.instance,), name="server-diag", daemon=True).start()

_prev_census = None


def _type_name(o):
    t = type(o)
    return f"{t.__module__}.{t.__qualname__}"


@PromptServer.instance.routes.get("/slowargo_api/gc_census")
async def gc_census(request):
    global _prev_census
    t0 = time.perf_counter()
    objs = gc.get_objects()
    c = Counter(_type_name(o) for o in objs)
    total = len(objs)
    del objs
    lines = [f"[gc-census] tracked={total} ({time.perf_counter() - t0:.2f}s)"]
    lines += [f"  {n:>9} {k}" for k, n in c.most_common(25)]
    if _prev_census:
        pc, ptotal = _prev_census
        diff = Counter(c)
        diff.subtract(pc)
        lines.append(f"[gc-census] delta tracked={total - ptotal:+d}; top growth:")
        lines += [f"  {n:>+9} {k}" for k, n in diff.most_common(25) if n > 0]
    _prev_census = (c, total)
    logging.info("\n".join(lines))
    return web.Response(text="\n".join(lines))


@PromptServer.instance.routes.get("/slowargo_api/gc_referrers")
async def gc_referrers(request):
    tn = request.query.get("type", "")
    samples = [o for o in gc.get_objects() if _type_name(o) == tn][-3:]
    out = [f"[gc-referrers] {tn}: {len(samples)} samples"]
    for s in samples:
        referrers = [r for r in gc.get_referrers(s) if r is not samples][:6]
        for r in referrers:
            # No repr(): a referrer can be the history dict, the whole cache or a CUDA tensor.
            desc = _type_name(r)
            if isinstance(r, dict):
                desc += f" len={len(r)} keys={[str(k)[:40] for k in list(r)[:8]]}"
            elif isinstance(r, (list, tuple, set, frozenset)):
                desc += f" len={len(r)} item types={sorted({_type_name(i) for i in list(r)[:20]})}"
            out.append(f"  <- {desc}")
        del referrers
        out.append("  --")
    del samples
    logging.info("\n".join(out))
    return web.Response(text="\n".join(out))
