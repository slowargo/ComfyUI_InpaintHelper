# Pay the post-sleep VRAM restore at wake time instead of on the next run.
# Windows evicts all of ComfyUI's VRAM on S3 sleep; the first GPU op after resume makes WDDM page the
# whole context (~12GB) back in, freezing the whole screen for 1-10s. Measured 2026-11-24: same-model
# run 3h after wake stalled 9.5s before KSampler load; switch run stalled 10.5s in clean_unused.
# A gap in this thread's sleep loop > RESUME_GAP_S means the machine slept (perf_counter counts sleep on Windows).
# Then one tiny kernel on a private stream triggers the restore while the user is still at the lock screen.
# Kill switch: create ComfyUI/user/wake_warmup.disable
import logging
import os
import threading
import time

import torch
import comfy.model_management
import folder_paths
from server import PromptServer

RESUME_GAP_S = 60
SETTLE_S = 5


def _warmup(t, stream):
    if os.path.exists(os.path.join(folder_paths.get_user_directory(), "wake_warmup.disable")):
        logging.info("[wake-warmup] skipped: user/wake_warmup.disable exists")
        return
    if PromptServer.instance.prompt_queue.get_tasks_remaining():
        logging.info("[wake-warmup] skipped: a prompt is queued or running and will pay the restore")
        return
    t0 = time.perf_counter()
    with torch.cuda.stream(stream):
        t.add_(1)
    stream.synchronize()
    logging.info("[wake-warmup] GPU touch after resume took %.2fs", time.perf_counter() - t0)


def _loop(t, stream):
    last = time.perf_counter()
    while True:
        time.sleep(1)
        now = time.perf_counter()
        gap = now - last - 1
        last = now
        if gap < RESUME_GAP_S:
            continue
        time.sleep(SETTLE_S)
        try:
            _warmup(t, stream)
        except Exception:
            logging.exception("[wake-warmup] GPU touch failed")
        last = time.perf_counter()


_device = comfy.model_management.get_torch_device()
# Hot reload re-imports this module: one warmup thread per process.
if os.name == "nt" and _device.type == "cuda" and not any(t.name == "wake-warmup" for t in threading.enumerate()):
    # Allocated once at startup so the resume path only launches a kernel.
    _t = torch.zeros(1, device=_device)
    _stream = torch.cuda.Stream(device=_device)
    threading.Thread(target=_loop, args=(_t, _stream), name="wake-warmup", daemon=True).start()
