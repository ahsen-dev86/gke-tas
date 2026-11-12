"""Member A, week 2: the hard timing gate. Times captioning and fine-tuning on a small subset with the
real settings (both GPUs), extrapolates to one full generation, and prints the decision."""
import time

from gke import ledger
from gke.caption import loop as L
from gke.config import _wrap
from gke.data.gen0 import load_meta
from gke.log import log
from gke.text import concepts as C


def run_timing(cfg, store, child, n_images, n_steps):
    name = f"_timing_{time.strftime('%Y%m%d_%H%M%S')}"  # fresh name: nothing cached, so we time real work
    c = dict(cfg)
    c["caption"] = dict(cfg.caption, loop_name=name, image_subset=n_images)
    c = _wrap(c)
    sets = ["--set", f"caption.loop_name={name}", "--set", f"caption.image_subset={n_images}"]
    child = child + sets
    n_train = len(load_meta(store, "train"))
    anc = C.load(store, "anchors")
    anch_share = float((anc["prefix"] != "").mean())

    t = time.time()
    L.run_caption_pass(c, store, name, 0, "base", child)  # pretrained model, same size and speed
    cap_s = (time.time() - t) / n_images
    t = time.time()
    L.run_finetune(c, store, name, 0, child, max_steps=n_steps)
    ft = c.caption.finetune
    # the subset may hold fewer steps than asked for (2,000 images = 31 steps on 2 GPUs): divide by steps run
    steps_run = min(n_steps, max(1, n_images // (int(ft.batch_size) * int(ft.grad_accum) * max(1, _gpus()))))
    step_s = (time.time() - t) / steps_run
    imgs_ft = int(ft.subset or n_train)
    steps_full = imgs_ft // (int(ft.batch_size) * int(ft.grad_accum) * max(1, _gpus()))
    plain_h = cap_s * n_train / 3600
    anch_h = plain_h * anch_share * 1.15  # prefix grouping makes batches a little smaller
    ft_h = step_s * steps_full / 3600
    gen_h = plain_h + anch_h + ft_h
    if gen_h <= 4.5:
        decision = "run the plan as written"
    elif gen_h <= 7:
        decision = "set caption.finetune.subset=100000 (fine-tune the captioner on a fixed 100k subset)"
    else:
        decision = "set caption.finetune.subset=100000 AND cut the main set to 150,000 images (data.n_train)"
    m = {"caption_s_per_image": cap_s, "finetune_s_per_step": step_s, "plain_pass_h": plain_h,
         "anchored_pass_h": anch_h, "finetune_h": ft_h, "generation_h": gen_h, "anchor_share": anch_share,
         "decision": decision}
    ledger.record(store, cfg, f"timing__{time.strftime('%Y%m%d_%H%M')}", "timing", m)
    log(f"[a-timing] one generation ~ {gen_h:.2f} h (plain {plain_h:.2f} + anchored {anch_h:.2f} + "
        f"fine-tune {ft_h:.2f}). Decision: {decision}")
    log("[a-timing] note: the first call includes model download and warm-up; if the gate is close, run it again.")


def _gpus():
    from gke import env
    return env.n_gpus()
