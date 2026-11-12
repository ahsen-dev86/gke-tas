"""Captioners behind one interface: Florence-2 (main) and SmolVLM (X1, second family).

    cap = load_captioner(cfg, weights_dir=None, train=False)
    cap.caption(images, prefixes=None) -> list[str]     # prefixes force the start of each caption
    cap.loss(images, targets) -> scalar loss             # for fine-tuning
    cap.save(dir)
"""
import copy
from collections import defaultdict

import torch

from gke.log import log


def _dtype(cfg, train):
    if train or not torch.cuda.is_available():
        return torch.float32  # training uses fp32 weights + fp16 autocast; CPU has no fast fp16
    return torch.float16 if cfg.caption.dtype == "float16" else torch.float32


class Florence:
    def __init__(self, cfg, weights_dir=None, train=False, device=None):
        from transformers import AutoProcessor, Florence2ForConditionalGeneration
        src = str(weights_dir) if weights_dir else cfg.caption.model_id
        self.cfg, self.device = cfg, device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = AutoProcessor.from_pretrained(src, use_fast=True)
        self.model = Florence2ForConditionalGeneration.from_pretrained(src, dtype=_dtype(cfg, train)).to(self.device)
        self.tok = self.proc.tokenizer
        _clean_tokenizer(self.tok)
        # labels get their own tokenizer copy: truncation settings on a fast tokenizer stick to it and would be
        # saved with the processor, which then cuts the 577 image tokens at inference
        self.label_tok = copy.deepcopy(self.tok)
        self.dtype = self.model.dtype
        tc = self.model.config.text_config  # kept here: under DDP self.model is a wrapper without .config
        self.pad_id, self.dec_start_id = tc.pad_token_id, tc.decoder_start_token_id
        gc = self.model.generation_config
        self.start = [gc.decoder_start_token_id, gc.forced_bos_token_id if gc.forced_bos_token_id is not None
                      else self.tok.bos_token_id]
        if train and cfg.caption.finetune.freeze_vision:
            for n, p in self.model.named_parameters():
                if "vision_tower" in n:
                    p.requires_grad_(False)
        self.model.train(train)

    def _inputs(self, images):
        x = self.proc(text=[self.cfg.caption.task] * len(images), images=images, return_tensors="pt")
        x = {k: v.to(self.device) for k, v in x.items()}
        x["pixel_values"] = x["pixel_values"].to(self.dtype)
        return x

    @torch.no_grad()
    def caption(self, images, prefixes=None):
        gen = dict(max_new_tokens=int(self.cfg.caption.max_new_tokens), num_beams=1, do_sample=False)
        if not prefixes:
            out = self.model.generate(**self._inputs(images), **gen)
            return [s.strip() for s in self.tok.batch_decode(out, skip_special_tokens=True)]
        # forced prefix: group by prefix length so every batch has equal-length decoder inputs
        ids = [self.tok(p, add_special_tokens=False).input_ids for p in prefixes]
        res = [None] * len(images)
        groups = defaultdict(list)
        for i, t in enumerate(ids):
            groups[len(t)].append(i)
        for _, idx in groups.items():
            dec = torch.tensor([self.start + ids[i] for i in idx], device=self.device)
            out = self.model.generate(**self._inputs([images[i] for i in idx]), decoder_input_ids=dec, **gen)
            for i, s in zip(idx, self.tok.batch_decode(out, skip_special_tokens=True)):
                res[i] = s.strip()
        return res

    def loss(self, images, targets):
        x = self._inputs(images)
        lab = self.label_tok(targets, return_tensors="pt", padding=True, truncation=True,
                             max_length=int(self.cfg.caption.max_new_tokens) + 16).input_ids.to(self.device)
        lab[lab == self.label_tok.pad_token_id] = -100
        # Not model(labels=...).loss: in transformers 4.57 Florence-2 shifts the labels right to make the decoder
        # inputs and then ALSO shifts them left inside ForCausalLMLoss, so each position is scored against the
        # token two steps ahead (pretrained loss starts near ln(vocab) ~ 10.8). Shift once, score unshifted.
        from transformers.models.florence2.modeling_florence2 import shift_tokens_right
        dec = shift_tokens_right(lab, self.pad_id, self.dec_start_id)
        logits = self.model(input_ids=x["input_ids"], pixel_values=x["pixel_values"],
                            decoder_input_ids=dec).logits
        return torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), lab.reshape(-1),
                                                 ignore_index=-100)

    def save(self, out_dir):
        _clean_tokenizer(self.tok)
        self.model.save_pretrained(out_dir, safe_serialization=True)
        self.proc.save_pretrained(out_dir)


def _clean_tokenizer(tok):
    backend = getattr(tok, "_tokenizer", None)
    if backend is not None:
        backend.no_truncation()
        backend.no_padding()


class SmolVLM:
    """Chat-style captioner. Fine-tuned with LoRA; the adapter is merged when saved."""
    PROMPT = "Write a short one-sentence caption for this image."

    def __init__(self, cfg, weights_dir=None, train=False, device=None):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        src = str(weights_dir) if weights_dir else cfg.caption.smolvlm_id
        self.cfg, self.device = cfg, device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = AutoProcessor.from_pretrained(src)
        self.proc.image_processor.do_image_splitting = False  # one 512px tile: 4x faster, enough for captions
        self.proc.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(src, dtype=_dtype(cfg, train)).to(self.device)
        self.tok = self.proc.tokenizer
        self.dtype = self.model.dtype
        if train:
            from peft import LoraConfig, get_peft_model
            lc = LoraConfig(r=int(cfg.caption.finetune.lora_r), lora_alpha=2 * int(cfg.caption.finetune.lora_r),
                            lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
            self.model = get_peft_model(self.model, lc)
        self.model.train(train)

    def _prompt(self):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.PROMPT}]}]
        return self.proc.apply_chat_template(msgs, add_generation_prompt=True)

    @torch.no_grad()
    def caption(self, images, prefixes=None):
        p = self._prompt()
        texts = [p + (pre + " " if pre else "") for pre in (prefixes or [""] * len(images))]
        x = self.proc(text=texts, images=[[im] for im in images], return_tensors="pt", padding=True).to(self.device)
        if "pixel_values" in x:
            x["pixel_values"] = x["pixel_values"].to(self.dtype)
        out = self.model.generate(**x, max_new_tokens=int(self.cfg.caption.max_new_tokens), do_sample=False)
        new = self.tok.batch_decode(out[:, x["input_ids"].shape[1]:], skip_special_tokens=True)
        return [((pre + " ") if pre else "") + s.strip() for pre, s in zip(prefixes or [""] * len(images), new)]

    def loss(self, images, targets):
        p = self._prompt()
        self.tok.padding_side = "right"
        x = self.proc(text=[p + t + self.tok.eos_token for t in targets], images=[[im] for im in images],
                      return_tensors="pt", padding=True).to(self.device)
        self.tok.padding_side = "left"
        n_prompt = len(self.proc(text=[p], images=[[images[0]]], return_tensors="pt")["input_ids"][0])
        lab = x["input_ids"].clone()
        lab[:, :n_prompt] = -100
        lab[x["attention_mask"] == 0] = -100
        return self.model(**x, labels=lab).loss

    def save(self, out_dir):
        m = self.model.merge_and_unload() if hasattr(self.model, "merge_and_unload") else self.model
        m.save_pretrained(out_dir, safe_serialization=True)
        self.proc.save_pretrained(out_dir)


def load_captioner(cfg, weights_dir=None, train=False, device=None):
    cls = SmolVLM if cfg.caption.family == "smolvlm" else Florence
    log(f"[captioner] {cls.__name__} from {weights_dir or 'pretrained'} ({'train' if train else 'eval'})")
    return cls(cfg, weights_dir, train, device)
