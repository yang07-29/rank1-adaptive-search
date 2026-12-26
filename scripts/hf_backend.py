"""Portable backend for upstream Rank1 when vLLM is unavailable on a worker.

Only the pinned upstream class is loaded. The compatibility layer implements the
two generate() calls used by that class. It does not implement a general vLLM API.
"""
from __future__ import annotations

import ast
import math
import os
from types import SimpleNamespace
from typing import List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, LogitsProcessor, StoppingCriteria


class LastStep(LogitsProcessor):
    """Store at most 20 logits per sequence and generation step's final decision."""
    def __init__(self, batch, vocab, k, device, allowed):
        self.k, self.allowed = k, allowed
        self.finished = torch.zeros(batch, device=device, dtype=torch.bool)
        self.token_count = torch.zeros(batch, device=device, dtype=torch.long)
        self.ids = torch.zeros((batch, k), device=device, dtype=torch.long)
        self.values = torch.zeros((batch, k), device=device, dtype=torch.float)
        self.mask = None
        if allowed:
            self.mask = torch.ones(vocab, dtype=torch.bool, device=device)
            self.mask[allowed] = False

    def __call__(self, input_ids, scores):
        if self.mask is not None:
            scores = scores.masked_fill(self.mask.unsqueeze(0), -torch.inf)
        values, ids = torch.topk(scores, self.k, dim=-1)
        # Renormalizing over top k preserves the ratio of the two class probabilities.
        self.values = torch.where(self.finished[:, None], self.values, values.float().log_softmax(-1))
        self.ids = torch.where(self.finished[:, None], self.ids, ids)
        self.token_count += (~self.finished).long()
        return scores


class EndsWith(StoppingCriteria):
    def __init__(self, tracker, eos, sequences, device):
        self.tracker = tracker
        self.eos = eos
        self.suffixes = [torch.tensor(ids, device=device) for ids in sequences]

    def __call__(self, input_ids, scores, **kwargs):
        done = input_ids[:, -1] == self.eos
        for suffix in self.suffixes:
            if input_ids.shape[1] >= suffix.numel():
                done |= (input_ids[:, -suffix.numel():] == suffix).all(dim=-1)
        self.tracker.finished |= done
        return self.tracker.finished.clone()


class TransformersEngine:
    def __init__(self, model, tensor_parallel_size, max_model_len, dtype, **kwargs):
        if tensor_parallel_size != 1:
            raise ValueError("This backend uses one GPU")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.batch_size = int(os.getenv("RANK1_HF_BATCH", "16"))
        self.context = max_model_len
        self.tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
        self.tok.padding_side = "left"
        self.tok.pad_token = self.tok.eos_token
        self.lm = AutoModelForCausalLM.from_pretrained(
            model, local_files_only=True, dtype=getattr(torch, dtype) if self.device == "cuda" else torch.float32,
            attn_implementation="sdpa",
        ).to(self.device).eval()

    @torch.inference_mode()
    def generate(self, prompts, params):
        if params.temperature != 0 or params.skip_special_tokens:
            raise ValueError("Only Rank1 greedy generation is supported")
        stop = getattr(params, "stop", [])
        suffixes = [self.tok.encode(s, add_special_tokens=False) for s in stop]
        allowed = getattr(params, "allowed_token_ids", None)
        results = []
        for i in range(0, len(prompts), self.batch_size):
            lines = prompts[i:i + self.batch_size]
            x = self.tok(lines, padding=True, return_tensors="pt").to(self.device)
            width = x.input_ids.shape[1]
            maximum = min(params.max_tokens, self.context - width)
            if maximum <= 0:
                raise ValueError("Input exceeds context length")
            stats = LastStep(len(lines), self.lm.config.vocab_size, params.logprobs, self.device, allowed)
            stop_rule = EndsWith(stats, self.tok.eos_token_id, suffixes, self.device)
            config = GenerationConfig(do_sample=False, max_new_tokens=maximum, use_cache=True,
                                      pad_token_id=self.tok.pad_token_id, eos_token_id=self.tok.eos_token_id)
            out = self.lm.generate(**x, generation_config=config, logits_processor=[stats],
                                   stopping_criteria=[stop_rule])[:, width:].tolist()
            for ids, n, top, values, ended in zip(out, stats.token_count.tolist(), stats.ids.tolist(),
                                                   stats.values.tolist(), stats.finished.tolist()):
                tokens = ids[:n]
                text = self.tok.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                for marker in stop:
                    if text.endswith(marker):
                        text = text[:-len(marker)]
                        break
                last = {idx: SimpleNamespace(logprob=v) for idx, v in zip(top, values) if math.isfinite(v)}
                completion = SimpleNamespace(text=text, token_ids=tokens, logprobs=[last],
                                             finish_reason="stop" if ended else "length")
                results.append(SimpleNamespace(outputs=[completion]))
        return results


class LocalWrapper:
    """The MTEB superclass only supplies metadata for our use of predict()."""
    def __init__(self, model_name_or_path, **kwargs):
        self.model_name_or_path = model_name_or_path


def rank1_with_transformers(source):
    # run_rank1.load_source pins the SHA-256 before calling this adapter. Recheck on direct calls.
    import hashlib
    from run_rank1 import CHECKS
    content = source.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(content).hexdigest() != CHECKS["rank1.py"]:
        raise ValueError("Unrecognized upstream class")
    tree = ast.parse(content.decode("utf-8"))
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "rank1"]
    if len(classes) != 1:
        raise ValueError("Expected the upstream rank1 class")
    # Keep upstream prompts, scoring, repair and method bodies unchanged.
    scope = dict(torch=torch, math=math, List=List, Tuple=Tuple, LLM=TransformersEngine,
                 AutoTokenizer=AutoTokenizer, SamplingParams=SimpleNamespace, RerankerWrapper=LocalWrapper)
    exec(compile(ast.Module(body=classes, type_ignores=[]), str(source), "exec"), scope)
    return scope["rank1"]
