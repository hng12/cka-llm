"""Load any model from a spec, and run it so losses can choose what to compute.

A model spec is one of:
    "configs/models/olmo2_1b_base.yaml"     a YAML file with name/repo + revision
    {repo: allenai/OLMo-2-0425-1B, revision: <sha>}
    {path: checkpoints/run/final}            a saved checkpoint
    {config: {model_type: olmo2, ...}, tokenizer: <spec>}   random init (tests)
"""

from dataclasses import dataclass

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from ckallm.config import resolve_ref
from ckallm.paths import ROOT


def resolve_spec(spec) -> dict:
    spec = resolve_ref(spec, ROOT)
    if isinstance(spec, str):
        spec = {"repo": spec}
    spec = dict(spec)
    if "name" in spec and "repo" not in spec:
        spec["repo"] = spec.pop("name")
    return spec


def _source(spec: dict) -> tuple[str, str | None]:
    if "path" in spec:
        return str(ROOT / spec["path"]), None
    return spec["repo"], spec.get("revision")


def load_tokenizer_from_spec(spec):
    spec = resolve_spec(spec)
    if "config" in spec:
        return load_tokenizer_from_spec(spec["tokenizer"])
    name, revision = _source(spec)
    return AutoTokenizer.from_pretrained(name, revision=revision)


def load_model_from_spec(spec, dtype: str = "bfloat16", attn_implementation: str = "sdpa"):
    spec = resolve_spec(spec)
    torch_dtype = getattr(torch, dtype)
    if "config" in spec:
        cfg = dict(spec["config"])
        config = AutoConfig.for_model(cfg.pop("model_type"), **cfg)
        config._attn_implementation = attn_implementation
        # Same spec -> same weights (student and a frozen teacher start identical),
        # without disturbing the caller's RNG stream.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.get("init_seed", 0))
            return AutoModelForCausalLM.from_config(config).to(torch_dtype)
    name, revision = _source(spec)
    return AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch_dtype,
                                                attn_implementation=attn_implementation)


def describe_spec(spec) -> dict:
    """JSON-friendly record of where a model came from (for run metadata)."""
    spec = resolve_spec(spec)
    return {k: v for k, v in spec.items() if k in ("repo", "revision", "path", "config")}


# --- forward pass shared by student, teachers and diagnostics -----------------

@dataclass
class ModelOutput:
    last_hidden: torch.Tensor                 # [B, T, D], after the final norm
    hidden_states: tuple | None               # L+1 tensors: embeddings, then block outputs
    head: nn.Module                           # logits = head(hidden)


def causal_lm_parts(model) -> tuple[nn.Module, nn.Module]:
    """(transformer body, LM head), looking through DDP and PEFT wrappers."""
    while hasattr(model, "module"):           # DistributedDataParallel
        model = model.module
    if hasattr(model, "get_base_model"):      # PEFT; LoRA layers stay active
        model = model.get_base_model()
    return model.get_decoder(), model.get_output_embeddings()


def forward(model, batch: dict, need_hidden: bool) -> ModelOutput:
    body, head = causal_lm_parts(model)
    out = body(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
               output_hidden_states=need_hidden, use_cache=False)
    return ModelOutput(out.last_hidden_state, out.hidden_states if need_hidden else None, head)
