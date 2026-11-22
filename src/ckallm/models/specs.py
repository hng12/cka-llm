"""Load any model from a spec, and run it so losses can choose what to compute.

A model spec is one of:
    "configs/models/olmo2_1b_base.yaml"     a YAML file with name/repo + revision
    {repo: allenai/OLMo-2-0425-1B, revision: <sha>}
    {path: checkpoints/run/final}            a saved checkpoint
    {config: {model_type: olmo2, ...}, tokenizer: <spec>}   random init (tests)
"""

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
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


def _source_tokenizer_config(spec) -> dict:
    spec = resolve_spec(spec)
    if "config" in spec:
        return _source_tokenizer_config(spec["tokenizer"])
    if "path" in spec:
        path = ROOT / spec["path"] / "tokenizer_config.json"
    else:
        path = hf_hub_download(spec["repo"], "tokenizer_config.json", revision=spec.get("revision"))
    return json.loads(Path(path).read_text())


V5_ONLY_KEYS = ("backend", "is_local", "local_files_only")


def make_config_portable(out: Path) -> None:
    """Make a config.json written by transformers 5 load correctly in transformers 4.x
    (OLMES pins 4.57). transformers 5 writes RoPE as rope_parameters={rope_theta, rope_type}
    and the dtype as "dtype"; 4.x ignores both and silently falls back to its default RoPE
    base (10,000 instead of OLMo 2's 500,000), which cost the base model 12 MMLU points
    in our first evaluation of an export. Write the 4.x keys alongside the 5.x ones."""
    path = Path(out) / "config.json"
    cfg = json.loads(path.read_text())
    rope = cfg.get("rope_parameters")
    if isinstance(rope, dict) and "rope_theta" in rope:
        cfg["rope_theta"] = rope["rope_theta"]
        extra = {k: v for k, v in rope.items() if k not in ("rope_theta", "rope_type")}
        cfg["rope_scaling"] = None if rope.get("rope_type", "default") == "default" and not extra else \
            {"rope_type": rope.get("rope_type"), **extra}
    if "dtype" in cfg and "torch_dtype" not in cfg:
        cfg["torch_dtype"] = cfg["dtype"]
    path.write_text(json.dumps(cfg, indent=2) + "\n")


def save_tokenizer(tokenizer, out: Path, source_spec) -> None:
    """Save a tokenizer that transformers 4.x (OLMES's pinned version) also loads.

    transformers 5 records its own backend class ("TokenizersBackend"), which 4.x
    cannot import, so every OLMES job on our first checkpoints failed. Keep the
    source model's tokenizer class (OLMo 2: GPT2Tokenizer, fast version read from
    tokenizer.json) and put the chat template in tokenizer_config.json, as in
    Ai2's own allenai/OLMo-2-0425-1B-SFT.
    """
    tokenizer.save_pretrained(out)
    path = Path(out) / "tokenizer_config.json"
    cfg = json.loads(path.read_text())
    cls = _source_tokenizer_config(source_spec).get("tokenizer_class")
    if cls:
        cfg["tokenizer_class"] = cls
    for key in V5_ONLY_KEYS:
        cfg.pop(key, None)
    if tokenizer.chat_template:
        cfg["chat_template"] = tokenizer.chat_template
    path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")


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
