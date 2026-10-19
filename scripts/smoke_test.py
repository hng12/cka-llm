"""Check the pinned base checkpoint loads and behaves as the CKA code expects.

Runs on CPU in a couple of minutes:  python scripts/smoke_test.py
"""

import math

import torch

from ckallm.models import load_model, load_model_config, load_tokenizer

TEXT = (
    "The mitochondria is the membrane-bound organelle that generates most of the "
    "chemical energy needed to power the cell's biochemical reactions."
)


def main():
    cfg = load_model_config()
    tok = load_tokenizer(cfg)
    student = load_model(cfg)
    teacher = load_model(cfg, frozen=True)

    mc = student.config
    assert mc.num_hidden_layers == cfg["num_layers"], mc.num_hidden_layers
    assert mc.hidden_size == cfg["hidden_size"], mc.hidden_size
    assert mc.max_position_embeddings == cfg["max_seq_len"], mc.max_position_embeddings
    assert student.dtype == getattr(torch, cfg["dtype"]), student.dtype
    n_params = sum(p.numel() for p in student.parameters())
    assert all(p.requires_grad for p in student.parameters())
    assert not any(p.requires_grad for p in teacher.parameters()) and not teacher.training
    print(f"loaded {cfg['name']}@{cfg['revision'][:12]}  params={n_params / 1e9:.3f}B  dtype={student.dtype}")

    batch = tok(TEXT, return_tensors="pt", return_token_type_ids=False)
    with torch.no_grad():
        out = teacher(**batch, labels=batch["input_ids"], output_hidden_states=True)
    hs = out.hidden_states
    # embeddings + one entry per decoder layer: the layer set S indexes into this
    assert len(hs) == cfg["num_layers"] + 1, len(hs)
    assert all(h.shape == (1, batch["input_ids"].shape[1], cfg["hidden_size"]) for h in hs)
    assert all(torch.isfinite(h).all() for h in hs)
    ppl = math.exp(out.loss.item())
    print(f"hidden_states: {len(hs)} x {tuple(hs[0].shape)}   ppl on probe sentence: {ppl:.2f}")
    assert ppl < 50, "base model perplexity unexpectedly high"

    # One backward pass through the student so we know gradients flow in this dtype.
    student.train()
    loss = student(**batch, labels=batch["input_ids"]).loss
    loss.backward()
    assert student.model.layers[0].self_attn.q_proj.weight.grad is not None

    prompt = tok("The capital of France is", return_tensors="pt", return_token_type_ids=False)
    with torch.no_grad():
        gen = teacher.generate(**prompt, max_new_tokens=12, do_sample=False)
    print("greedy:", repr(tok.decode(gen[0], skip_special_tokens=True)))
    print("smoke test passed")


if __name__ == "__main__":
    main()
