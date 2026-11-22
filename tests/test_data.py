"""Data pipeline: assistant-only labels under the real tokenizer and Tulu template,
text chunking, and deterministic resumable batching."""

import json

import pytest
import torch

from ckallm.data import FORMATS, IGNORE, MicroBatchStream, PadCollator, build_dataset, load_dataset
from ckallm.paths import ROOT


@pytest.fixture
def chat_format(tokenizer):
    fmt = FORMATS.build({"type": "chat", "chat_template": "configs/chat_templates/tulu.jinja"})
    fmt.setup(tokenizer, ROOT)
    return fmt


def test_labels_cover_exactly_the_assistant_turns(tokenizer, chat_format):
    msgs = [{"role": "system", "content": "Be brief."},
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4."},
            {"role": "user", "content": "And 3+3?"},
            {"role": "assistant", "content": "It is 6, of course."}]
    row, = chat_format.encode({"messages": msgs}, tokenizer, 4096)
    labelled = [t for t in row["labels"] if t != IGNORE]
    eos = tokenizer.eos_token
    assert tokenizer.decode(labelled) == f"4.{eos}It is 6, of course.{eos}"
    # The rendered prompt is exactly Ai2's Tulu format.
    assert tokenizer.decode(row["input_ids"]).startswith(f"{tokenizer.bos_token}<|system|>\nBe brief.\n<|user|>\n")


def test_unusual_conversations_follow_open_instruct(tokenizer, chat_format):
    eos = tokenizer.eos_token

    def labelled(msgs):
        row, = chat_format.encode({"messages": msgs}, tokenizer, 4096)
        return tokenizer.decode([t for t in row["labels"] if t != IGNORE])

    # opens with an assistant turn: the whole turn is labelled
    assert labelled([{"role": "assistant", "content": "I am OLMo."}]) == \
        f"{tokenizer.bos_token}<|assistant|>\nI am OLMo.{eos}"
    # consecutive assistant turns: labelled through to the next non-assistant turn
    assert labelled([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."},
                     {"role": "assistant", "content": "How can I help?"}, {"role": "user", "content": "Bye"}]) == \
        f"Hello.{eos}\n<|assistant|>\nHow can I help?{eos}"
    assert chat_format.encode({"messages": []}, tokenizer, 4096) == []


def test_train_on_all_labels_every_token(tokenizer):
    fmt = FORMATS.build({"type": "chat", "chat_template": "configs/chat_templates/tulu.jinja", "train_on": "all"})
    fmt.setup(tokenizer, ROOT)
    row, = fmt.encode({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]},
                      tokenizer, 4096)
    assert row["labels"] == row["input_ids"]


def test_text_format_chunks(tokenizer):
    fmt = FORMATS.build({"type": "text", "chunk": True, "min_length": 1})
    rows = fmt.encode({"text": "word " * 300}, tokenizer, 64)
    assert len(rows) >= 4 and all(len(r["input_ids"]) <= 64 for r in rows)
    assert rows[-1]["input_ids"][-1] == tokenizer.eos_token_id


def test_build_dataset_split_cache_and_manifest(tokenizer, chat_data):
    out = build_dataset(chat_data, tokenizer)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["splits"]["val"]["examples"] == 6 and manifest["splits"]["train"]["examples"] == 58
    assert build_dataset(chat_data, tokenizer) == out                    # cached
    train, val, _ = load_dataset(chat_data, tokenizer, build=False)
    assert len(train) == 58 and len(val) == 6


def test_stream_is_deterministic_and_resumable(tokenizer, chat_data):
    train, _, _ = load_dataset(chat_data, tokenizer)
    collate = PadCollator(tokenizer.pad_token_id)

    def take(stream, n):
        return [next(stream)["input_ids"] for _ in range(n)]

    ref = take(MicroBatchStream(train, 4, collate, seed=3), 20)     # 14 batches/epoch: crosses an epoch
    assert all(torch.equal(a, b) for a, b in zip(ref, take(MicroBatchStream(train, 4, collate, seed=3), 20)))
    partial = MicroBatchStream(train, 4, collate, seed=3)
    take(partial, 7)
    resumed = MicroBatchStream(train, 4, collate, seed=3)
    resumed.load_state_dict(partial.state_dict())
    assert all(torch.equal(a, b) for a, b in zip(ref[7:], take(resumed, 13)))
    other = take(MicroBatchStream(train, 4, collate, seed=4), 20)
    assert not all(a.shape == b.shape and torch.equal(a, b) for a, b in zip(ref, other))


def test_step_length_grouping_keeps_each_steps_examples(tokenizer, chat_data):
    train, _, _ = load_dataset(chat_data, tokenizer)
    collate = PadCollator(tokenizer.pad_token_id)
    accum = 3
    plain = MicroBatchStream(train, 4, collate, seed=5)._epoch_order()
    grouped = MicroBatchStream(train, 4, collate, seed=5, group_by_length=accum)._epoch_order()
    steps = len(plain) // accum
    for k in range(steps):
        window = slice(k * accum, (k + 1) * accum)
        assert sorted(sum(plain[window], [])) == sorted(sum(grouped[window], []))
    lengths = train["length"]
    first = [lengths[i] for i in sum(grouped[:accum], [])]
    assert first == sorted(first, reverse=True)                     # sorted within the step
