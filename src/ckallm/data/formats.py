"""How a raw example becomes token IDs and labels. Add one with @FORMATS.register.

A format's `encode(example, tokenizer, max_length)` returns a list of rows
{"input_ids": [...], "labels": [...]} (a list, so one document can become
several chunks). labels == -100 marks positions excluded from the LM loss.
"""

from pathlib import Path

from ckallm.registry import Registry

FORMATS = Registry("data format")
IGNORE = -100


class Format:
    def setup(self, tokenizer, root: Path) -> None:
        """Called once before encoding (e.g. to install a chat template)."""

    def encode(self, example: dict, tokenizer, max_length: int) -> list[dict]:
        raise NotImplementedError


def _label_spans(ids, offsets, spans) -> list[int]:
    """Copy token IDs whose character span lies inside one of `spans`; else IGNORE."""
    labels, j = [], 0
    for tok, (a, b) in zip(ids, offsets):
        while j < len(spans) and spans[j][1] <= a:
            j += 1
        inside = j < len(spans) and spans[j][0] <= a and b <= spans[j][1] and b > a
        labels.append(tok if inside else IGNORE)
    return labels


@FORMATS.register("chat")
class ChatFormat(Format):
    """Role/content conversations rendered with a chat template.

    train_on: "assistant" (loss on assistant turns, including their end-of-turn
    token, as in open-instruct) or "all".
    chat_template: path to a Jinja file (relative to the repo root), or None to
    keep the tokenizer's own template. The template is installed on the
    tokenizer, so checkpoints saved with it reuse it at evaluation time.
    """

    def __init__(self, messages_field: str = "messages", chat_template: str | None = None,
                 train_on: str = "assistant"):
        if train_on not in ("assistant", "all"):
            raise ValueError(f"train_on must be 'assistant' or 'all', not {train_on!r}")
        self.field, self.template, self.train_on = messages_field, chat_template, train_on

    def setup(self, tokenizer, root: Path) -> None:
        if self.template is not None:
            tokenizer.chat_template = (root / self.template).read_text()
        if not tokenizer.chat_template:
            raise ValueError("chat format needs a chat template (tokenizer has none)")

    def encode(self, example: dict, tokenizer, max_length: int) -> list[dict]:
        msgs = [{"role": m["role"], "content": m["content"]} for m in example[self.field]]
        if not msgs:
            return []

        def render(ms, generation_prompt=False):
            return tokenizer.apply_chat_template(ms, tokenize=False, add_generation_prompt=generation_prompt)

        text = render(msgs)
        spans = []
        if self.train_on == "assistant":
            # As in open-instruct (Ai2's SFT code): label everything except each
            # non-assistant turn, which is masked together with the assistant header
            # that follows it. Unlike locating assistant turns directly, this also
            # handles consecutive assistant turns and conversations that open with
            # one (both occur in the Tulu 3 OLMo 2 mixture).
            masked = []
            for i, m in enumerate(msgs):
                if m["role"] == "assistant":
                    continue
                before = render(msgs[:i]) if i else ""
                upto = render(msgs[:i + 1], i + 1 < len(msgs) and msgs[i + 1]["role"] == "assistant")
                if not (text.startswith(before) and text.startswith(upto)):
                    raise ValueError("chat template is not prefix-stable; cannot locate assistant turns")
                masked.append((len(before), len(upto)))
            pos = 0
            for a, b in [*masked, (len(text), len(text))]:
                if a > pos:
                    spans.append((pos, a))
                pos = max(pos, b)
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]
        labels = list(ids) if self.train_on == "all" else _label_spans(ids, enc["offset_mapping"], spans)
        return [{"input_ids": ids, "labels": labels}]


@FORMATS.register("text")
class TextFormat(Format):
    """Plain documents (e.g. pretraining text), loss on every token.

    Documents end with EOS, as in OLMo pretraining. With chunk=True a long
    document becomes several max_length rows instead of being truncated.
    """

    def __init__(self, text_field: str = "text", append_eos: bool = True, chunk: bool = True,
                 min_length: int = 32):
        self.field, self.append_eos, self.chunk, self.min_length = text_field, append_eos, chunk, min_length

    def encode(self, example: dict, tokenizer, max_length: int) -> list[dict]:
        ids = tokenizer(example[self.field], add_special_tokens=False)["input_ids"]
        if self.append_eos:
            ids = ids + [tokenizer.eos_token_id]
        pieces = [ids[i:i + max_length] for i in range(0, len(ids), max_length)] if self.chunk else [ids]
        return [{"input_ids": p, "labels": list(p)} for p in pieces if len(p) >= self.min_length]
