"""Reference models for distillation-style losses. Add one with @TEACHERS.register.

A teacher produces ModelOutputs for a batch (no gradients) and may update
itself after each optimizer step. Configured as `teacher:` in a train config:

    teacher: {type: frozen}                         # copy of the student's init
    teacher: {type: frozen, model: {repo: allenai/OLMo-2-0425-1B-SFT, revision: ...}}
    teacher: {type: ema, decay: 0.999}              # moving average of the student
    teacher: {type: adapter_disabled}               # LoRA student with adapters off
"""

import copy

import torch

from ckallm.models.specs import forward, load_model_from_spec
from ckallm.registry import Registry

TEACHERS = Registry("teacher")


class Teacher:
    def __call__(self, batch: dict, need_hidden: bool):
        raise NotImplementedError

    def update(self, student) -> None:
        """Called after every optimizer step."""

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state: dict) -> None:
        pass


@TEACHERS.register("frozen")
class FrozenTeacher(Teacher):
    def __init__(self, model=None, dtype: str = "bfloat16", *, student_spec, device, attn_implementation="sdpa", **_):
        self.model = load_model_from_spec(model or student_spec, dtype, attn_implementation).to(device)
        self.model.eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, batch, need_hidden):
        return forward(self.model, batch, need_hidden)


@TEACHERS.register("ema")
class EMATeacher(Teacher):
    """theta_T <- decay * theta_T + (1 - decay) * theta_S after each step."""

    def __init__(self, decay: float = 0.999, *, student, device, **_):
        self.decay = decay
        self.model = copy.deepcopy(student).to(device)
        self.model.eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, batch, need_hidden):
        return forward(self.model, batch, need_hidden)

    @torch.no_grad()
    def update(self, student) -> None:
        for t, s in zip(self.model.parameters(), student.parameters()):
            t.lerp_(s.detach().to(t.dtype), 1 - self.decay)

    def state_dict(self) -> dict:
        return {"model": self.model.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        self.model.load_state_dict(state["model"])


@TEACHERS.register("adapter_disabled")
class AdapterDisabledTeacher(Teacher):
    """The LoRA student's frozen base weights: no extra memory, exactly the init."""

    def __init__(self, *, student, **_):
        if not hasattr(student, "disable_adapter"):
            raise ValueError("adapter_disabled teacher needs a PEFT (LoRA) student")
        self.student = student

    @torch.no_grad()
    def __call__(self, batch, need_hidden):
        with self.student.disable_adapter():
            return forward(self.student, batch, need_hidden)
