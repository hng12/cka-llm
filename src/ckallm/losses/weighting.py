"""How per-loss weights are set each step. Add a scheme with @WEIGHTINGS.register.

    weighting: {type: fixed}                              # weight from each loss spec
    weighting: {type: ema_ratio, reference: ce, beta: 0.99}
"""

from ckallm.registry import Registry

WEIGHTINGS = Registry("loss weighting")


class Weighting:
    def __init__(self, *, losses):
        self.base = {loss.name: loss.weight for loss in losses}

    def weights(self) -> dict[str, float]:
        return dict(self.base)

    def observe(self, values: dict[str, float]) -> None:
        """Per-step mean value of every loss, after the optimizer step."""

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state: dict) -> None:
        pass


@WEIGHTINGS.register("fixed")
class Fixed(Weighting):
    pass


@WEIGHTINGS.register("ema_ratio")
class EMARatio(Weighting):
    """Dynamic balancing: rescale every non-reference loss so that its running
    magnitude is `weight` times the reference loss's:

        w_i = weight_i * EMA(L_reference) / EMA(L_i)

    The ratio is treated as a constant (no gradient). The first step uses the
    fixed weights; bias-corrected EMAs afterwards.
    """

    def __init__(self, reference: str = "ce", beta: float = 0.99, eps: float = 1e-8, *, losses):
        super().__init__(losses=losses)
        if reference not in self.base:
            raise ValueError(f"reference loss {reference!r} not among {sorted(self.base)}")
        self.reference, self.beta, self.eps = reference, beta, eps
        self.ema = {name: 0.0 for name in self.base}
        self.steps = 0

    def weights(self):
        if self.steps == 0:
            return dict(self.base)
        corr = 1 - self.beta ** self.steps
        ref = self.ema[self.reference] / corr
        return {name: w if name == self.reference else w * ref / (self.ema[name] / corr + self.eps)
                for name, w in self.base.items()}

    def observe(self, values):
        self.steps += 1
        for name in self.ema:
            self.ema[name] = self.beta * self.ema[name] + (1 - self.beta) * float(values[name])

    def state_dict(self):
        return {"ema": self.ema, "steps": self.steps}

    def load_state_dict(self, state):
        self.ema, self.steps = dict(state["ema"]), state["steps"]
