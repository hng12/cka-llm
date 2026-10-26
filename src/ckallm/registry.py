"""Name -> class registries, so datasets, losses, teachers etc. are chosen in YAML.

    LOSSES = Registry("loss")

    @LOSSES.register("cka")
    class CKALoss(Loss): ...

    LOSSES.build({"type": "cka", "weight": 0.1, "layers": "mid"})
"""


class Registry:
    def __init__(self, kind: str):
        self.kind = kind
        self._items: dict[str, type] = {}

    def register(self, name: str):
        def deco(obj):
            if name in self._items:
                raise ValueError(f"{self.kind} {name!r} registered twice")
            self._items[name] = obj
            return obj
        return deco

    def get(self, name: str):
        if name not in self._items:
            raise KeyError(f"unknown {self.kind} {name!r}; available: {sorted(self._items)}")
        return self._items[name]

    def build(self, spec: dict, **extra):
        """Instantiate from {"type": name, **kwargs}; `extra` are runtime arguments."""
        spec = dict(spec)
        return self.get(spec.pop("type"))(**spec, **extra)

    def names(self) -> list[str]:
        return sorted(self._items)
