"""Parameter-efficient adapters applied to the student (`model.adapter:` in a train
config). Add one with @ADAPTERS.register; it takes and returns the model."""

from ckallm.registry import Registry

ADAPTERS = Registry("adapter")

ALL_LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@ADAPTERS.register("lora")
def lora(model, r: int = 16, alpha: int = 32, dropout: float = 0.0, target_modules=None, **kwargs):
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, task_type="CAUSAL_LM",
                        target_modules=list(target_modules or ALL_LINEAR), **kwargs)
    return get_peft_model(model, config)
