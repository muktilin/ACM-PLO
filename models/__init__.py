from models.ablations import ObjectConditionAdapter, StateConditionAdapter
from models.plo_llm import LLMSOSPAdapter
from models.plo_vlm import SOConditionAdapter

MODEL_REGISTRY = {
    # Primary names
    "PLO-VLM": SOConditionAdapter,
    "PLO-LLM": LLMSOSPAdapter,
    "PLO-VLM-State": StateConditionAdapter,
    "PLO-VLM-Obj": ObjectConditionAdapter,
    # Short aliases
    "SOcdiAdap": SOConditionAdapter,
    "LLMSOSPAdap": LLMSOSPAdapter,
    "StateCdiAdap": StateConditionAdapter,
    "ObjectCdiAdap": ObjectConditionAdapter,
}


def build_model(config, attributes, classes, offset: int, device):
    if config.model not in MODEL_REGISTRY:
        raise ValueError(
            f"Unsupported model '{config.model}'. Choose from: {list(MODEL_REGISTRY.keys())}"
        )
    model_cls = MODEL_REGISTRY[config.model]
    return model_cls(
        config=config,
        attributes=attributes,
        classes=classes,
        offset=offset,
        device=device,
    ).to(device)


__all__ = [
    "SOConditionAdapter",
    "LLMSOSPAdapter",
    "StateConditionAdapter",
    "ObjectConditionAdapter",
    "MODEL_REGISTRY",
    "build_model",
]
