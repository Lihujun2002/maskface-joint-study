from __future__ import annotations


def model_class(implementation=None):
    if implementation == "regional_attribute_v3":
        from .tuned_models import RecognitionModel
    elif implementation is None:
        from .models import RecognitionModel
    else:
        raise ValueError(f"Unregistered model implementation: {implementation}")
    return RecognitionModel
