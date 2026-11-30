"""Factory for open-vocabulary object detectors."""

from .base import DetectorAdapter
from .owlvit import load_owlvit

_DETECTORS = {"owlvit-base-patch16": load_owlvit}


def get_detector(name, device, checkpoint=None) -> DetectorAdapter:
    try:
        load = _DETECTORS[name]
    except KeyError:
        raise ValueError(f"Unknown detector {name!r}. Available detectors: {', '.join(_DETECTORS)}") from None
    return load(device, checkpoint)
