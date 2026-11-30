"""Factory for open-vocabulary object detectors."""

from .base import DetectorAdapter
from .owlvit import load_owlvit

# Each public model name identifies one official Hugging Face release.
DETECTORS = {
    "owlvit-base-patch16": (load_owlvit, "4b420debb9c806fc4caf9ecc8efb72208c0db892"),
    "owlvit-base-patch32": (load_owlvit, "cbc355fb364588351c5d51c7f74465e8e7ec6f72"),
    "owlvit-large-patch14": (load_owlvit, "faf39bb4c1f3ff75544daacd5fd327e9101ecff7"),
}


def get_detector(name, device) -> DetectorAdapter:
    try:
        load, revision = DETECTORS[name]
    except KeyError:
        raise ValueError(f"Unknown detector {name!r}. Available detectors: {', '.join(DETECTORS)}") from None
    return load(name, revision, device)
