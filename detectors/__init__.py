"""Factory for open-vocabulary object detectors."""

from .base import DetectorAdapter
from .owlvit import load_owlvit

# Keep the experiment names stable while pinning the OWLv2 ensemble releases.
DETECTORS = {
    "owlvit-base-patch16": (
        load_owlvit, "google/owlv2-base-patch16-ensemble", "cfd3195ba4ea9592eec887ded089f4c08eff231d",
    ),
    "owlvit-large-patch14": (
        load_owlvit, "google/owlv2-large-patch14-ensemble", "95e26936e865f87db1742128404b3c035d47d89d",
    ),
}


def get_detector(name, device) -> DetectorAdapter:
    try:
        load, location, revision = DETECTORS[name]
    except KeyError:
        raise ValueError(f"Unknown detector {name!r}. Available detectors: {', '.join(DETECTORS)}") from None
    return load(name, location, revision, device)
