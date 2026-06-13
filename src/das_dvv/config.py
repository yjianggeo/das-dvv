from dataclasses import dataclass, field

import yaml


@dataclass
class Config:
    sac_glob: str
    output_dir: str = "out"
    preprocess: dict = field(default_factory=dict)
    correlate: dict = field(default_factory=dict)
    stack: dict = field(default_factory=dict)
    dvv: dict = field(default_factory=dict)


def load_config(path):
    """Load a YAML pipeline configuration into a Config dataclass."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Config(
        sac_glob=raw["sac_glob"],
        output_dir=raw.get("output_dir", "out"),
        preprocess=raw.get("preprocess", {}),
        correlate=raw.get("correlate", {}),
        stack=raw.get("stack", {}),
        dvv=raw.get("dvv", {}),
    )
