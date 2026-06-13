from dataclasses import dataclass, field

import yaml


@dataclass
class Config:
    sac_glob: str | None = None
    epochs_dir: str | None = None
    file_glob: str = "*.sac"
    output_dir: str = "out"
    preprocess: dict = field(default_factory=dict)
    correlate: dict = field(default_factory=dict)
    stack: dict = field(default_factory=dict)
    dvv: dict = field(default_factory=dict)
    output: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.sac_glob and not self.epochs_dir:
            raise ValueError("config must set either 'sac_glob' or 'epochs_dir'")


def load_config(path):
    """Load a YAML pipeline configuration into a Config dataclass."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Config(
        sac_glob=raw.get("sac_glob"),
        epochs_dir=raw.get("epochs_dir"),
        file_glob=raw.get("file_glob", "*.sac"),
        output_dir=raw.get("output_dir", "out"),
        preprocess=raw.get("preprocess", {}),
        correlate=raw.get("correlate", {}),
        stack=raw.get("stack", {}),
        dvv=raw.get("dvv", {}),
        output=raw.get("output", {}),
    )
