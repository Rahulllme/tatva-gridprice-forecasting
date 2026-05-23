from pathlib import Path

from run_pipeline import load_config
from src.mcp_pipeline import config_from_dict, run_pipeline


CONFIGS = [
    Path("configs/dam.yaml"),
    Path("configs/gdam.yaml"),
    Path("configs/rtm.yaml"),
]


def run_all() -> None:
    for config_path in CONFIGS:
        config_data = load_config(config_path)
        config = config_from_dict(config_data)
        run_pipeline(config)


if __name__ == "__main__":
    run_all()
