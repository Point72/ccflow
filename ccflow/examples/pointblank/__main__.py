import sys
from pathlib import Path

from ccflow import ModelRegistry

if __name__ == "__main__":
    registry = ModelRegistry(name="example")
    registry.load_config_from_path(str(Path(__file__).with_name("config.yaml")), overrides=sys.argv[1:])
    print(registry["orders_validation"](registry["context"]).value)
