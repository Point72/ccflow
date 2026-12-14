import sys
from pathlib import Path

from pointblank.integrations.ccflow import ValidationModel

from ccflow import NullContext

if __name__ == "__main__":
    model = ValidationModel(config=Path(__file__).with_name("orders.yaml"), overrides=sys.argv[1:], allow_python=True)
    result = model(NullContext())
    print(result.validation.get_json_report())
