import sys
from pathlib import Path

from ccflow import NullContext

if __name__ == "__main__":
    try:
        from pointblank.integrations.ccflow import ValidationModel
    except ImportError as exc:
        raise SystemExit("Install the demo dependencies with `pip install 'pointblank[ccflow,pl]>=1.4' 'emails>=1.1.3' aiosmtpd`.") from exc

    model = ValidationModel(config=Path(__file__).with_name("orders.yaml"), overrides=sys.argv[1:], allow_python=True)
    result = model(NullContext())
    print(result.validation.get_json_report())
