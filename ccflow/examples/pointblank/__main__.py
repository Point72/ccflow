import sys
from pathlib import Path

if __name__ == "__main__":
    try:
        from pointblank import hydra_interrogate
    except ImportError as exc:
        raise SystemExit("Install the demo dependencies with `pip install 'pointblank[hydra,pl]>=1.4' 'emails>=1.1.3' aiosmtpd`.") from exc

    result = hydra_interrogate(Path(__file__).with_name("orders.yaml"), overrides=sys.argv[1:], allow_python=True)
    print(result.get_json_report())
