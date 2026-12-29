"""Check nightly order imports and send a warning to a local SMTP capture server.

Install from the ccflow checkout and start a local SMTP capture server:

    pip install . 'pointblank[hydra,pl]>=1.4' 'emails>=1.1.3' aiosmtpd duckdb
    python -m aiosmtpd -n -l 127.0.0.1:8025

In a second terminal run `python -m ccflow.examples.pointblank`. The server prints
one email for Europe. Run again with `orders.max_drop=0.95` to see a passing run.
Only use trusted configurations and overrides, since the example enables Python targets.
"""
