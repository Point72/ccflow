"""Check nightly order imports and send a warning to a local SMTP capture server.

Install from the ccflow checkout and start a local SMTP capture server:

    pip install . 'pointblank[hydra,pl]>=1.4' 'emails>=1.1.3' aiosmtpd
    python -m aiosmtpd -n -l 127.0.0.1:8025

In a second terminal run `python ccflow/examples/pointblank/__main__.py`. The server prints
one email for Europe. Run again with `vars.max_drop=0.95` to see a passing run.
Only enable Python targets for trusted configurations.
"""
