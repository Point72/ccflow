# Validate Data with Pointblank

A nightly import can finish successfully even when a region reports far fewer orders than usual. Use [Pointblank](https://posit-dev.github.io/pointblank/) to check the counts and a ccflow publisher to notify the team once per run.

## Publish one alert per validation run

From the root of a ccflow checkout, install ccflow and Pointblank's Hydra and Polars integrations in the same environment:

```bash
python -m pip install . 'pointblank[hydra,pl]>=1.4'
```

Add `ccflow.pointblank.PublishValidationFailure` to `final_actions` in a Pointblank configuration. The action passes the run summary to a ccflow publisher after all steps finish. You can use it with your existing checks.

For a runnable example, save the following as `orders.yaml`. The `col_vals_expr` step compares each region's latest order count with its previous count. The final action logs a warning without connecting to a mail server.

```yaml
defaults:
  - _self_

vars:
  max_drop: 0.5

tbl_name: Daily order ingestion
tbl:
  _target_: polars.DataFrame
  data:
    region: [Europe, North America, Europe, North America]
    date: ['2026-12-13', '2026-12-13', '2026-12-14', '2026-12-14']
    orders: [8200, 12400, 820, 12150]

thresholds:
  warning: 1

steps:
  - col_vals_expr:
      pre: |
        lambda df: (
            df.with_columns(previous_orders=pl.col("orders").shift(1).over("region", order_by="date"))
            .filter(pl.col("date") == pl.col("date").max())
            .with_columns(minimum_orders=pl.col("previous_orders") - pl.col("previous_orders") * ${vars.max_drop})
        )
      expr: pl.col("previous_orders").is_null() | (pl.col("orders") >= pl.col("minimum_orders"))

final_actions:
  - _target_: ccflow.pointblank.PublishValidationFailure
    min_severity: warning
    extract_columns: [region, orders, previous_orders, minimum_orders]
    publisher:
      _target_: ccflow.publishers.LogPublisher
      level: warning
```

Run the check, then change the allowed drop for a single run. Use `--allow-python` only with trusted configurations because Hydra imports and calls the Python targets in the file.

```bash
pb run orders.yaml --allow-python
pb run orders.yaml --allow-python vars.max_drop=0.95
```

The first run checks two rows. Europe drops from 8,200 orders to 820, below the minimum of 4,100. North America passes. The second run allows a 95% drop, so both regions pass and the publisher stays silent.

## Choose when to notify the team

The example computes the previous count before filtering to the latest date. Include one row per region and date. A new region with no previous count passes. A region missing entirely on the latest date has no row to check.

Adjust the step and the notification policy independently:

- `max_drop: 0.5` fails a row only when the drop exceeds 50%. An exact 50% drop passes.
- `thresholds.warning: 1` raises a warning when at least one row fails the check.
- `min_severity: warning` publishes one summary if any step reaches warning, error, or critical severity. Set it to `error` to suppress warnings.

Omit `extract_columns` to publish only the summary. To include a sample of failed Polars rows, select the columns explicitly and set `sample_size` on `PublishValidationFailure` (default `10`). If no extracts are available, the summary still goes out.

## Capture an email alert locally

The [bundled order example](https://github.com/Point72/ccflow/blob/main/ccflow/examples/pointblank/orders.yaml) uses `EmailPublisher` instead of `LogPublisher`. Install the mail dependencies and start an SMTP capture server in one terminal:

```bash
python -m pip install 'emails>=1.1.3' aiosmtpd
python -m aiosmtpd -n -l 127.0.0.1:8025
```

In a second terminal in the same environment, run:

```bash
python ccflow/examples/pointblank/__main__.py
python ccflow/examples/pointblank/__main__.py vars.max_drop=0.95
```

The [example runner](https://github.com/Point72/ccflow/blob/main/ccflow/examples/pointblank/__main__.py) calls Pointblank's `hydra_interrogate` and prints the JSON report. The capture server receives one message titled `[WARNING] Daily order ingestion` from the first run and none from the second. Stop the server with `Ctrl+C`.
