# Validate Data with Pointblank

The [order import example](https://github.com/Point72/ccflow/tree/main/ccflow/examples/pointblank) runs [Pointblank](https://posit-dev.github.io/pointblank/) checks on the output of a ccflow model for a given date. It sends one email when a check reaches warning severity. The models, checks and final action belong to the example. Installing ccflow does not register any Pointblank checks.

## Run the example

From the root of a ccflow checkout, install the example dependencies and start a local SMTP capture server. DuckDB is needed because the examples package also imports the TPC-H example.

```bash
python -m pip install . 'pointblank[hydra,pl]>=1.4' 'emails>=1.1.3' aiosmtpd duckdb
python -m aiosmtpd -n -l 127.0.0.1:8025
```

In a second terminal using the same environment, run:

```bash
python -m ccflow.examples.pointblank
```

The JSON report shows one failed check. Europe's order count fell from 8,200 to 820 on December 14, below the minimum of 4,100. The capture server receives one message titled `[WARNING] Daily order ingestion`.

Try a different threshold or date. Neither command sends an email:

```bash
python -m ccflow.examples.pointblank orders.max_drop=0.95
python -m ccflow.examples.pointblank context.date=2026-12-13
```

The first command allows a 95% drop. The second runs the checks on the first day in the sample, when no region has a previous count. Stop the server with `Ctrl+C`.

## Connect a model to a validation

Two files use Hydra syntax, but different programs load them. Only run trusted configurations and overrides: the example enables Python expressions and targets.

- **ccflow** loads [config.yaml](https://github.com/Point72/ccflow/blob/main/ccflow/examples/pointblank/config.yaml) into a `ModelRegistry`. The [runner](https://github.com/Point72/ccflow/blob/main/ccflow/examples/pointblank/__main__.py) calls `registry["orders_validation"](registry["context"])`.
- **Pointblank** reads [orders.yaml](https://github.com/Point72/ccflow/blob/main/ccflow/examples/pointblank/orders.yaml). The ccflow registry never loads this file. Its `tbl: null` is a placeholder for the frame supplied at runtime.

The registry entry refers to the source model and the validation by name:

```yaml
orders_validation:
  _target_: ccflow.examples.pointblank.models.OrderValidation
  source: orders
  validation: orders
```

`OrderValidation` calls `DailyOrders` with the same `DateContext` it received. `DailyOrders` computes each region's previous count before filtering to the requested date. It returns a `NarwhalsDataFrameResult`. The validation passes the underlying Polars frame to `hydra_interrogate` via `set_tbl`.

To ship a validation with your own model, package the YAML alongside the model and resolve its path there. The [example models](https://github.com/Point72/ccflow/blob/main/ccflow/examples/pointblank/models.py) map the local name `orders` to the adjacent `orders.yaml`. This works from any working directory. A relative `config` path passed directly to Pointblank's `ValidationModel` instead resolves from the process working directory. The example does not register a global validation name.

## Adapt the checks and alert

Start with Pointblank's built-in `col_vals_not_null` and `rows_distinct` steps. The first expands into one check for each of `region`, `date` and `orders`. The second requires a unique row per region and date. Two `col_vals_expr` steps then check that counts are positive and that each count meets the minimum derived by the source model. A missing previous observation skips only the comparison. An exact 50% drop passes with the default threshold.

Set `thresholds.warning` to the number of failed rows that should trigger a warning in a step. The example's `PublishValidationFailure` final action publishes one summary for the run when the highest severity reaches `min_severity`. Set `min_severity: error` to suppress warnings. The example treats checks that Pointblank could not evaluate, such as a comparison against a missing column, as errors.

To log a summary without sending email, replace `final_actions` in the Pointblank file with:

```yaml
final_actions:
  - _target_: ccflow.examples.pointblank.models.PublishValidationFailure
    min_severity: warning
    publisher:
      _target_: ccflow.publishers.LogPublisher
      level: warning
```

The summary contains no input rows by default. Set `extract_columns` to select fields and `sample_size` to limit the sample to distinct rows (default `10`). Each check contributes only the selected fields present in its extract. For example, `rows_distinct` returns the duplicate keys. If Pointblank cannot provide the active validation, the example logs a warning and still publishes the summary.
