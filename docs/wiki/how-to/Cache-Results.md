# Cache Results

Because `ccflow` schedules tasks with ordinary Python, a diamond-shaped dependency graph will call the same task more than once. This guide shows how to cache results to avoid redundant work, how to evaluate an explicit dependency graph, and how to write your own evaluator. It builds on [Defining Workflows](Defining-Workflows); the full evaluator catalog is in [Built-in Models](Built-in-Models#evaluators).

The examples use this model, which prints on each call so you can see when it actually runs:

```python
from ccflow import CallableModel, Flow, GenericResult, GenericContext, FlowOptionsOverride
from ccflow.evaluators import MemoryCacheEvaluator

class FibonacciModel(CallableModel):
    salt: int = 0

    @Flow.call
    def __call__(self, context: GenericContext[int]) -> GenericResult[int]:
        print(f"Calling model with {context}")
        if context.value <= 1:
            return context.value
        return self(context.value - 1).value + self(context.value - 2).value
```

## Enable in-memory caching

Caching is opt-in. Set `cacheable=True` and supply a `MemoryCacheEvaluator`, scoped with `FlowOptionsOverride`, so each `(model, context)` runs once:

```python
model = FibonacciModel()
evaluator = MemoryCacheEvaluator()
with FlowOptionsOverride(options={"cacheable": True, "evaluator": evaluator}):
    print(model(4))
#> Calling model with GenericContext[int](value=4)
#> Calling model with GenericContext[int](value=3)
#> Calling model with GenericContext[int](value=2)
#> Calling model with GenericContext[int](value=1)
#> Calling model with GenericContext[int](value=0)
#> GenericResult[int](value=3)
```

The redundant calls that plain evaluation would make are gone. Reusing the same evaluator keeps serving from the cache, even for a freshly constructed model with the same fields:

```python
model = FibonacciModel()
with FlowOptionsOverride(options={"cacheable": True, "evaluator": evaluator}):
    print(model(2))
#> GenericResult[int](value=1)
```

To keep a model out of the cache even when caching is on globally, mark it `volatile=True` in its `@Flow.call`.

The cache keeps every result for the life of the evaluator. If results are large, such as dataframes read by a few downstream models, set `maxsize` to keep only that many results; once full, the least recently used result is evicted:

```python
bounded_evaluator = MemoryCacheEvaluator(maxsize=8)
```

Models that should share a bounded cache must use the same evaluator instance.

## Understand cache invalidation

A model's fields are part of its cache key, so changing them invalidates the cache automatically:

```python
model = FibonacciModel(salt=1)
with FlowOptionsOverride(options={"cacheable": True, "evaluator": evaluator}):
    print(model(2))
#> Calling model with GenericContext[int](value=2)
#> ...
```

If a model's behavior depends on code *outside* the class body (a module-level helper or shared class), list those in `__ccflow_tokenizer_deps__` so the cache key changes when they change:

```python
def helper(x):
    return x + 1

class SharedLogic:
    def transform(self, x):
        return x * 2

class MyModel(CallableModel):
    __ccflow_tokenizer_deps__ = [helper, SharedLogic]
```

Wrapping a model in *transparent* evaluators (logging, timing) does not change its cache identity. For the full key-derivation rules, see [Built-in Models](Built-in-Models#how-cache-keys-are-built).

## Evaluate a dependency graph

To evaluate steps in an optimal order rather than Python's call order, declare dependencies explicitly with `@Flow.deps` and use the `GraphEvaluator`:

```python
class FibonacciDepsModel(FibonacciModel):
    @Flow.deps
    def __deps__(self, context: GenericContext[int]):
        if context.value <= 1:
            return []
        return [(self, [GenericContext[int](value=context.value - 2), GenericContext[int](value=context.value - 1)])]
```

`__deps__` returns a `GraphDepList` — for each model an evaluation depends on, the list of contexts it needs. Then combine the evaluators:

```python
from ccflow.evaluators import GraphEvaluator, MultiEvaluator

model = FibonacciDepsModel()
evaluator = MultiEvaluator(evaluators=[GraphEvaluator(), MemoryCacheEvaluator()])
with FlowOptionsOverride(options={"cacheable": True, "evaluator": evaluator}):
    print(model(4))
#> Calling model with GenericContext[int](value=0)
#> Calling model with GenericContext[int](value=1)
#> Calling model with GenericContext[int](value=2)
#> Calling model with GenericContext[int](value=3)
#> Calling model with GenericContext[int](value=4)
#> GenericResult[int](value=3)
```

Note the topological order (0, 1, 2, 3, 4), and that each node runs once. This is also the foundation for distributed evaluation.

Within one graph evaluation, when a node's `__call__` calls one of its declared dependencies again (as `FibonacciModel` does), the `GraphEvaluator` returns the result it already computed for that node instead of running it again, even when `cacheable` is off. Nodes marked `volatile` are never reused and recompute on every call. Those results are released when the evaluation finishes. Add a caching evaluator to reuse results across evaluations, or for calls that are not declared as dependencies.

## Write a custom evaluator

No library can provide every execution strategy, so evaluators are extensible. An evaluator is a model that takes a `ModelEvaluationContext` (which carries the model, context, function, and options) and returns a result. Override `is_transparent` to return `True` if it does not change the result (so caching ignores it):

```python
from ccflow import EvaluatorBase, ModelEvaluationContext, ResultType

class MyEvaluator(EvaluatorBase):
    def is_transparent(self, context: ModelEvaluationContext) -> bool:
        return True

    def __call__(self, context: ModelEvaluationContext) -> ResultType:
        print("Custom evaluator with options:", context.options)
        return context()

with FlowOptionsOverride(options={"cacheable": True, "evaluator": MyEvaluator()}):
    print(FibonacciModel()(0))
#> Custom evaluator with options: {'cacheable': True, 'type_': 'ccflow.callable.FlowOptions'}
#> Calling model with GenericContext[int](value=0)
#> GenericResult[int](value=0)
```

Custom evaluators can run models on other platforms (Dask, Ray, Spark), implement other caching backends (Redis, S3), or add batching and custom logging.

### Non-transparent wrappers under a `GraphEvaluator`

The example above is *transparent* — it returns `context()` unchanged. If instead your evaluator **reshapes, replaces, or publishes** the result (so `is_transparent` returns `False`), be careful when it runs alongside a `GraphEvaluator`. The graph re-drives the **same** evaluator stack for two extra kinds of invocation, and a wrapper that fires on every call misbehaves on both:

- **`__deps__` resolution.** To discover the graph, the model's `__deps__` is evaluated through the same stack. Its result is a `GraphDepList`, not a model result — reshaping logic (e.g. touching `.df`) crashes on it.
- **Dependency (child) evaluations.** Each child node is evaluated through the stack too. A wrapper that side-effects there will run on results it should not own, publishing more than once and changing cache identity so it no longer matches the true compute.

Gate on the function being evaluated so the wrapper only acts on a model's own `__call__`, never on `__deps__`:

```python
class PublishingEvaluator(EvaluatorBase):
    def is_transparent(self, context: ModelEvaluationContext) -> bool:
        return False

    def __call__(self, context: ModelEvaluationContext) -> ResultType:
        if context.fn != "__call__":
            return context()  # e.g. __deps__ resolution — pass straight through
        result = context()
        publish(result)       # reshape / publish only the real model result
        return result
```

The `fn` guard stops the `__deps__` crash. To also stop the wrapper from firing on **dependencies**, scope the override to the models it should act on rather than applying it globally — `FlowOptionsOverride(options=..., models=(root_model,))` (or `model_types=(...)`), exactly as in [Choose which models are retried](Retry-on-Failure#choose-which-models-are-retried). Scope alone is not enough: a model still re-drives *its own* `__deps__`, so the `fn == "__call__"` guard is always required. The built-in `DryRunEvaluator` (`ccflow/evaluators/dry_run.py`) is a worked example — it passes through on `__deps__` and uses a re-entry guard so it does not re-act on child drives during traversal.

## See also

- [Retry on Failure](Retry-on-Failure) — the retry evaluator and `RetryModel`.
- [Built-in Models](Built-in-Models#evaluators) — the full evaluator catalog and cache-key rules.
- [Defining Workflows](Defining-Workflows) — where `FlowOptions` and evaluators are introduced.
