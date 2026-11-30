import logging
from datetime import date
from unittest import TestCase

import pandas as pd
import pyarrow as pa
from pydantic import ValidationError

from ccflow import (
    CallableModel,
    DateContext,
    DateRangeContext,
    Evaluator,
    EvaluatorBase,
    Flow,
    FlowContext,
    FlowOptionsOverride,
    FromContext,
    GenericResult,
    ModelEvaluationContext,
    NullContext,
    TransparentModelEvaluationContext,
)
from ccflow.evaluators import (
    FallbackEvaluator,
    GraphEvaluator,
    LoggingEvaluator,
    MemoryCacheEvaluator,
    MultiEvaluator,
    cache_key,
    combine_evaluators,
    effective_cache_key,
    get_dependency_graph,
)

from .util import CircularModel, MyDateCallable, MyDateRangeCallable, MyRaisingCallable, NodeModel, ResultModel


class TestCombineEvaluator(TestCase):
    def test_combine_evaluators(self):
        evaluator1 = LoggingEvaluator(log_level=logging.DEBUG)
        evaluator2 = LoggingEvaluator(log_level=logging.INFO)
        evaluator3 = LoggingEvaluator(log_level=logging.WARNING)
        evaluator4 = LoggingEvaluator(log_level=logging.ERROR)
        self.assertIs(combine_evaluators(None, None), None)
        self.assertIs(combine_evaluators(evaluator1, None), evaluator1)
        self.assertIs(combine_evaluators(None, evaluator2), evaluator2)
        self.assertEqual(combine_evaluators(evaluator1, evaluator2), MultiEvaluator(evaluators=[evaluator1, evaluator2]))
        self.assertEqual(
            combine_evaluators(MultiEvaluator(evaluators=[evaluator1, evaluator2]), evaluator3),
            MultiEvaluator(evaluators=[evaluator1, evaluator2, evaluator3]),
        )
        self.assertEqual(
            combine_evaluators(evaluator1, MultiEvaluator(evaluators=[evaluator2, evaluator3])),
            MultiEvaluator(evaluators=[evaluator1, evaluator2, evaluator3]),
        )
        self.assertEqual(
            combine_evaluators(MultiEvaluator(evaluators=[evaluator1, evaluator2]), MultiEvaluator(evaluators=[evaluator3, evaluator4])),
            MultiEvaluator(evaluators=[evaluator1, evaluator2, evaluator3, evaluator4]),
        )

    def test_multi_evaluator(self):
        # Test that the pass-throughs work correctly
        evaluator1 = Evaluator()
        evaluator2 = Evaluator()
        m1 = MyDateCallable(offset=1)
        context = DateContext(date=date(2022, 1, 1))
        model_evaluation_context = ModelEvaluationContext(model=m1, context=context)
        multi_evaluator = MultiEvaluator(evaluators=[evaluator1, evaluator2])
        self.assertEqual(multi_evaluator(model_evaluation_context), m1(context))

        deps_model_context = ModelEvaluationContext(model=m1, context=context, fn="__deps__")
        self.assertEqual(multi_evaluator(deps_model_context), m1.__deps__(context))
        self.assertEqual(multi_evaluator.__deps__(model_evaluation_context), m1.__deps__(context))

    def test_fallback_evaluator(self):
        evaluator1 = LoggingEvaluator(log_level=logging.DEBUG)
        evaluator2 = LoggingEvaluator(log_level=logging.INFO)
        fallback_evaluator = FallbackEvaluator(evaluators=[evaluator1, evaluator2])
        m1 = MyDateCallable(offset=1)
        context = DateContext(date=date(2022, 1, 1))
        model_evaluation_context = ModelEvaluationContext(model=m1, context=context)
        with self.assertLogs(level=logging.INFO) as log:
            logging.getLogger().info("just one")
            out = fallback_evaluator(model_evaluation_context)
            self.assertEqual(len(log.output), 1)
            self.assertEqual(len(log.records), 1)
        self.assertEqual(out, m1(context))

        # Corrupt evaluator 1 so it raises when run
        evaluator1_raise = evaluator1.model_copy(update={"log_level": "garbage"})
        fallback_evaluator = FallbackEvaluator(evaluators=[evaluator1_raise, evaluator2])
        self.assertRaises(Exception, evaluator1_raise, model_evaluation_context)  # noqa: B017
        with self.assertLogs(level=logging.INFO) as captured:
            out = fallback_evaluator(model_evaluation_context)
        self.assertEqual(out, m1(context))
        self.assertIn(f"Evaluator {evaluator1_raise} failed", captured.records[0].getMessage())
        self.assertEqual(captured.records[0].levelname, "ERROR")
        self.assertEqual(len(captured.records), 1 + 3)


class TestLoggingEvaluator(TestCase):
    def test_validation(self):
        self.assertEqual(LoggingEvaluator(log_level=logging.INFO).log_level, logging.INFO)
        self.assertEqual(LoggingEvaluator(log_level="INFO").log_level, logging.INFO)
        self.assertEqual(LoggingEvaluator(log_level="info").log_level, logging.INFO)
        self.assertRaises(ValueError, LoggingEvaluator, log_level="foo")

    def test_logging(self):
        m1 = MyDateCallable(offset=1)
        context = DateContext(date=date(2022, 1, 1))
        model_evaluation_context = ModelEvaluationContext(model=m1, context=context)
        evaluator = LoggingEvaluator(log_level=logging.INFO)
        with self.assertLogs(level=logging.INFO) as captured:
            evaluator(model_evaluation_context)
            evaluator(model_evaluation_context)
        self.assertEqual(len(captured.records), 6)
        for i in range(6):
            self.assertEqual(captured.records[i].levelno, logging.INFO)
        self.assertIn("Start evaluation of __call__", captured.records[0].getMessage())
        self.assertIn("MyDateCallable", captured.records[1].getMessage())
        self.assertIn("End evaluation of __call__", captured.records[2].getMessage())
        self.assertIn("time elapsed", captured.records[2].getMessage())

    def test_logging_deps(self):
        m1 = MyDateCallable(offset=1)
        context = DateContext(date=date(2022, 1, 1))
        model_evaluation_context = ModelEvaluationContext(model=m1, context=context)
        evaluator = LoggingEvaluator(log_level=logging.INFO)
        with self.assertLogs(level=logging.INFO) as captured:
            evaluator.__deps__(model_evaluation_context)
            evaluator.__deps__(model_evaluation_context)
        self.assertEqual(len(captured.records), 6)
        for i in range(6):
            self.assertEqual(captured.records[i].levelno, logging.INFO)
        self.assertIn("Start evaluation of __deps__", captured.records[0].getMessage())
        self.assertIn("MyDateCallable", captured.records[1].getMessage())
        self.assertIn("End evaluation of __deps__", captured.records[2].getMessage())
        self.assertIn("time elapsed", captured.records[2].getMessage())

    def test_logging_exception(self):
        """Test that even when an evaluation fails, both start and end still get logged."""
        m1 = MyRaisingCallable(offset=1)
        context = DateContext(date=date(2022, 1, 1))
        model_evaluation_context = ModelEvaluationContext(model=m1, context=context)
        evaluator = LoggingEvaluator(log_level=logging.INFO)
        with self.assertLogs(level=logging.INFO) as captured:
            self.assertRaises(ValueError, evaluator, model_evaluation_context)

        self.assertEqual(len(captured.records), 3)
        for i in range(3):
            self.assertEqual(captured.records[i].levelno, logging.INFO)
        self.assertIn("Start evaluation of __call__", captured.records[0].getMessage())
        self.assertIn("MyRaisingCallable", captured.records[1].getMessage())
        self.assertIn("End evaluation of __call__", captured.records[2].getMessage())
        self.assertIn("time elapsed", captured.records[2].getMessage())

    def test_verbose(self):
        m1 = MyDateCallable(offset=1)
        context = DateContext(date=date(2022, 1, 1))
        model_evaluation_context = ModelEvaluationContext(model=m1, context=context)
        evaluator = LoggingEvaluator(log_level=logging.INFO, verbose=False)
        with self.assertLogs(level=logging.INFO) as captured:
            evaluator(model_evaluation_context)
            evaluator(model_evaluation_context)
        self.assertEqual(len(captured.records), 4)
        for i in range(4):
            self.assertEqual(captured.records[i].levelno, logging.INFO)
        self.assertIn("Start evaluation of __call__", captured.records[0].getMessage())
        self.assertIn("End evaluation of __call__", captured.records[1].getMessage())
        self.assertIn("time elapsed", captured.records[1].getMessage())

    def test_log_result(self):
        m1 = MyDateCallable(offset=1)
        context = DateContext(date=date(2022, 1, 1))
        model_evaluation_context = ModelEvaluationContext(model=m1, context=context)
        evaluator = LoggingEvaluator(log_level=logging.INFO, verbose=False, log_result=True)
        with self.assertLogs(level=logging.INFO) as captured:
            evaluator(model_evaluation_context)
        self.assertEqual(len(captured.records), 3)
        for i in range(3):
            self.assertEqual(captured.records[i].levelno, logging.INFO)
        self.assertIn("Start evaluation of __call__", captured.records[0].getMessage())
        self.assertIn("Result of __call__", captured.records[1].getMessage())
        self.assertIn("End evaluation of __call__", captured.records[2].getMessage())
        self.assertIn("time elapsed", captured.records[2].getMessage())

    def test_log_result_arrow(self):
        m1 = ResultModel(result=pa.table({"col1": [1, 2], "col2": [3, 4]}))
        context = NullContext()
        model_evaluation_context = ModelEvaluationContext(model=m1, context=context)
        evaluator = LoggingEvaluator(
            log_level=logging.INFO,
            verbose=False,
            log_result=True,
            format_config={"arrow_as_polars": True, "polars_config": {"tbl_width_chars": 160}, "pandas_config": {"display.width": 160}},
        )
        with self.assertLogs(level=logging.INFO) as captured:
            evaluator(model_evaluation_context)
        self.assertEqual(len(captured.records), 3)
        for i in range(3):
            self.assertEqual(captured.records[i].levelno, logging.INFO)
        self.assertIn("Start evaluation of __call__", captured.records[0].getMessage())
        self.assertIn("Result of __call__", captured.records[1].getMessage())
        self.assertIn("'value': shape: (2, 2)", captured.records[1].getMessage())  # This should come from polars formatting of the table
        self.assertIn("End evaluation of __call__", captured.records[2].getMessage())
        self.assertIn("time elapsed", captured.records[2].getMessage())

    def test_logging_options_nested(self):
        m1 = MyDateCallable(offset=1)
        context = DateContext(date=date(2022, 1, 1))
        # Test that the logging options are applied even when the logging evaluator is nested in a Multi evaluator
        with (
            FlowOptionsOverride(options={"evaluator": MultiEvaluator(evaluators=[LoggingEvaluator()]), "log_level": logging.INFO}),
            self.assertLogs(level=logging.INFO) as captured,
        ):
            m1(context)
            m1(context)
        self.assertEqual(len(captured.records), 6)
        for i in range(6):
            self.assertEqual(captured.records[i].levelno, logging.INFO)
        self.assertIn("Start evaluation of __call__", captured.records[0].getMessage())
        self.assertIn("MyDateCallable", captured.records[1].getMessage())
        self.assertIn("End evaluation of __call__", captured.records[2].getMessage())
        self.assertIn("time elapsed", captured.records[2].getMessage())


class SubContext(DateContext):
    pass


class SubMyDateCallable(MyDateCallable):
    pass


class TestCacheKey(TestCase):
    def test_context(self):
        context = DateContext(date=date(2022, 1, 1))
        context2 = DateContext(date=date(2022, 1, 1))
        context3 = DateContext(date=date(2022, 1, 2))
        assert cache_key(context) == cache_key(context2)
        assert cache_key(context) != cache_key(context3)

        subcontext = SubContext(date=date(2022, 1, 1))
        assert cache_key(subcontext) != cache_key(context)

    def test_model(self):
        any = {
            "a": [1, 2, set(), float("nan")],
            "b": pd.DataFrame(data=100.0, columns=["a", "b"], index=[1, 2, 3]),
            "c": MyDateCallable(offset=-1),
        }
        m1 = MyDateCallable(offset=1, any=any)
        m2 = MyDateCallable(offset=1, any=any)
        assert cache_key(m1) == cache_key(m2)
        m3 = SubMyDateCallable(offset=1, any=any)
        assert cache_key(m3) != cache_key(m1)

    def test_model_evaluation_context(self):
        c1 = DateContext(date=date(2022, 1, 1))
        c2 = DateContext(date=date(2022, 1, 1))
        m1 = MyDateCallable(offset=1)
        m2 = MyDateCallable(offset=1)
        m3 = SubMyDateCallable(offset=1)
        mec1 = ModelEvaluationContext(model=m1, context=c1)
        mec2 = ModelEvaluationContext(model=m2, context=c2)
        mec3 = ModelEvaluationContext(model=m3, context=c1)
        assert cache_key(mec1) == cache_key(mec2)
        assert cache_key(mec3) != cache_key(mec1)

    def test_transparent_mec_stripped(self):
        """TransparentModelEvaluationContext layers are stripped from cache keys."""
        m = MyDateCallable(offset=1)
        ctx = DateContext(date=date(2022, 1, 1))
        inner = ModelEvaluationContext(model=m, context=ctx)
        wrapped = TransparentModelEvaluationContext(model=LoggingEvaluator(), context=inner)
        assert cache_key(inner) == cache_key(wrapped)

    def test_opaque_mec_preserved(self):
        """Non-transparent MEC layers produce different cache keys."""

        class OpaqueEval(EvaluatorBase):
            def __call__(self, context: ModelEvaluationContext):
                return context()

        m = MyDateCallable(offset=1)
        ctx = DateContext(date=date(2022, 1, 1))
        inner = ModelEvaluationContext(model=m, context=ctx)
        wrapped = ModelEvaluationContext(model=OpaqueEval(), context=inner)
        assert cache_key(inner) != cache_key(wrapped)

    def test_stacked_transparent_stripped(self):
        """Multiple stacked TransparentMEC layers are all stripped."""
        m = MyDateCallable(offset=1)
        ctx = DateContext(date=date(2022, 1, 1))
        inner = ModelEvaluationContext(model=m, context=ctx)
        layer1 = TransparentModelEvaluationContext(model=LoggingEvaluator(), context=inner)
        layer2 = TransparentModelEvaluationContext(model=MemoryCacheEvaluator(), context=layer1)
        assert cache_key(inner) == cache_key(layer2)

    def test_sandwich_transparent_between_opaque(self):
        """Transparent layer sandwiched between opaque layers is stripped, opaques preserved."""

        class OpaqueEval(EvaluatorBase):
            tag: str = "default"

            def __call__(self, context: ModelEvaluationContext):
                return context()

        m = MyDateCallable(offset=1)
        ctx = DateContext(date=date(2022, 1, 1))
        inner = ModelEvaluationContext(model=m, context=ctx)
        opaque1 = ModelEvaluationContext(model=OpaqueEval(tag="inner"), context=inner)
        transparent = TransparentModelEvaluationContext(model=LoggingEvaluator(), context=opaque1)
        opaque2 = ModelEvaluationContext(model=OpaqueEval(tag="outer"), context=transparent)
        # Both opaque evaluators should be in the key; the transparent one should not
        assert cache_key(opaque2) != cache_key(inner)
        # Same sandwich should give consistent keys
        opaque2b = ModelEvaluationContext(
            model=OpaqueEval(tag="outer"),
            context=TransparentModelEvaluationContext(
                model=LoggingEvaluator(), context=ModelEvaluationContext(model=OpaqueEval(tag="inner"), context=inner)
            ),
        )
        assert cache_key(opaque2) == cache_key(opaque2b)

    def test_opaque_mec_order_preserved(self):
        """Non-transparent evaluator wrapper order is identity-significant."""

        class OpaqueEval(EvaluatorBase):
            tag: str

            def __call__(self, context: ModelEvaluationContext):
                return context()

        m = MyDateCallable(offset=1)
        ctx = DateContext(date=date(2022, 1, 1))
        inner = ModelEvaluationContext(model=m, context=ctx)

        inner_then_outer = ModelEvaluationContext(
            model=OpaqueEval(tag="outer"),
            context=ModelEvaluationContext(model=OpaqueEval(tag="inner"), context=inner),
        )
        outer_then_inner = ModelEvaluationContext(
            model=OpaqueEval(tag="inner"),
            context=ModelEvaluationContext(model=OpaqueEval(tag="outer"), context=inner),
        )

        assert cache_key(inner_then_outer) != cache_key(outer_then_inner)

    def test_fn_deps_preserved_through_transparent(self):
        """fn='__deps__' is preserved when walking through transparent layers."""
        m = MyDateCallable(offset=1)
        ctx = DateContext(date=date(2022, 1, 1))
        inner = ModelEvaluationContext(model=m, context=ctx, fn="__deps__")
        wrapped = TransparentModelEvaluationContext(model=LoggingEvaluator(), context=inner)
        # Both should produce the same key, and it should differ from __call__
        assert cache_key(inner) == cache_key(wrapped)
        call_inner = ModelEvaluationContext(model=m, context=ctx, fn="__call__")
        assert cache_key(inner) != cache_key(call_inner)


class TestMemoryCacheEvaluator(TestCase):
    def test_basic(self):
        m1 = MyDateCallable(offset=1)
        evaluator = MemoryCacheEvaluator()
        context = DateContext(date=date(2022, 1, 1))
        model_evaluation_context = ModelEvaluationContext(model=m1, context=context, options={"cacheable": True})

        out = evaluator(model_evaluation_context)
        target = {evaluator.key(model_evaluation_context): out}
        self.assertEqual(evaluator.cache, target)
        ids = {evaluator.key(model_evaluation_context): model_evaluation_context}
        self.assertEqual(evaluator.ids, ids)

        context = DateContext(date=date(2022, 1, 2))
        model_evaluation_context = ModelEvaluationContext(model=m1, context=context, options={"cacheable": True})
        out2 = evaluator(model_evaluation_context)
        target[evaluator.key(model_evaluation_context)] = out2
        self.assertEqual(evaluator.cache, target)
        ids[evaluator.key(model_evaluation_context)] = model_evaluation_context
        self.assertEqual(evaluator.ids, ids)

        context = DateContext(date=date(2022, 1, 3))
        model_evaluation_context = ModelEvaluationContext(model=m1, context=context, options={"cacheable": True, "volatile": True})
        evaluator(model_evaluation_context)
        key = evaluator.key(model_evaluation_context)
        self.assertNotIn(key, evaluator.cache)
        self.assertNotIn(key, evaluator.ids)

        context = DateContext(date=date(2022, 1, 4))
        model_evaluation_context = ModelEvaluationContext(model=m1, context=context, options={"cacheable": False})
        evaluator(model_evaluation_context)
        key = evaluator.key(model_evaluation_context)
        self.assertNotIn(key, evaluator.cache)
        self.assertNotIn(key, evaluator.ids)

    def test_plain_callable_key_matches_public_cache_key(self):
        """Existing CallableModels stay on the structural cache-key path."""
        m1 = MyDateCallable(offset=1)
        evaluator = MemoryCacheEvaluator()
        context = DateContext(date=date(2022, 1, 1))
        model_evaluation_context = ModelEvaluationContext(model=m1, context=context, options={"cacheable": True})

        self.assertEqual(evaluator.key(model_evaluation_context), cache_key(model_evaluation_context))
        self.assertEqual(evaluator.key(model_evaluation_context), cache_key(model_evaluation_context, effective=True))

    def test_plain_callable_key_fallback_does_not_log(self):
        """Normal opt-out from effective identity should stay quiet."""
        m1 = MyDateCallable(offset=1)
        evaluator = MemoryCacheEvaluator()
        context = DateContext(date=date(2022, 1, 1))
        model_evaluation_context = ModelEvaluationContext(model=m1, context=context, options={"cacheable": True})

        with self.assertNoLogs("ccflow.evaluators.common", level="DEBUG"):
            self.assertEqual(evaluator.key(model_evaluation_context), cache_key(model_evaluation_context))

    def test_effective_key_identity_errors_propagate(self):
        """Unexpected effective-identity failures should not be hidden by structural fallback."""

        class BadIdentityCallable(MyDateCallable):
            def _evaluation_identity_payload(self, context):
                raise ValueError("identity broke")

        m1 = BadIdentityCallable(offset=1)
        evaluator = MemoryCacheEvaluator()
        context = DateContext(date=date(2022, 1, 1))
        model_evaluation_context = ModelEvaluationContext(model=m1, context=context, options={"cacheable": True})

        with self.assertRaisesRegex(ValueError, "identity broke"):
            evaluator.key(model_evaluation_context)

    def test_plain_callable_deps_key_matches_public_cache_key(self):
        """Non-__call__ evaluations stay structural."""
        m1 = MyDateCallable(offset=1)
        evaluator = MemoryCacheEvaluator()
        context = DateContext(date=date(2022, 1, 1))
        model_evaluation_context = ModelEvaluationContext(model=m1, context=context, fn="__deps__", options={"cacheable": True})

        self.assertEqual(evaluator.key(model_evaluation_context), cache_key(model_evaluation_context))
        self.assertEqual(evaluator.key(model_evaluation_context), cache_key(model_evaluation_context, effective=True))

    def test_caching(self):
        # Create some hard-to hash structure with all kinds of custom types
        # We will put this on the callable to make sure caching still works
        # It is a stress-test of the implementation of MemoryCacheEvaluator.key
        any = {
            "a": [1, 2, set(), float("nan")],
            "b": pd.DataFrame(data=100.0, columns=["a", "b"], index=[1, 2, 3]),
            "c": MyDateCallable(offset=-1),
        }
        m1 = MyDateCallable(offset=1, any=any)
        m2 = MyDateCallable(offset=1, any=any)
        m3 = MyDateRangeCallable(model1=m1, model2=m2)

        # Apply logging first, then apply the memory cache on top
        # (i.e. only calls to the original model will be logged)
        evaluators = [LoggingEvaluator(log_level=logging.INFO), MemoryCacheEvaluator()]
        evaluator = MultiEvaluator(evaluators=evaluators)
        context = DateRangeContext(start_date=date(2022, 1, 1), end_date=date(2022, 1, 3))
        # We apply this evaluator to all the call functions via the decorator
        with FlowOptionsOverride(options={"evaluator": evaluator, "cacheable": True}), self.assertLogs(level=logging.INFO) as captured:
            out = m3(context)
            self.assertEqual(out.x, 18)
        # Without caching, there would be 3+3+1=7 calls, but some of these can be re-used,
        # so there should be only 3+1=4 calls
        start_records = [r.getMessage() for r in captured.records if "Start evaluation of __call__" in r.getMessage()]
        self.assertEqual(len(start_records), 4)

    def test_caching_of_deps(self):
        any = {
            "a": [1, 2],
            "c": MyDateCallable(offset=-1),
        }
        m1 = MyDateCallable(offset=1, any=any)
        m2 = MyDateCallable(offset=1, any=any)
        m3 = MyDateRangeCallable(model1=m1, model2=m2)

        # Apply logging first, then apply the memory cache on top
        # (i.e. only calls to the original model will be logged)
        evaluators = [LoggingEvaluator(log_level=logging.INFO), MemoryCacheEvaluator()]
        evaluator = MultiEvaluator(evaluators=evaluators)
        context = DateRangeContext(start_date=date(2022, 1, 1), end_date=date(2022, 1, 3))
        target_deps = m3.__deps__(context)
        with FlowOptionsOverride(options={"evaluator": evaluator, "cacheable": True}), self.assertLogs(level=logging.INFO) as captured:
            out = m3.__deps__(context)
            self.assertEqual(out, target_deps)
            out = m3.__deps__(context)
        # Without caching, there would be 2 calls, but there should only be 1
        start_records = [r.getMessage() for r in captured.records if "Start evaluation of __deps__" in r.getMessage()]
        self.assertEqual(len(start_records), 1)

    def test_decorator_volatile(self):
        m1 = MyDateCallable(offset=1)
        # Even though we specify cacheable=True, the volatile=True flag on current_time takes precedence.
        with (
            FlowOptionsOverride(options={"evaluator": MemoryCacheEvaluator(), "cacheable": True}),
            self.assertLogs(level=logging.INFO) as captured,
        ):
            out1 = m1.current_time(DateContext(date=date(2022, 1, 1)))
            out2 = m1.current_time(DateContext(date=date(2022, 1, 1)))
            self.assertGreater(out2, out1)
        self.assertEqual(len(captured.records), 2)

    def test_cache_key_stable_across_evaluators(self):
        """Cache keys should not change when wrapping with non-caching evaluators (e.g. LoggingEvaluator)."""
        m1 = MyDateCallable(offset=1)
        cache = MemoryCacheEvaluator()
        ctx = DateContext(date=date(2022, 1, 1))

        # First call: cache evaluator only
        with FlowOptionsOverride(options={"evaluator": cache, "cacheable": True}):
            out1 = m1(ctx)
        self.assertEqual(len(cache.cache), 1)

        # Second call: LoggingEvaluator + same cache evaluator
        wrapped = combine_evaluators(LoggingEvaluator(), cache)
        with FlowOptionsOverride(options={"evaluator": wrapped, "cacheable": True}):
            out2 = m1(ctx)
        # Should still be only 1 cache entry (same key, cache hit)
        self.assertEqual(len(cache.cache), 1)
        self.assertEqual(out1, out2)

    def test_cache_key_differs_with_nontransparent_evaluator(self):
        """Cache keys should differ when a non-transparent evaluator is in the chain."""

        class OpaqueEvaluator(EvaluatorBase):
            """A dummy evaluator that is NOT transparent."""

            def __call__(self, context: ModelEvaluationContext):
                return context()

        m1 = MyDateCallable(offset=1)
        cache = MemoryCacheEvaluator()
        ctx = DateContext(date=date(2022, 1, 1))

        # First call: cache evaluator only
        with FlowOptionsOverride(options={"evaluator": cache, "cacheable": True}):
            m1(ctx)
        self.assertEqual(len(cache.cache), 1)

        # Second call: OpaqueEvaluator + same cache evaluator
        wrapped = combine_evaluators(OpaqueEvaluator(), cache)
        with FlowOptionsOverride(options={"evaluator": wrapped, "cacheable": True}):
            m1(ctx)
        # OpaqueEvaluator is not transparent, so cache key should differ
        self.assertEqual(len(cache.cache), 2)

    def test_cache_key_differs_with_fallback_opaque_child(self):
        """FallbackEvaluator with opaque child should produce different cache key."""

        class OpaqueEvaluator(EvaluatorBase):
            def __call__(self, context: ModelEvaluationContext):
                return context()

        m1 = MyDateCallable(offset=1)
        cache = MemoryCacheEvaluator()
        ctx = DateContext(date=date(2022, 1, 1))

        # First call: cache evaluator only
        with FlowOptionsOverride(options={"evaluator": cache, "cacheable": True}):
            m1(ctx)
        self.assertEqual(len(cache.cache), 1)

        # Second call: FallbackEvaluator(OpaqueEvaluator) + cache
        fallback = FallbackEvaluator(evaluators=[OpaqueEvaluator()])
        wrapped = combine_evaluators(fallback, cache)
        with FlowOptionsOverride(options={"evaluator": wrapped, "cacheable": True}):
            m1(ctx)
        # FallbackEvaluator is not transparent, so cache key should differ
        self.assertEqual(len(cache.cache), 2)

    def test_maxsize_evicts_least_recently_used(self):
        NodeModel._calls.clear()
        model = NodeModel(meta={"name": "n"})
        evaluator = MemoryCacheEvaluator(maxsize=2)
        with FlowOptionsOverride(options={"evaluator": evaluator, "cacheable": True}):
            for day in (1, 2, 1, 3, 1, 2):
                model(DateContext(date=date(2022, 1, day)))
                self.assertLessEqual(len(evaluator.cache), 2)
        self.assertEqual([d.day for _, d in NodeModel._calls], [1, 2, 3, 2])

    def test_maxsize_evicts_ids(self):
        evaluator = MemoryCacheEvaluator(maxsize=2)
        with FlowOptionsOverride(options={"evaluator": evaluator, "cacheable": True}):
            for day in (1, 2, 3):
                MyDateCallable(offset=1)(DateContext(date=date(2022, 1, day)))
            with self.assertRaises(ValueError):
                MyRaisingCallable(offset=1)(DateContext(date=date(2022, 1, 4)))
        self.assertEqual(len(evaluator.cache), 2)
        self.assertEqual(evaluator.ids.keys(), evaluator.cache.keys())

    def test_maxsize_none_is_unbounded(self):
        evaluator = MemoryCacheEvaluator()
        self.assertIsNone(evaluator.maxsize)
        with FlowOptionsOverride(options={"evaluator": evaluator, "cacheable": True}):
            for day in range(1, 21):
                MyDateCallable(offset=1)(DateContext(date=date(2022, 1, day)))
        self.assertEqual(len(evaluator.cache), 20)
        self.assertEqual(len(evaluator.ids), 20)

    def test_maxsize_must_be_positive(self):
        for maxsize in (0, -1):
            with self.assertRaises(ValidationError):
                MemoryCacheEvaluator(maxsize=maxsize)

    def test_maxsize_shared_between_models(self):
        NodeModel._calls.clear()
        evaluator = MemoryCacheEvaluator(maxsize=2)
        options = {"evaluator": evaluator, "cacheable": True}
        a = NodeModel(meta={"name": "a", "options": options})
        b = NodeModel(meta={"name": "b", "options": options})
        context = DateContext(date=date(2022, 1, 1))
        for model in (a, b, a, b):
            model(context)
        self.assertEqual(len(evaluator.cache), 2)
        b2 = NodeModel(meta={"name": "b2", "options": options})
        for model in (b2, b, a):
            model(context)
        self.assertEqual([name for name, _ in NodeModel._calls], ["a", "b", "b2", "a"])


class TestGraphDeps(TestCase):
    def test_graph_deps_diamond(self):
        n0 = NodeModel(meta={"name": "n0"})
        n1 = NodeModel(meta={"name": "n1"}, deps_model=[n0])
        n2 = NodeModel(meta={"name": "n2"}, deps_model=[n0])
        root = NodeModel(meta={"name": "n3"}, deps_model=[n1, n2])
        context = DateContext(date=date(2022, 1, 1))
        graph = get_dependency_graph(ModelEvaluationContext(model=root, context=context))
        self.assertEqual(graph.ids.keys(), graph.graph.keys())
        self.assertEqual(len(graph.ids), 4)
        for k, v in graph.ids.items():
            if v.model.meta.name == "n3":
                self.assertEqual({graph.ids[dep_key].context.model.meta.name for dep_key in graph.graph[k]}, {"n1", "n2"})
            elif v.model.meta.name in ("n1", "n2"):
                self.assertEqual({graph.ids[dep_key].context.model.meta.name for dep_key in graph.graph[k]}, {"n0"})
            elif v.model.meta.name == "n0":
                self.assertEqual({graph.ids[dep_key].context.model.meta.name for dep_key in graph.graph[k]}, set())

    def test_plain_callable_graph_keys_match_public_cache_key(self):
        """Dependency graphs for ordinary CallableModels keep structural keys."""
        n0 = NodeModel(meta={"name": "n0"})
        n1 = NodeModel(meta={"name": "n1"}, deps_model=[n0])
        n2 = NodeModel(meta={"name": "n2"}, deps_model=[n0])
        root = NodeModel(meta={"name": "n3"}, deps_model=[n1, n2])
        context = DateContext(date=date(2022, 1, 1))

        graph = get_dependency_graph(ModelEvaluationContext(model=root, context=context))

        for key, evaluation_context in graph.ids.items():
            self.assertEqual(key, cache_key(evaluation_context))
        self.assertEqual(graph.root_id, cache_key(ModelEvaluationContext(model=root, context=context)))

    def test_plain_callable_graph_deduplicates_equal_models_by_key(self):
        """Ordinary graph traversal deduplicates structurally equal nodes by key."""
        leaf1 = NodeModel(meta={"name": "leaf"})
        leaf2 = NodeModel(meta={"name": "leaf"})
        root = NodeModel(meta={"name": "root"}, deps_model=[leaf1, leaf2])
        context = DateContext(date=date(2022, 1, 1))

        NodeModel._deps_calls = []
        graph = get_dependency_graph(ModelEvaluationContext(model=root, context=context))

        self.assertEqual(NodeModel._deps_calls, [("root", date(2022, 1, 1)), ("leaf", date(2022, 1, 1))])
        self.assertEqual(len(graph.ids), 2)
        self.assertEqual(graph.ids.keys(), graph.graph.keys())

    def test_graph_deps_circular(self):
        root = CircularModel()
        context = DateContext(date=date(2022, 1, 1))
        graph = get_dependency_graph(root.__call__.get_evaluation_context(root, context))
        self.assertEqual(len(graph.graph), 1)
        key = next(iter(graph.graph.keys()))
        self.assertEqual(graph.graph[key], {key})


class TestGraphEvaluator(TestCase):
    def test_graph_evaluator_basic(self):
        n0 = NodeModel(meta={"name": "n0"})
        n1 = NodeModel(meta={"name": "n1"})
        n2 = NodeModel(meta={"name": "n2"}, deps_model=[n0, n1])
        context = DateContext(date=date(2022, 1, 1))

        NodeModel._calls = []
        NodeModel._deps_calls = []
        n2(context)
        original_calls = NodeModel._calls
        self.assertEqual(NodeModel._deps_calls, [])

        # We apply this evaluator to all the call functions via the decorator
        evaluator = GraphEvaluator()
        NodeModel._calls = []
        with FlowOptionsOverride(options={"evaluator": evaluator}):
            self.assertTrue(n2(context).value)
        graph_calls = NodeModel._calls
        deps_calls = NodeModel._deps_calls

        self.assertEqual(deps_calls, [("n2", date(2022, 1, 1)), ("n0", date(2022, 1, 1)), ("n1", date(2022, 1, 1))])
        self.assertEqual(original_calls, [("n2", date(2022, 1, 1))])
        self.assertEqual(len(graph_calls), 3)
        self.assertEqual(graph_calls[-1], ("n2", date(2022, 1, 1)))
        self.assertIn(("n0", date(2022, 1, 1)), graph_calls[:2])
        self.assertIn(("n1", date(2022, 1, 1)), graph_calls[:2])

    def test_graph_evaluator_root_id_uses_built_graph_key(self):
        calls = 0

        @Flow.context_transform
        def bump(seed: FromContext[int]) -> int:
            nonlocal calls
            calls += 1
            return seed + calls

        @Flow.model
        def add(a: FromContext[int]) -> int:
            return a

        model = add().flow.with_context(a=bump())
        graph = get_dependency_graph(model.__call__.get_evaluation_context(model, FlowContext(seed=10)))
        result = model.flow.compute(FlowContext(seed=10), _options={"evaluator": GraphEvaluator()})

        self.assertIn(graph.root_id, graph.ids)
        self.assertIsNotNone(result)
        self.assertGreater(result.value, 10)

    def test_graph_evaluator_diamond(self):
        n0 = NodeModel(meta={"name": "n0"})
        n1 = NodeModel(meta={"name": "n1"}, deps_model=[n0])
        n2 = NodeModel(meta={"name": "n2"}, deps_model=[n0])
        root = NodeModel(meta={"name": "n3"}, deps_model=[n1, n2])
        context = DateContext(date=date(2022, 1, 1))

        NodeModel._calls = []
        NodeModel._deps_calls = []
        root(context)
        original_calls = NodeModel._calls
        self.assertEqual(NodeModel._deps_calls, [])

        # We apply this evaluator to the root model only (as we don't need each model to be sorting its dependencies)
        evaluator = GraphEvaluator()
        NodeModel._calls = []
        with FlowOptionsOverride(options={"evaluator": evaluator}):
            root(context)
        graph_calls = NodeModel._calls
        deps_calls = NodeModel._deps_calls

        self.assertEqual(
            deps_calls,
            [("n3", date(2022, 1, 1)), ("n1", date(2022, 1, 1)), ("n0", date(2022, 1, 1)), ("n2", date(2022, 1, 1))],
        )
        self.assertEqual(original_calls, [("n3", date(2022, 1, 1))])
        self.assertEqual(len(graph_calls), 4)
        self.assertEqual(graph_calls[0], ("n0", date(2022, 1, 1)))
        self.assertEqual(graph_calls[-1], ("n3", date(2022, 1, 1)))
        self.assertIn(("n1", date(2022, 1, 1)), graph_calls[1:3])
        self.assertIn(("n2", date(2022, 1, 1)), graph_calls[1:3])

    def test_graph_evaluator_cache(self):
        """Test that stacking the graph evaluator with caching/logging works as expected."""
        n0 = NodeModel(meta={"name": "n0"}, run_deps=True)
        n1 = NodeModel(meta={"name": "n1"}, deps_model=[n0], run_deps=True)
        n2 = NodeModel(meta={"name": "n2"}, deps_model=[n0], run_deps=True)
        root = NodeModel(meta={"name": "n3"}, deps_model=[n1, n2], run_deps=True)
        context = DateContext(date=date(2022, 1, 1))

        evaluators = [LoggingEvaluator(log_level=logging.INFO), MemoryCacheEvaluator(), GraphEvaluator()]
        evaluator = MultiEvaluator(evaluators=evaluators)

        # We apply this evaluator to the root model only (as we don't need each model to be sorting its dependencies)
        NodeModel._calls = []
        NodeModel._deps_calls = []
        with FlowOptionsOverride(options={"evaluator": evaluator, "cacheable": True}), self.assertLogs(level=logging.INFO) as captured:
            root(context)
        graph_calls = NodeModel._calls
        deps_calls = NodeModel._deps_calls

        self.assertEqual(len(deps_calls), 4)
        self.assertEqual(deps_calls, [("n3", date(2022, 1, 1)), ("n1", date(2022, 1, 1)), ("n0", date(2022, 1, 1)), ("n2", date(2022, 1, 1))])

        self.assertEqual(len(graph_calls), 4)
        self.assertEqual(graph_calls[0], ("n0", date(2022, 1, 1)))
        self.assertEqual(graph_calls[-1], ("n3", date(2022, 1, 1)))
        self.assertIn(("n1", date(2022, 1, 1)), graph_calls[1:3])
        self.assertIn(("n2", date(2022, 1, 1)), graph_calls[1:3])

        self.assertEqual(len(captured.records), (4 + 4) * 3)

    def test_graph_evaluator_reuses_node_results_without_cache(self):
        """Dependencies called again inside __call__ reuse the graph node result, even when nothing is cacheable."""
        n0 = NodeModel(meta={"name": "n0"}, run_deps=True)
        n1 = NodeModel(meta={"name": "n1"}, deps_model=[n0], run_deps=True)
        n2 = NodeModel(meta={"name": "n2"}, deps_model=[n0], run_deps=True)
        root = NodeModel(meta={"name": "n3"}, deps_model=[n1, n2], run_deps=True)
        context = DateContext(date=date(2022, 1, 1))

        NodeModel._calls = []
        NodeModel._deps_calls = []
        with FlowOptionsOverride(options={"evaluator": GraphEvaluator(), "cacheable": False}):
            root(context)
            first_calls = list(NodeModel._calls)
            root(context)

        self.assertEqual(
            sorted(first_calls), sorted([("n0", date(2022, 1, 1)), ("n1", date(2022, 1, 1)), ("n2", date(2022, 1, 1)), ("n3", date(2022, 1, 1))])
        )
        # Node results are released after each graph evaluation, so the second evaluation runs every node again.
        self.assertEqual(len(NodeModel._calls), 8)

    def test_graph_evaluator_recomputes_volatile_nodes_for_each_consumer(self):
        n0 = NodeModel(meta={"name": "n0"})
        n1 = NodeModel(meta={"name": "n1"}, deps_model=[n0], run_deps=True)
        n2 = NodeModel(meta={"name": "n2"}, deps_model=[n0], run_deps=True)
        root = NodeModel(meta={"name": "n3"}, deps_model=[n1, n2])
        context = DateContext(date=date(2022, 1, 1))

        NodeModel._calls = []
        NodeModel._deps_calls = []
        with (
            FlowOptionsOverride(options={"evaluator": GraphEvaluator(), "cacheable": False}),
            FlowOptionsOverride(options={"volatile": True}, models=(n0,)),
        ):
            root(context)

        # Once in the graph pre-pass, then once more for each consumer that calls it.
        self.assertEqual(NodeModel._calls.count(("n0", date(2022, 1, 1))), 3)
        self.assertEqual(NodeModel._calls.count(("n1", date(2022, 1, 1))), 1)
        self.assertEqual(NodeModel._calls.count(("n2", date(2022, 1, 1))), 1)

    def test_graph_evaluator_does_not_retain_calls_outside_the_graph(self):
        calls = []

        class Inner(CallableModel):
            @Flow.call
            def __call__(self, context: DateContext) -> GenericResult:
                calls.append(context.date)
                return GenericResult(value=True)

        class Outer(CallableModel):
            inner: Inner

            @Flow.call
            def __call__(self, context: DateContext) -> GenericResult:
                self.inner(context)
                self.inner(context)
                return GenericResult(value=True)

        with FlowOptionsOverride(options={"evaluator": GraphEvaluator(), "cacheable": False}):
            Outer(inner=Inner())(DateContext(date=date(2022, 1, 1)))

        self.assertEqual(calls, [date(2022, 1, 1), date(2022, 1, 1)])

    def test_graph_evaluator_circular(self):
        root = CircularModel()
        context = DateContext(date=date(2022, 1, 1))
        evaluator = GraphEvaluator()
        with FlowOptionsOverride(options={"evaluator": evaluator}):
            self.assertRaises(Exception, root, context)  # noqa: B017


class _OffsetIdentityCallable(MyDateCallable):
    """Opt-in model whose effective identity depends only on ``offset``, not on the context date."""

    def _evaluation_identity_payload(self, context):
        return {"offset": self.offset}


class TestEffectiveCacheKey(TestCase):
    def test_opt_out_matches_structural_cache_key(self):
        """Models that do not opt in fall back byte-for-byte to cache_key(model)."""
        model = MyDateCallable(offset=1)
        context = DateContext(date=date(2022, 1, 1))
        self.assertEqual(effective_cache_key(model, context), cache_key(model))

    def test_opt_out_is_context_independent(self):
        model = MyDateCallable(offset=1)
        c1 = DateContext(date=date(2022, 1, 1))
        c2 = DateContext(date=date(2022, 1, 2))
        self.assertEqual(effective_cache_key(model, c1), effective_cache_key(model, c2))

    def test_opt_in_uses_identity_payload(self):
        """An opt-in model is keyed by its identity payload, not the structural key."""
        model = _OffsetIdentityCallable(offset=1)
        c1 = DateContext(date=date(2022, 1, 1))
        c2 = DateContext(date=date(2022, 1, 2))
        # The payload ignores the date, so the two contexts collapse to one key ...
        self.assertEqual(effective_cache_key(model, c1), effective_cache_key(model, c2))
        # ... and that key differs from the structural cache_key(model).
        self.assertNotEqual(effective_cache_key(model, c1), cache_key(model))

    def test_opt_in_distinguishes_payload_relevant_change(self):
        context = DateContext(date=date(2022, 1, 1))
        self.assertNotEqual(
            effective_cache_key(_OffsetIdentityCallable(offset=1), context),
            effective_cache_key(_OffsetIdentityCallable(offset=2), context),
        )

    def test_identity_payload_errors_propagate(self):
        """A failing identity payload surfaces rather than being hidden by the structural fallback."""

        class _BadIdentityCallable(MyDateCallable):
            def _evaluation_identity_payload(self, context):
                raise ValueError("identity broke")

        with self.assertRaisesRegex(ValueError, "identity broke"):
            effective_cache_key(_BadIdentityCallable(offset=1), DateContext(date=date(2022, 1, 1)))
