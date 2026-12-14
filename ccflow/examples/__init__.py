"""Load the TPC-H exports only when requested so other examples do not require DuckDB."""

__all__ = ("TPCHAnswerProvider", "TPCHDuckDBBackend", "TPCHQuery", "TPCHTable", "TPCHTableProvider", "load_config")


def __getattr__(name):
    if name in __all__:
        from . import tpch

        return getattr(tpch, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
