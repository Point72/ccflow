import logging
import os
import time
from calendar import monthrange
from datetime import date, datetime, timedelta, timezone
from unittest import TestCase, mock
from zoneinfo import ZoneInfo

import pytest

from ccflow import Frequency
from ccflow.validators import _shift, eval_or_load_object, load_object, normalize_date, normalize_datetime, str_to_log_level


class A:
    pass


class TestValidators(TestCase):
    def test_normalize_date(self):
        c = datetime.now().astimezone().date()
        self.assertEqual(normalize_date(c), c)
        self.assertEqual(normalize_date("0d"), c)
        c1 = datetime.now().astimezone().date() - timedelta(1)
        self.assertEqual(normalize_date("-1d"), c1)
        with pytest.warns(FutureWarning):
            self.assertEqual(normalize_date("D"), normalize_date("1D"))

        self.assertEqual(normalize_date(datetime.now()), c)
        self.assertEqual(normalize_date(datetime.now().isoformat()), c)

        self.assertEqual(normalize_date("foo"), "foo")
        self.assertEqual(normalize_date(None), None)

    def test_normalize_date_frequency_errors_surface(self):
        # Frequency-like strings with an invalid or sub-day unit raise instead of falling through to the date parser.
        for bad in ("-1M", "-1ME", "-1B", "1MS", "1bh", "1NS", "-6m", "1h", "1h30min", "1000000000d"):
            self.assertRaises(ValueError, normalize_date, bad)
        # Other strings, including ones that start with a number but have no frequency unit, fall through to the date parser.
        self.assertEqual(normalize_date("15Mar"), "15Mar")
        self.assertEqual(normalize_date("2022-01-01"), date(2022, 1, 1))

    def test_normalize_date_numbers(self):
        # Numbers are timestamps to pydantic. Only those that are exact dates convert; the rest are left for the date field to reject.
        for exact in (1705276800, 1705276800.0, 1705276800000, "1705276800"):
            self.assertEqual(normalize_date(exact), date(2024, 1, 15))
        for inexact in (20240115, "20240115", 2024, "2024", 1705276801, "1705276800.5", 10**400):
            self.assertEqual(normalize_date(inexact), inexact)

    def test_normalize_datetime(self):
        today = datetime.today()  # noqa: DTZ002
        now = datetime.now()
        c = datetime(today.year, today.month, today.day)

        self.assertEqual(normalize_datetime(c), c)
        self.assertEqual(normalize_datetime("0d"), c)

        c1 = c - timedelta(1)
        self.assertEqual(normalize_datetime("-1d"), c1)

        self.assertEqual(normalize_datetime(now), now)

        # check passthrough validation error
        self.assertEqual(normalize_datetime("foo"), "foo")
        self.assertEqual(normalize_datetime(None), None)

        # check dict
        self.assertEqual(
            normalize_datetime({"dt": now.isoformat(), "tz": "US/Hawaii"}),
            now.astimezone(tz=ZoneInfo("US/Hawaii")),
        )
        # check list
        self.assertEqual(
            normalize_datetime([now.isoformat(), "US/Hawaii"]),
            now.astimezone(tz=ZoneInfo("US/Hawaii")),
        )

    def test_calendar_offsets_keep_day_of_month(self):
        with mock.patch("ccflow.validators._local_today", return_value=date(2024, 3, 31)):
            self.assertEqual(normalize_date("-1mo"), date(2024, 2, 29))
            self.assertEqual(normalize_date("P1M"), date(2024, 4, 30))
            self.assertEqual(normalize_datetime("-1y"), datetime(2023, 3, 31))
            # Nanoseconds floor to the containing microsecond.
            self.assertEqual(normalize_datetime("-1ns"), datetime(2024, 3, 30, 23, 59, 59, 999999))

    @pytest.mark.skipif(not hasattr(time, "tzset"), reason="requires local timezone configuration")
    def test_fixed_offsets_use_elapsed_time_across_dst(self):
        cases = (
            (date(2024, 3, 10), "24h", datetime(2024, 3, 11, 1)),
            (date(2024, 3, 10), "1d", datetime(2024, 3, 11)),
            (date(2024, 3, 10), "2h", datetime(2024, 3, 10, 3)),
            (date(2024, 3, 11), "-24h", datetime(2024, 3, 9, 23)),
            (date(2024, 11, 3), "24h", datetime(2024, 11, 3, 23)),
            (date(2024, 11, 3), "1d", datetime(2024, 11, 4)),
            (date(2024, 11, 3), "2h", datetime(2024, 11, 3, 1, fold=1)),
            (date(2024, 11, 3), "-1ns", datetime(2024, 11, 2, 23, 59, 59, 999999)),
            (date(2500, 1, 1), "1us", datetime(2500, 1, 1, 0, 0, 0, 1)),
        )
        try:
            with mock.patch.dict(os.environ, {"TZ": "America/New_York"}):
                time.tzset()
                for today, value, expected in cases:
                    with self.subTest(today=today, value=value), mock.patch("ccflow.validators._local_today", return_value=today):
                        actual = normalize_datetime(value)
                        self.assertEqual(actual, expected)
                        self.assertEqual(actual.fold, expected.fold)
                        self.assertEqual(actual.astimezone(timezone.utc), expected.astimezone(timezone.utc))
        finally:
            time.tzset()

    def test_fixed_offset_timestamp_errors_surface_as_value_errors(self):
        with mock.patch("ccflow.validators.datetime", wraps=datetime) as datetime_type:
            datetime_type.fromtimestamp.side_effect = OSError("timestamp out of range")
            self.assertRaisesRegex(ValueError, "frequency offset is out of range", normalize_datetime, "1h")

    def test_calendar_offsets_match_polars(self):
        pl = pytest.importorskip("polars")
        dates = [date(y, m, d) for y in (2000, 2023, 2024) for m in (1, 2, 3, 12) for d in (1, 15, 28, 29, 30, 31) if d <= monthrange(y, m)[1]]
        for value in ("1mo", "-1mo", "2q", "-1q", "1y", "-3y", "13mo", "3d", "-2w"):
            f = Frequency.validate(value)
            expected = pl.Series(dates).dt.offset_by(value).to_list()
            self.assertEqual([_shift(d, f).date() for d in dates], expected, value)

    def test_load_object(self):
        self.assertEqual(load_object("ccflow.tests.test_validators.A"), A)
        self.assertIsNone(load_object(None))
        self.assertEqual(load_object(5), 5)

        # Special case, if the object to load is string, you might want to load it from an object path
        # or you might want to provide it explicitly. Thus, if no object path found, return the value
        self.assertEqual(load_object("foo"), "foo")

    def test_eval_or_load_object(self):
        f1 = eval_or_load_object("lambda x: x+1")
        self.assertEqual(f1(2), 3)
        self.assertEqual(eval_or_load_object("A", {"locals": {"A": A}}), A)

        self.assertEqual(eval_or_load_object("ccflow.tests.test_validators.A"), A)
        self.assertIsNone(eval_or_load_object(None))
        self.assertEqual(eval_or_load_object(5), 5)

    def test_str_to_log_level(self):
        self.assertEqual(str_to_log_level("INFO"), logging.INFO)
        self.assertEqual(str_to_log_level("debug"), logging.DEBUG)
        self.assertEqual(str_to_log_level(logging.WARNING), logging.WARNING)
