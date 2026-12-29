import os
import time

import pytest

from utils.time_utils import get_target_date_as_timestamp


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="tzset is Unix-only")
def test_target_date_timestamp_is_timezone_independent():
    previous_tz = os.environ.get("TZ")
    os.environ["TZ"] = "America/New_York"
    time.tzset()

    try:
        assert get_target_date_as_timestamp(verbose=False) == 1530403200
    finally:
        if previous_tz is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = previous_tz
        time.tzset()
