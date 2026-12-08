"""The planner's skip rule for folders whose output keeps failing."""
from derive.plan import still_failing, MAX_FAILS


def test_skips_after_three_failures_and_retries_a_rewritten_volume():
    assert not still_failing({}, 'thumb', 100)
    assert not still_failing({'thumb': MAX_FAILS - 1, '_at': 50}, 'thumb', 10)
    # three failures, volume older than the last of them: still the same image, skip
    assert still_failing({'thumb': MAX_FAILS, '_at': 50}, 'thumb', 10)
    # the volume was rewritten after the last failure: try again
    assert not still_failing({'thumb': MAX_FAILS, '_at': 50}, 'thumb', 60)
    # another output's count does not matter
    assert not still_failing({'thumb': MAX_FAILS, '_at': 50}, 'wlz', 10)
    # entries from before failures carried a time keep the old behaviour
    assert still_failing({'thumb': MAX_FAILS}, 'thumb', 10 ** 10)
    assert still_failing({'thumb': MAX_FAILS, '_at': 50}, 'thumb', None)
