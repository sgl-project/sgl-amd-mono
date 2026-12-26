"""DeepSeek-V4-Pro's draft host of two requests a step (``gfx950/t2/draft_host.py``) on
CPU. The host is the one-request host's code at 2 x 6 rows, so its tests are that host's
(test_deepseek_v4_draft_host.py): the first routed step's check of the stages' launches
against the draft's own forward, the graph capture's warm-up, a launch that fails, any
other call. That module is run again here on this template's host."""

import importlib.util
from pathlib import Path

_PATH = Path(__file__).with_name("test_deepseek_v4_draft_host.py")
_SPEC = importlib.util.spec_from_file_location("test_deepseek_v4_draft_host_t2", _PATH)
tests = importlib.util.module_from_spec(_SPEC)
tests.TEMPLATE, tests.REQUESTS = "t2", 2  # read by the module's code as it runs
_SPEC.loader.exec_module(tests)
assert tests.dh.ROWS == 12 and tests.dh.REQUESTS == 2 and tests.KEY.batch_size == 2
# the tests and their fixture, collected here
globals().update(
    {k: v for k, v in vars(tests).items() if k.startswith("test_") or k == "host"}
)
