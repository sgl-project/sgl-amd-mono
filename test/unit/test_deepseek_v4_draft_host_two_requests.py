"""DeepSeek-V4-Pro's draft host of two requests a step (``gfx950/span/draft_host.py``,
``DraftHost(model, stages, 2)``) on CPU. The host is the one-request host's code at
2 x 6 rows, so its tests are that host's (test_deepseek_v4_draft_host.py): the first
routed step's check of the stages' launches against the draft's own forward, the graph
capture's warm-up, a launch that fails, any other call. That module is run again here
on the host made for two requests."""

import importlib.util
from pathlib import Path

_PATH = Path(__file__).with_name("test_deepseek_v4_draft_host.py")
_SPEC = importlib.util.spec_from_file_location(
    "test_deepseek_v4_draft_host_of_two_requests", _PATH
)
tests = importlib.util.module_from_spec(_SPEC)
tests.REQUESTS = 2  # read by the module's code as it runs
_SPEC.loader.exec_module(tests)
assert tests.ROWS == 12 and tests.dh.ROWS == 6 and tests.KEY.batch_size == 2
# the tests and their fixture, collected here
globals().update(
    {k: v for k, v in vars(tests).items() if k.startswith("test_") or k == "host"}
)
