# SPDX-License-Identifier: Apache-2.0
"""A launch a step calls, compiled once.

FlyDSL traces a plain ``@flyc.jit`` call again on every call (``jit_function.py``:
"Every ordinary JIT/compile request traces before ANY artifact hit. Only an explicit
CompiledFunction skips tracing on invocation"), at every step of a server without
decode graphs and at every warm-up and capture of one with them: 0.06 to 0.55 s a
launch for the launches below, measured on a build host's CPU in FlyDSL's
compile-only mode (on the device, ``check_draft_ffn.py`` prints the host's time in two
of them). ``common.precompile.run_compiled`` compiles a launcher once via FlyDSL's
native ``flyc.compile(..., compile_only=True)`` (or reuses the ``CompiledFunction``
cached by ``compile_only``) and dispatches it at every call with that call's arguments.

The span launches do the same in their assembler (``gfx950/span/assembler.py``,
``Built.__call__``); this is for the launches a host calls by themselves.
"""


class Launch:
    """``launch`` called as it is built, ``f(*pointers, stream=...)``, and dispatched
    compiled via ``common.precompile.run_compiled``. ``func`` is the launcher's own
    (``common.precompile.compile_only`` unwraps ``self.launch`` and caches its
    ``CompiledFunction`` so even the first real call skips tracing)."""

    def __init__(self, launch):
        self.launch, self.func = launch, launch.func

    def __call__(self, *args, stream) -> None:
        from sgl_amd_mono.common.precompile import run_compiled

        run_compiled(self.launch, *args, stream)
