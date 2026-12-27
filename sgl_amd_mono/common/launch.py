# SPDX-License-Identifier: Apache-2.0
"""Run a FlyDSL launch from host code."""


class Launch:
    """Compiles its launch on the first call and dispatches the compiled code after."""

    def __init__(self, launch):
        self._launch = launch
        self._compiled = None

    def __call__(self, *args) -> None:
        if self._compiled is not None:
            self._compiled(*args)
            return
        import flydsl.compiler as flyc

        # compile() also runs the launch once
        self._compiled = flyc.compile(self._launch, *args)
