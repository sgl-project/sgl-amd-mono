# SPDX-License-Identifier: Apache-2.0
"""The SGLang methods GLM-5.4's forward (``glm54/spec.py``) stands in for on a routed
step, pinned by normalized AST digest (``ast_drift.py``) on sgl-project/sglang#60922 at
d02244e937, which adds the model. SGLang's ROCm image for GLM-5.4
(``lmsysorg/sglang-rocm:glm-5.4``) has a second form of three of them ("new|old").

The layers themselves are GLM-5.3's launches, checked against SGLang's in check mode. The
loop around them is reproduced here: a change of one of these methods' code fails. Read
it, update what is named beside it if a routed step is affected, then put the new digest
here in the same commit."""

import ast_drift
import pytest

MODEL, WINDOW = "srt/models/glm_loop.py", "srt/layers/attention/dsa/dsa_loop.py"
BASE, DRAFT = "srt/models/glm5_next.py", "srt/models/glm_loop_nextn.py"

PINNED = {
    # the image's hands a pipeline stage's image embeddings on, which TP 4 has not
    (BASE, "Glm5NextForConditionalGeneration.forward"): (
        "3d512418e2b726eb|a251724493b5c50f",
        "_Built.forward",
    ),
    (BASE, "Glm5NextModel.forward"): ("0b4cad141dd473fb", "_Built._backbone"),
    (DRAFT, "GlmLoopForConditionalGenerationNextN.forward"): (
        "5e0e9af3b479da7a",
        "draft.py's step",
    ),
    (MODEL, "GlmLoopModel._configure_loop_slots"): (
        "e6a2c70e25af5b7e",
        "_build's kinds and _Slot.prefix (which slots pair, and where the edges are)",
    ),
    (MODEL, "GlmLoopModel.forward"): ("10ed166b8e1f87dc", "_Built._backbone"),
    (MODEL, "GlmLoopDecoderLayer.forward"): ("c3792e036f5a34c2", "_Built._backbone"),
    # the image's has a one-launch form of the same edge for ROCm
    (MODEL, "GlmLoopDecoderLayer._enter_region"): (
        "343a6cf893ecfed0|194ffd6f83203adf",
        "_Built._edge",
    ),
    (MODEL, "blend_cycle_output"): ("2bd9265838bd8b32", "edge.py's blend"),
    (MODEL, "damp_beta"): ("a9b3418fd9b0f39c", "edge.py's gate"),
    (MODEL, "GlmLoopSlot.before"): (
        "a7e486df38945f6b",
        "_Built._backbone (a second-cycle slot's top-k list)",
    ),
    (MODEL, "GlmLoopSlot.after"): (
        "152cfb2dbce1ef55",
        "_Built._backbone and _Rows.first (the first cycle's lists)",
    ),
    # the image's has a one-launch form of the same window for ROCm
    (WINDOW, "_current_bank_window"): (
        "5bc385d37582c612|45eb59b32534be6f",
        "_window_lookup and tables.py",
    ),
    (WINDOW, "build_window_slots"): ("fb599005a8973852", "tables.py"),
    (WINDOW, "window_offsets"): ("7e841f324e4117c3", "tables.py"),
}


@pytest.mark.parametrize(
    ("file", "name"), sorted(PINNED), ids=lambda p: p.rsplit("/", 1)[-1]
)
def test_the_served_forward_has_not_drifted(file, name):
    want, mirror = PINNED[file, name]
    got = ast_drift.ast_digest(file, name)
    assert got in want.split("|"), (
        f"{name} ({file}) changed ({want} -> {got}). sgl_amd_mono/glm54's {mirror} "
        f"stands in for it: read the diff, update it if a routed step is affected, "
        f"then put {got} here."
    )
