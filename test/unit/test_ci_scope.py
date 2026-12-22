# SPDX-License-Identifier: Apache-2.0

from scripts.ci.scope import models_for


def test_launch_helper_alone_runs_its_serving_tests():
    models = models_for([{"filename": "test/e2e/monokernel_launch.py"}])
    assert set(models) == {
        "deepseek_v41",
        "ergo",
        "glm52_mxfp4",
        "glm53",
        "glm53_flash",
        "kimi_k31",
        "minimax_m31",
        "qwen35_a17b_fp8",
        "qwen38_flash_next",
    }
    assert all(not speed and not accuracy for _, speed, accuracy in models.values())


def test_launch_helper_does_not_downgrade_package_changes():
    models = models_for(
        [
            {"filename": "test/e2e/monokernel_launch.py"},
            {"filename": "sgl_amd_mono/glm53_flash/spec.py"},
        ]
    )
    assert models["glm53_flash"][1:] == (True, True)
    assert models["glm53"][1:] == (False, False)
