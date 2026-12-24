# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash's single-launch decode step on gfx1250 (MI455X), from
karverma-amd/vllm's port of ROCm/ATOM pull request 4540: the kernels and their width plan
(``kernels/``, ``plan/``), the host side over SGLang's caches (``tables``, ``inputs``,
``runner``), the checkpoint copies the kernels read (``ckpt``, ``weights``), the spec
(``spec``) and the check mode (``check``)."""
