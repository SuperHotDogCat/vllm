"""Import before vllm: the NGC container ships a newer triton_kernels in
site-packages whose API this vLLM does not speak (gpt-oss fails even without
offload). Use the copy vLLM vendors, as vLLM does when site-packages has none.
E2E_SITE_TRITON_KERNELS=1 keeps the site-packages copy."""
import os
import sys

if os.environ.get("E2E_SITE_TRITON_KERNELS") != "1":
    import vllm.third_party.triton_kernels as _tk

    sys.modules["triton_kernels"] = _tk
