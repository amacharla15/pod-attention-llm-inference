# prepares the patched FlashInfer include dir used by VLLM_POD_DISPATCH=4: python -m vllm_pod_dispatch.fused_setup
from vllm_pod_dispatch import fused

if __name__ == "__main__":
    print("fused include dir ready:", fused.make_include())
