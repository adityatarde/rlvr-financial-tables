"""Load the model and tokenizer the same way in every script.

One loader means one set of decisions, recorded in one place:

- bf16 weights for inference. A 4B model is about 8 GB in bf16, which fits in
  16 GB. Training uses 4-bit weights (QLoRA); that loader is added with SFT.
- Hub kernels off. transformers 5 swaps some layers (for example RMSNorm) for
  faster kernels it downloads from the Hugging Face Hub at load time, and it
  does so by default. That code is fetched outside our lock file, so a later
  run could execute different code with no version change on our side. These
  kernels are also written in Triton, which needs a C compiler. Speed-ups like
  this get turned on deliberately and measured, not picked up silently.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

BASE_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"


def load_tokenizer(model_id: str = BASE_MODEL_ID) -> PreTrainedTokenizer:
    return AutoTokenizer.from_pretrained(model_id)


def load_model(model_id: str = BASE_MODEL_ID) -> PreTrainedModel:
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cuda",
        use_kernels=False,
    )
    model.eval()
    return model
