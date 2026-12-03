"""mlx_lm.convert for GigaChat 3.1 (deepseek_v3): mlx-lm drops the multi-token-prediction layer only for
DeepSeek-V3's own index (model.layers.61); GigaChat's MTP layer is model.layers.<num_hidden_layers> (26).
It is not used for normal generation, so it is dropped the same way. Everything else is stock mlx_lm.convert.
  python3 convert_gigachat.py gigachat31_fp8 gigachat31_4bit"""
import sys
from mlx_lm import convert
from mlx_lm.models import deepseek_v3 as D

_orig = D.Model.sanitize
def sanitize(self, weights):
    mtp = f"model.layers.{self.args.num_hidden_layers}."
    return _orig(self, {k: v for k, v in weights.items() if not k.startswith(mtp)})
D.Model.sanitize = sanitize
convert(sys.argv[1], mlx_path=sys.argv[2], quantize=True, q_bits=4, q_group_size=64)
