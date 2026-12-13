
import torch
import math

def kv_cache_decode_step(
    query: torch.Tensor, new_key: torch.Tensor, new_value: torch.Tensor,
    key_cache: torch.Tensor, value_cache: torch.Tensor,
    num_query_heads: int, num_kv_heads: int,
) -> dict:
    """
    Returns a dict of tensors: output, new_key_cache, new_value_cache.
    """
    B, Hq, D = query.shape
    Hkv = num_kv_heads
    S = key_cache.shape[2]
    G = Hq // Hkv

    new_key_cache = torch.cat(
        [key_cache, new_key.unsqueeze(2)], dim=2
    )
    new_value_cache = torch.cat(
        [value_cache, new_value.unsqueeze(2)], dim=2
    )

    q = query.float()
    k = new_key_cache.float()
    v = new_value_cache.float()

    q = q.reshape(B, Hkv, G, D)

    scores = torch.einsum('bhgd,bhsd->bhgs', q, k)
    scores = scores / math.sqrt(D)

    attention = torch.softmax(scores, dim=-1)

    output = torch.einsum('bhgs,bhsd->bhgd', attention, v)
    output = output.reshape(B, Hq, D).to(query.dtype)

    return {
        "output": output,
        "new_key_cache": new_key_cache,
        "new_value_cache": new_value_cache
    }
