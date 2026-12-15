import torch

def layer_norm(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Returns x normalized over the last dimension, then scaled by gamma and shifted by beta, with the shape and dtype of x.
    """
    mean=x.mean(dim=-1, keepdim=True)
    var=x.var(dim=-1,keepdim=True,unbiased=False)
    return gamma *(x-mean)/torch.sqrt(var+eps)+beta