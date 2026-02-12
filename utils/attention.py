import torch
import torch.nn as nn
from torch.nn import functional as F
import math

"""
Multi-head self-attention mechanism.
Input: A tensor of shape (Batch Size, Sequence Length, Embedding Dimension).
Output: A tensor of shape (Batch Size, Sequence Length, Embedding Dimension).
The module projects the input into Query, Key, and Value vectors using `in_proj`, 
computes attention across `n_heads`, and projects the result back using `out_proj`.

Input: B * N * D
Output: B * N * D
"""

class SelfAttention(nn.Module):
  def __init__(self,n_heads, embed_dim, qkv_bias = False, causal_mask = None):
    super().__init__()
    self.in_proj = nn.Linear(embed_dim, embed_dim * 3, bias = qkv_bias)
    self.out_proj = nn.Linear(embed_dim, embed_dim, bias = qkv_bias)

    self.n_heads = n_heads
    assert embed_dim % n_heads == 0, 'Embedding dimension must be divisible by number of heads'
    self.head_dim = embed_dim // n_heads # Dimension for each head

    self.causal_mask = causal_mask


  def forward(self, x):
    B, N, C = x.shape # Batch size, number of tokens, input dimensions to the module

    q, k, v = self.in_proj(x).chunk(3, dim = -1) # B * N * D
    interim_shape = (B, N, self.n_heads, self.head_dim)

    q = q.reshape(interim_shape).transpose(1,2) # B * H * N * D_HEAD
    k = k.reshape(interim_shape).transpose(1,2) # B * H * N * D_HEAD
    v = v.reshape(interim_shape).transpose(1,2) # B * H * N * D_HEAD

    attn_weights = q @ k.transpose(-1,-2) # B * H * N * N

    if self.causal_mask is not None:
      mask = self.causal_mask[:N, :N]
      attn_weights.masked_fill_(mask, -torch.inf)

    attn_weights /= math.sqrt(self.head_dim)
    attn_weights = F.softmax(attn_weights, dim = -1) # along the last dimension

    # Now for the last part
    attn = attn_weights @ v # B * H * N * D_HEAD
    attn = attn.transpose(1,2).reshape(B,N,C) # B * N * D
    out = self.out_proj(attn) # B * N * D
    return out
