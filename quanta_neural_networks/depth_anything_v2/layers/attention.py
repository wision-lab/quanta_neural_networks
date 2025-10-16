from math import sqrt

from torch import nn

from quanta_neural_networks.depth_anything_v2.layers.position_encoding import DropPath

LN_EPS = 1e-6


class Attention(nn.Module):
    """
    Defines a base (non-eventful) Transformer block.
    """

    def __init__(
        self,
        dim,
        num_heads,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        drop_path_rate=0.0,
    ):
        """
        Closely follows: https://github.com/facebookresearch/dinov2/blob/e1277af2ba9496fbadf7aec6eba56e8d882d1e35/dinov2/layers/attention.py#L36

        :param dim: The number of dimensions in a token
        :param num_heads: The number of attention heads (None for no
        multi-headed attention)
        :param drop_path_rate: Drop path ratio (for use when training)
        """
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads

        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        assert 0.0 <= drop_path_rate <= 1.0

        self.scale = sqrt(dim // num_heads)

        self.qkv = nn.Linear(in_features=dim, out_features=dim * 3, bias=qkv_bias)
        self.drop_path = (
            DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()
        )

        self.proj = nn.Linear(in_features=dim, out_features=dim, bias=proj_bias)

    def forward(self, x):
        # Linearly project x into qkv space.
        x = self.qkv(x)

        # Compute attention on the qkv representation.
        # (batch, token, dim)
        # Partition the windows and attention heads. Windows are arranged
        # along the batch dimension.
        q, k, v = self._partition_heads(x)
        # (batch, heads, token, dim / heads)

        # Perform the actual attention computation.
        # The output of this first matmul is huge - hence it's much
        # faster to scale one of the inputs than it is to scale the
        # output.
        x = (q / self.scale) @ k.transpose(-2, -1)
        x = x.softmax(dim=-1) @ v
        # (batch, heads, token, dim / heads)

        x = self._recombine_heads(x)
        # (batch, token, dim)

        # Apply the post-attention linear transform and add the skip.
        x = self.proj(x)
        x = self.drop_path(x)

        return x

    def _partition_heads(self, x):
        # (batch, token, dim)

        x = x.view(
            x.shape[:-1] + (3, self.num_heads, x.shape[-1] // (3 * self.num_heads))
        )
        q, k, v = x.permute(2, 0, 3, 1, 4)
        # (batch, heads, token, dim / heads)

        return q, k, v

    @staticmethod
    def _recombine_heads(x):
        # (batch, heads, token, dim / heads)

        # Can't use x.view here because of the permutation.
        x = x.permute(0, 2, 1, 3)
        x_reshaped = x.reshape(x.shape[:-2] + (-1,))
        # (batch, token, dim)

        assert x.data_ptr() != x_reshaped.data_ptr()
        x = x_reshaped

        return x
