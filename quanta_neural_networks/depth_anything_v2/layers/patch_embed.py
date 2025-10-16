from typing import Callable, Optional, Tuple, Union

import torch.nn as nn
from torch import Tensor


def make_2tuple(x):
    if isinstance(x, tuple):
        assert len(x) == 2
        return x

    assert isinstance(x, int)
    return (x, x)


class PatchEmbed(nn.Module):
    """
    2D image to patch embedding: (B,C,H,W) -> (B,N,D)

    Args:
        img_size: Image size.
        patch_size: Patch token size.
        in_chans: Number of input image channels.
        embed_dim: Number of linear projection output channels.
        norm_layer: Normalization layer.
    """

    def __init__(
        self,
        img_size: Union[int, Tuple[int, int]] = 224,
        patch_size: Union[int, Tuple[int, int]] = 16,
        stride_factor: float = 1.0,
        in_chans: int = 3,
        embed_dim: int = 768,
        norm_layer: Optional[Callable] = None,
        flatten_embedding: bool = True,
    ) -> None:
        super().__init__()

        image_HW = make_2tuple(img_size)
        patch_HW = make_2tuple(patch_size)
        self.patch_size = patch_size
        self.stride = int(patch_size * stride_factor)

        stride_HW = make_2tuple(self.stride)
        patch_grid_size = (
            self.get_height_patch_num(image_HW[0]),
            self.get_width_patch_num(image_HW[1]),
        )

        self.img_size = image_HW
        self.patches_resolution = patch_grid_size
        self.num_patches = patch_grid_size[0] * patch_grid_size[1]

        self.num_patches_unstrided = image_HW[0] * image_HW[1] // pow(patch_size, 2)

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.flatten_embedding = flatten_embedding

        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=patch_HW,
            stride=stride_HW,
        )
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def get_width_patch_num(self, width):
        return 1 + (width - self.patch_size) // self.stride

    def get_height_patch_num(self, height):
        return 1 + (height - self.patch_size) // self.stride

    def get_patch_num(self, image_shape):
        height, width = image_shape
        return 1 + (self.get_height_patch_num(height) * self.get_width_patch_num(width))

    def forward(self, x: Tensor) -> Tensor:
        _, _, H, W = x.shape
        patch_H = patch_W = self.patch_size

        assert (
            H % patch_H == 0
        ), f"Input image height {H} is not a multiple of patch height {patch_H}"
        assert (
            W % patch_W == 0
        ), f"Input image width {W} is not a multiple of patch width: {patch_W}"
        x = self.proj(x)  # B C H W
        H, W = x.size(2), x.size(3)
        x = x.flatten(2).transpose(1, 2)  # B HW C
        x = self.norm(x)
        if not self.flatten_embedding:
            x = x.reshape(-1, H, W, self.embed_dim)  # B H W C
        return x
