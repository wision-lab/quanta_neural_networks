import random
from random import random

import cv2
import numpy as np
import torch
from numba import vectorize, float64, uint8, int64
from scipy import spatial


def intensity_from_empirical_mean(
    empirical_mean,
    quantum_eff: float = 0.1,
    srgb_gamma_correct: bool = True,
    gamma_correction: float = 1.0,
    quantile: float = 0.975,
):
    """
    Get intensities from empirical m


    Assumes zero-dark current (for now)

    :param empirical_mean: Empirical mean across bit-planes (or a bit-plane trajectory)
    :param quantum_eff: Of the SPAD. Around 50% for recent (~2022) SPADs.
    :return:
    """
    # Linear intensity

    input_is_torch_tensor = False
    if isinstance(empirical_mean, torch.Tensor):
        input_is_torch_tensor = True
        device = empirical_mean.device
        empirical_mean = empirical_mean.numpy(force=True)

    intensity = -np.log(np.clip(1 - empirical_mean, 1e-6, 1)) / quantum_eff

    output = tone_map_intensity(
        intensity,
        quantile=quantile,
        srgb_gamma_correct=srgb_gamma_correct,
        gamma_correction=gamma_correction,
    )
    if input_is_torch_tensor:
        output = torch.from_numpy(output).to(device)
    return output


def tone_map_intensity(
    intensity,
    quantile: float = 0.975,
    srgb_gamma_correct: bool = True,
    gamma_correction: float = 1.0,
):
    # Map 97th percentile to 1
    intensity = intensity / np.quantile(intensity, quantile)
    intensity = np.clip(intensity, 0, 1)

    # sRGB gamma correct
    if srgb_gamma_correct:
        intensity = linear_to_srgb(intensity)

    # Gamma correct
    if gamma_correction:
        intensity = gamma_correct(intensity, gamma_correction)

    return intensity


def gamma_correct(img, gamma_correction: float = 1.0):
    dtype = img.dtype
    if np.issubdtype(dtype, np.integer):
        img = img / 255.0
        img **= gamma_correction
        img = img * 255.0

    elif np.issubdtype(dtype, np.floating):
        img **= gamma_correction

    return img.astype(dtype)


def srgb_to_linear(srgb):
    """
    Gamma removal following sRGB convention

    See:
    https://en.wikipedia.org/wiki/SRGB#Transfer_function_(%22gamma%22)
    https://en.wikipedia.org/wiki/Gamma_correction#Computer_displays

    :param srgb: sRGB space image
    :return: linear image
    """
    dtype = srgb.dtype
    is_integer_subdtype = np.issubdtype(dtype, np.integer)

    if is_integer_subdtype:
        srgb = srgb.astype(float) / 255.0

    linear = srgb.copy()
    less = linear <= 0.04045
    linear[less] = linear[less] / 12.92
    linear[~less] = np.power((linear[~less] + 0.055) / 1.055, 2.4)

    if is_integer_subdtype:
        linear *= 255

    return linear.astype(dtype)


def linear_to_srgb(linear):
    """
    Gamma mapping following sRGB convention

    See:
    https://en.wikipedia.org/wiki/SRGB#Transfer_function_(%22gamma%22)
    https://en.wikipedia.org/wiki/Gamma_correction#Computer_displays

    :param linear: linear image
    :return: sRGB image
    """
    dtype = linear.dtype
    is_integer_subdtype = np.issubdtype(dtype, np.integer)

    if is_integer_subdtype:
        linear = linear.astype(float) / 255.0

    srgb = linear.copy()
    less = linear <= 0.0031308
    srgb[less] = linear[less] * 12.92
    srgb[~less] = 1.055 * np.power(linear[~less], 1.0 / 2.4) - 0.055

    if is_integer_subdtype:
        srgb *= 255

    return srgb.astype(dtype)


@vectorize(
    [
        uint8(uint8, float64, float64, float64),
        uint8(int64, float64, float64, float64),
        uint8(float64, float64, float64, float64),
    ],
    target="parallel",
)
def draw_bit_plane(
    photon_count_tensor,
    quantum_eff: float = 0.5,
    scale_factor: float = 0.5,
    photon_count_offset: float = 0.0,
):
    """
    Numba version
    Sample a stochastic bit_plane as:
        Ber(1 - np.exp(-quantum_eff * scale_factor * (photon_count_tensor + offset)))

    :param photon_count_tensor: Approximate incident photon count
        Could be from simulation or rendering techniques
        Size (h, w) or (h, w, n)
        n -> multiple photon count tensors

    :param quantum_eff: Of the SPAD. Around 50% for recent (~2022) SPADs.
    :param scale_factor: Set such that 0.002 < PPP < 2
        Note: set scale_factor for 8-bit images assuming they're normalized between 0...1
    :param photon_count_offset: Ensure low-light is ~ 0.002 PPP

    :return: binary bit-plane (h, w) or (h, w, n)
    """
    photo_electron_count = (
        quantum_eff * scale_factor * (photon_count_tensor + photon_count_offset)
    )
    prob = 1 - np.exp(-photo_electron_count)
    return random() < prob


def inpaint_img(img, mask, **inpaint_kwargs):
    """
    Apply cv2 inpainting
    :param img: image
    :param mask: binary mask. 1-> areas to inpaint
    :param inpaint_kwargs: supplied to cv2.inpaint
    :return:
    """
    inpaint_kwargs.update({"inpaintRadius": 10})

    orig_dtype = img.dtype
    if img.dtype == np.float64:
        img = img.astype(np.float32)

    return cv2.inpaint(
        src=img,
        inpaintMask=mask,
        flags=cv2.INPAINT_TELEA,
        **inpaint_kwargs,
    ).astype(orig_dtype)


def nearest_neighbor_inpaint(array: torch.Tensor, hot_pixel_mask: np.ndarray):
    """
    Inpaint based on nearest neighbors

    :param array: of shape (h, w) or (h, w, c)
    :param hot_pixel_mask: of shape (h, w). Binary. 1 indicates where to inpaint
    :return: inpainted array of shape (h,w) or (h, w, c)
    """
    i_ll, j_ll = np.where(1 - hot_pixel_mask)
    tree = spatial.KDTree(list(zip(i_ll.ravel(), j_ll.ravel())))
    query_i_ll, query_j_ll = np.where(hot_pixel_mask)
    query_ll = np.stack([query_i_ll, query_j_ll], axis=-1)

    dd, ii = tree.query(query_ll, workers=-1)
    nearest_ll = tree.data[ii].astype(int)
    if isinstance(array, torch.Tensor):
        nearest_ll = torch.from_numpy(nearest_ll).int().to(array.device)
    nearest_i_ll, nearest_j_ll = nearest_ll[:, 0], nearest_ll[:, 1]

    array[query_i_ll, query_j_ll] = array[nearest_i_ll, nearest_j_ll]
    return array

