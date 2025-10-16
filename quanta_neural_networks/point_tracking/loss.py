import torch
from einops import rearrange
from jaxtyping import Float
from torch import Tensor
from torch.nn import functional as F

from quanta_neural_networks.ops.array_ops import reduce_masked_mean


def balanced_ce_loss(pred, gt, valid=None):
    assert pred.shape == gt.shape
    if valid is not None:
        assert valid.shape == pred.shape
    else:
        valid = torch.ones_like(gt)

    pos = (gt > 0.95).float()
    neg = (gt < 0.05).float()
    label = pos * 2.0 - 1.0
    a = -label * pred
    b = F.relu(a)
    loss = b + torch.log(torch.exp(-b) + torch.exp(a - b))

    pos_loss = reduce_masked_mean(loss, pos * valid)
    neg_loss = reduce_masked_mean(loss, neg * valid)

    balanced_loss = pos_loss + neg_loss

    return balanced_loss


def sequence_loss(
    flow_gt: Float[Tensor, "num_frame num_points coords"],
    flow_preds: Float[Tensor, "num_preds num_frame num_points coords"],
    valids_gt: Float[Tensor, "num_frame num_points"],
    valids_pred: Float[Tensor, "num_frame num_points"] = None,
    gamma: float = 0.8,
    bce_weight: float = 0.5,
) -> Tensor | float:
    """Loss function defined over sequence of flow predictions"""
    flow_loss = 0.0
    num_predictions = len(flow_preds)

    for i in range(num_predictions):
        i_weight = gamma ** (num_predictions - i - 1)
        flow_pred = flow_preds[i]
        l1_loss: Float[Tensor, "num_frame num_points"] = (flow_pred - flow_gt).norm(
            p=1, dim=-1
        )
        flow_loss += i_weight * reduce_masked_mean(l1_loss, valids_gt)

    flow_loss = flow_loss / len(flow_preds)
    if valids_pred is not None:
        flow_loss += bce_weight * F.binary_cross_entropy_with_logits(
            valids_pred, valids_gt
        )
    return flow_loss


def score_map_loss(feature_map_score_ll, gt_trajectory, valids):
    _, _, _, fmap_h, fmap_w = feature_map_score_ll.shape
    fcp_ = rearrange(
        feature_map_score_ll,
        "num_frame num_iter num_points h w -> (num_frame num_points) num_iter h w",
    )
    xy_ = rearrange(
        gt_trajectory, "num_frame num_points coords -> (num_frame num_points) coords"
    ).long()

    valid_ = rearrange(valids, "num_frame num_points -> (num_frame num_points)")
    x_, y_ = xy_[:, 0], xy_[:, 1]  # BSN
    ind = (
        (x_ >= 0)
        & (x_ <= (fmap_w - 1))
        & (y_ >= 0)
        & (y_ <= (fmap_h - 1))
        & (valid_ > 0)
    )  # BSN
    fcp_ = fcp_[ind]  # N_,I,H8,W8
    xy_ = xy_[ind]  # N_,2
    N_ = fcp_.shape[0]

    # make gt with ones at the rounded spatial inds in here
    gt_ = torch.zeros_like(fcp_)  # N_,I,H8,W8
    for n in range(N_):
        gt_[n, :, xy_[n, 1], xy_[n, 0]] = 1
    ## ce
    fcp_ = fcp_.flatten()
    gt_ = gt_.flatten()
    ce_loss = balanced_ce_loss(fcp_, gt_)
    return ce_loss
