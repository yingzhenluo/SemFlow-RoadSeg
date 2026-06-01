import torch
import torch.nn.functional as F


def dice_loss(pred_prob, gt_mask, eps=1e-6):
    pred_prob = pred_prob.float()
    gt_mask = gt_mask.float()

    inter = (pred_prob * gt_mask).sum(dim=(1, 2, 3))
    denom = pred_prob.sum(dim=(1, 2, 3)) + gt_mask.sum(dim=(1, 2, 3))

    dice = (2 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


def entropy_sharpen_loss(pred_prob, eps=1e-6):
    p = pred_prob.clamp(eps, 1.0 - eps)
    entropy = -p * torch.log(p) - (1.0 - p) * torch.log(1.0 - p)
    return entropy.mean()


def soft_erode(x):
    p1 = -F.max_pool2d(-x, kernel_size=(3, 1), stride=1, padding=(1, 0))
    p2 = -F.max_pool2d(-x, kernel_size=(1, 3), stride=1, padding=(0, 1))
    return torch.min(p1, p2)


def soft_dilate(x):
    return F.max_pool2d(x, kernel_size=3, stride=1, padding=1)


def soft_open(x):
    return soft_dilate(soft_erode(x))


def soft_skeletonize(x, iter_=10):
    x = x.float()
    skel = F.relu(x - soft_open(x))

    for _ in range(iter_):
        x = soft_erode(x)
        delta = F.relu(x - soft_open(x))
        skel = skel + F.relu(delta - skel * delta)

    return skel.clamp(0, 1)


def skel_recall_loss(pred_prob, gt_mask, iter_=10, eps=1e-6):
    gt_skel = soft_skeletonize(gt_mask.float(), iter_=iter_)

    inter = (pred_prob * gt_skel).sum(dim=(1, 2, 3))
    denom = gt_skel.sum(dim=(1, 2, 3)) + eps

    recall = inter / denom
    return 1.0 - recall.mean()


def boundary_aux_loss(pred_prob, gt_mask, lambda_dice=0.5, lambda_skel=0.2, lambda_entropy=0.01, skel_iter=10):
    dl = dice_loss(pred_prob, gt_mask)
    sl = skel_recall_loss(pred_prob, gt_mask, iter_=skel_iter)
    el = entropy_sharpen_loss(pred_prob)

    total = lambda_dice * dl + lambda_skel * sl + lambda_entropy * el

    stats = {
        "dice_loss": dl.detach(),
        "skel_loss": sl.detach(),
        "entropy_loss": el.detach(),
        "boundary_aux_loss": total.detach(),
    }

    return total, stats