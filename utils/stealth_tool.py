from __future__ import  absolute_import
from __future__ import  division

import torchvision.transforms.functional as F
from utils import array_tool as at
from data import util
import numpy as np
import torch
from PIL import Image
import io

from data.dataset import clip_image
from utils.config import config


def compute_local_std(img, kernel_size=7):
    if img.shape[1] > 1:
        img = img.mean(dim=1, keepdim=True)
    pad = kernel_size // 2
    mean = torch.nn.functional.avg_pool2d(img, kernel_size, stride=1, padding=pad, count_include_pad=False)
    mean_sq = torch.nn.functional.avg_pool2d(img**2, kernel_size, stride=1, padding=pad, count_include_pad=False)
    var = (mean_sq - mean**2).clamp(min=0)
    return torch.sqrt(var + 1e-8)


def impose_l2_max(atk_img, clean_img):
    delta = atk_img - clean_img
    delta_norm = delta.flatten(1).norm(p=2, dim=1)
    image_norm = clean_img.flatten(1).norm(p=2, dim=1)
    relative_l2 = delta_norm / (image_norm + 1e-8)
    # print(relative_l2)

    scale = (config.l2_max / (relative_l2 + 1e-8)).clamp(max=1.0)
    delta = delta * scale.view(-1, 1, 1, 1)
    # print(scale)

    # Reconstruct the constrained triggered crop
    atk_trigger = clean_img + delta
    atk_trigger = clip_image(atk_trigger)

    # final_delta = atk_trigger - clean_img
    # final_delta_norm = final_delta.flatten(1).norm(p=2, dim=1)
    # final_relative_l2 = (final_delta_norm / (image_norm + 1e-8))
    # print(final_relative_l2)

    return atk_trigger


def variance_max(atk_img, clean_img):
    local_std = compute_local_std(clean_img).detach()
    normalized_std = local_std / (local_std.amax(dim=(-2, -1), keepdim=True) + 1e-8)
    weight = config.floor_weight + (1 - config.floor_weight) * normalized_std

    # weight = 1.0 / (local_std + 1e-8)

    delta = atk_img - clean_img
    weighted_delta = delta * weight
    weighted_norm = weighted_delta.flatten(1).norm(p=2, dim=1)
    image_norm = clean_img.flatten(1).norm(p=2, dim=1)

    relative_l2 = weighted_norm / (image_norm + 1e-8)
    scale = (config.l2_max / (relative_l2 + 1e-8)).clamp(max=1.0)
    delta_final = weighted_delta * scale.view(-1, 1, 1, 1)

    # Reconstruct the constrained triggered crop
    atk_trigger = clean_img + delta_final
    atk_trigger = clip_image(atk_trigger)

    return atk_trigger, weight
