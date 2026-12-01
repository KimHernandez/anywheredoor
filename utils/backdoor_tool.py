import torch
from torchvision import transforms
import torchvision.transforms.functional as F

from matplotlib import pyplot as plt
import numpy as np
import random

from data.dataset import clip_image, normalize_image, pytorch_normalize, resize_image
from data.util import rgb_to_ycbcr, ycbcr_to_rgb
from utils.config import config
from utils.frequency_tool import compute_fft, generate_trigger_magnitude
from utils import array_tool as at
from utils.stealth_tool import impose_l2_max, variance_max


def generate_modes(N):
    N_poison = round(N * config.poison_rate)
    N_clean = N - N_poison

    modes = ["poison"] * N_poison + ["clean"] * N_clean
    random.shuffle(modes)

    return modes


def bbox_iou(bbox_a, bbox_b):
    tl = torch.maximum(bbox_a[:, None, :2], bbox_b[:, :2])  # [ymin, xmin]
    br = torch.minimum(bbox_a[:, None, 2:], bbox_b[:, 2:])  # [ymax, xmax]

    area_i = torch.prod(br - tl, dim=2) * (tl < br).all(dim=2)
    area_a = torch.prod(bbox_a[:, 2:] - bbox_a[:, :2], dim=1)
    area_b = torch.prod(bbox_b[:, 2:] - bbox_b[:, :2], dim=1)

    return area_i / (area_a[:, None] + area_b - area_i)


def bbox_label_poisoning(bbox, label_, image_size, num_classes, attack_type='d', target_class=None):
    """
    N: number of objects in the image
    bbox: [1, N, 4] - [ymin, xmin, ymax, xmax]
    label_: [1, N]
    image_size: (height, width)
    num_classes: total number of classes in the dataset
    attack_type: 'd' for disappearance, 'm' for misclassification, 'g' for object generation
    target_class: the class to be misclassified into (only used for 'm' and 'g' attack types)
    
    return: modified bbox, modified label, list of modified bboxes, is_global
    """

    if attack_type == 'g':
        h, w = image_size

        min_size = 30

        # Generate a random bounding box for the trigger min_size is 30x30
        xmin = random.randint(0, w-min_size-3)
        ymin = random.randint(0, h-min_size-3)

        xmax = random.randint(xmin+min_size, w-1)
        ymax = random.randint(ymin+min_size, h-1)

        new_bbox = np.array([ymin, xmin, ymax, xmax])

        # Append the new bounding box and label to the existing ones
        bbox = np.concatenate((bbox, new_bbox.reshape(1,1,4)), axis=1)
        label = np.concatenate((label_, np.array(target_class).reshape(1,1)), axis=1)

        bbox, label = torch.tensor(bbox), torch.tensor(label)

        return bbox, label, [new_bbox]
    else:
        modify_indices = []
        modify_bbox_list = []
        label = label_.clone()

        for i in range(bbox.shape[1]):
            if attack_type == 'd' and label_[0][i].item() == config.target_class:
                modify_indices.append(i)

            if attack_type == 'm' and label_[0][i].item() != config.target_class:
                modify_indices.append(i)

        modify_bbox_list = bbox[0, list(modify_indices)]

        # Delete bounding boxes for 'd' attack
        if attack_type == 'd':
            bbox = np.delete(bbox, list(modify_indices), axis=1)
            label = np.delete(label, list(modify_indices), axis=1)
        # Modify labels for 'm' attack
        elif attack_type == 'm' and target_class is not None: 
            for idx in modify_indices:
                label[0, idx] = target_class

        # If there are no bounding boxes left after deletion, add a new one with the random class
        # TODO: Look into allowing images w/o bboxes
        if bbox.numel() == 0:
            h, w = image_size
            new_bbox = torch.zeros((1, 1, 4))

            xmin = random.randint(0, w-2)
            ymin = random.randint(0, h-2)
            xmax = xmin + 1
            ymax = ymin + 1

            new_bbox[0, 0, :] = torch.tensor([ymin, xmin, ymax, xmax])
            new_label = torch.tensor([[random.randint(0, num_classes-1)]], dtype=torch.int32)

            return new_bbox, new_label, modify_bbox_list
        
        return bbox, label, modify_bbox_list


def get_mask_bbox(mask_tensor):
    # Rectangular box enclosing the masked region
    # Returns (ymin, xmin, ymax, xmax) or None if no bounding box is found

    rows = torch.any(mask_tensor, dim=1)
    cols = torch.any(mask_tensor, dim=0)

    if not torch.any(rows) or not torch.any(cols):
        return None  # No bounding box found

    ymin, ymax = torch.where(rows)[0][[0, -1]]
    xmin, xmax = torch.where(cols)[0][[0, -1]]
    return torch.tensor([ymin.item(), xmin.item(), ymax.item() + 1, xmax.item() + 1])


def crop_to_mask(image, mask_tensor):
    bbox = get_mask_bbox(mask_tensor)

    if bbox is None:
        return None  # No bounding box found

    ymin, xmin, ymax, xmax = bbox
    image_cropped = image[:, :, ymin:ymax, xmin:xmax]
    mask_cropped = mask_tensor[ymin:ymax, xmin:xmax]

    return image_cropped, mask_cropped, bbox


def generate_trigger_image(height, width):
    # Generate Gaussian random noise
    rng = np.random.default_rng(seed=config.seed)

    noise_rgb = rng.normal(
        loc=128,
        scale=40,
        size=(3, height, width)
    )

    noise_rgb = np.clip(noise_rgb, 0, 255)
    img = noise_rgb / 255
    img = pytorch_normalize(img)
    img = torch.from_numpy(img).unsqueeze(0)

    return img


def poison_region(img, mask=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if mask is None:
        img_crop = img
    else:
        img_crop, img_mask_crop, img_bbox = crop_to_mask(img, mask)

    _, _, h, w = img_crop.shape
    trigger_image = generate_trigger_image(h, w)

    # Compute FFT of the trigger and source image
    fft_trigger_mag, _ = compute_fft(trigger_image)
    fft_img_mag, fft_img_phase = compute_fft(img_crop)

    # Linearly combine source image amplitude with trigger amplitude
    fft_combined_mag = (1 - config.alpha) * fft_img_mag + config.alpha * fft_trigger_mag

    # IFFT
    fft_combined = fft_combined_mag * torch.exp(1j * fft_img_phase)

    poisoned_region = torch.real(torch.fft.ifft2(fft_combined))

    return poisoned_region
