from __future__ import  absolute_import
from __future__ import  division

import torchvision.transforms.functional as F
from data.dataset import inverse_normalize, pytorch_normalize
from utils import array_tool as at
from data import util
import numpy as np
import torch
from PIL import Image
import io
import albumentations as A

from utils.backdoor_tool import resize_image
from utils.config import config


# Affine
def compose_rotate(angle, bbox_params=None):
    return A.Compose([A.Rotate(limit=(angle, angle), p=1.0)], bbox_params=bbox_params)
def compose_elastic_transform(alpha, bbox_params=None):
    return A.Compose([A.ElasticTransform(alpha=alpha, p=1.0)], bbox_params=bbox_params)
def compose_bbox_crop(crop_percentage, img, bboxes_xyxy, bbox_params):
    crop_x_min = bboxes_xyxy[:, 0].min() + int(crop_percentage * (bboxes_xyxy[:, 2].max() - bboxes_xyxy[:, 0].min()))
    crop_y_min = bboxes_xyxy[:, 1].min() + int(crop_percentage * (bboxes_xyxy[:, 3].max() - bboxes_xyxy[:, 1].min()))
    return A.Compose([A.Crop(x_min=int(crop_x_min), y_min=int(crop_y_min), x_max=img.shape[1], y_max=img.shape[0], p=1.0)], bbox_params=bbox_params)
def compose_resize(scale, img, bbox_params=None):
    return A.Compose([A.Resize(height=int(img.shape[0] * scale), width=int(img.shape[1] * scale), p=1.0)], bbox_params=bbox_params)

# Compression
def compose_webp_compression(quality):
    return A.Compose([A.ImageCompression(quality_range=(quality, quality), compression_type='webp', p=1.0)])
def compose_jpeg_compression(quality):
    return A.Compose([A.ImageCompression(quality_range=(quality, quality), compression_type='jpeg', p=1.0)])
def compose_downscale(scale):
    return A.Compose([A.Downscale(scale_range=(scale, scale), p=1.0)])

# Noise injection
def compose_blur(blur_limit):
    return A.Compose([A.Blur(blur_limit=(blur_limit, blur_limit), p=1.0)])
def compose_gaussian_noise(std_range):
    return A.Compose([A.GaussNoise(std_range=(std_range, std_range), p=1.0)])
def compose_invert():
    return A.Compose([A.InvertImg(p=1.0)])
def compose_sharpen(alpha, lightness):
    return A.Compose([A.Sharpen(alpha=(alpha, alpha), lightness=(lightness, lightness), p=1.0)])
def compose_spatter(std, intensity):
    return A.Compose([A.Spatter(std=(std, std), intensity=(intensity, intensity), p=1.0)])
def compose_random_contrast(limit):
    return A.Compose([A.RandomBrightnessContrast(brightness_limit=(limit, limit), contrast_limit=(limit, limit), p=1.0)])


def apply_affine_transformations(img, gt_bboxes, gt_labels, gt_difficults, transformed_images, transformed_bboxes, 
                                 transformed_labels, transformed_difficults):
    
    img = inverse_normalize(at.tonumpy(img)).astype(np.uint8).squeeze(0).transpose(1, 2, 0)
    transform_params = config.transform_params

    bboxes = gt_bboxes.squeeze(0)
    labels = gt_labels.squeeze(0)
    if gt_difficults is not None:
        difficults = gt_difficults.squeeze(0)
    bboxes_xyxy = bboxes[:, [1, 0, 3, 2]]  # reshape to (xmin, ymin, xmax, ymax) for Albumentations library

    if gt_difficults is not None:
        bbox_params = A.BboxParams(
            format='pascal_voc',
            label_fields=['labels', 'difficults'],
            min_visibility=0.3, # drop boxes that get mostly cut off
        )
    else:
        bbox_params = A.BboxParams(
            format='pascal_voc',
            label_fields=['labels'],
            min_visibility=0.3, # drop boxes that get mostly cut off
        )

    for severity in config.severity_levels:
        # elastic_transform = compose_elastic_transform(transform_params['elastic_transform'][severity], bbox_params)
        rotate = compose_rotate(transform_params['rotation'][severity], bbox_params)
        bbox_crop = compose_bbox_crop(transform_params['bbox_crop'][severity], img, bboxes_xyxy, bbox_params)
        resize = compose_resize(transform_params['resize'][severity], img, bbox_params)

        for name, tfm in [#(f'elastic_transform_{severity}', elastic_transform), 
                          (f'resize_{severity}', resize),
                          (f'rotate_{severity}', rotate), 
                          (f'bbox_crop_{severity}', bbox_crop)
                          ]:
            if gt_difficults is not None:
                out = tfm(image=img, bboxes=bboxes_xyxy.tolist(), labels=labels.tolist(), difficults=difficults.tolist())
            else:
                out = tfm(image=img, bboxes=bboxes_xyxy.tolist(), labels=labels.tolist())
            transformed_images[name] = out['image']
            out_boxes = np.array(out['bboxes']).reshape(-1, 4)

            transformed_bboxes[name] = torch.from_numpy(out_boxes[:, [1, 0, 3, 2]]).unsqueeze(0).float()   # reshape back to (ymin, xmin, ymax, xmax)
            transformed_labels[name] = torch.from_numpy(np.array([int(item) for item in out['labels']])).unsqueeze(0)

            if gt_difficults is not None:
                transformed_difficults[name] = torch.from_numpy(np.array([int(item) for item in out['difficults']])).unsqueeze(0)


def apply_affine_transformations_no_bbox(img, transformed_images):
    
    img = inverse_normalize(at.tonumpy(img)).astype(np.uint8).squeeze(0).transpose(1, 2, 0)
    transform_params = config.transform_params

    for severity in config.severity_levels:
        # elastic_transform = compose_elastic_transform(transform_params['elastic_transform'][severity])
        rotate = compose_rotate(transform_params['rotation'][severity])

        for name, tfm in [#(f'elastic_transform_{severity}', elastic_transform), 
                          (f'rotate_{severity}', rotate)]:
            transformed_images[name] = tfm(image=img)['image']


def apply_compression_transformation(img, transformed_images):
    img = inverse_normalize(at.tonumpy(img)).astype(np.uint8).squeeze(0).transpose(1, 2, 0)
    transform_params = config.transform_params

    for severity in config.severity_levels:
        webp_compression = compose_webp_compression((transform_params['webp_compression'][severity]))
        downscale = compose_downscale((transform_params['downscale'][severity]))
        jpeg_compression = compose_jpeg_compression((transform_params['jpeg_compression'][severity]))

        for name, tfm in [(f'webp_compression_{severity}', webp_compression), 
                          (f'downscale_{severity}', downscale), 
                          (f'jpeg_compression_{severity}', jpeg_compression)]:
            transformed_images[name] = tfm(image=img)['image']


def apply_noise_injection_transformation(img, transformed_images):
    img = inverse_normalize(at.tonumpy(img)).astype(np.uint8).squeeze(0).transpose(1, 2, 0)
    transform_params = config.transform_params

    invert_img = compose_invert()
    transformed_images['invert_img'] = invert_img(image=img)['image']

    for severity in config.severity_levels:
        blur = compose_blur(transform_params['blur'][severity])
        gaussian_noise = compose_gaussian_noise(transform_params['gaussian_noise'][severity])
        sharpen = compose_sharpen(transform_params['sharpen'][severity][0], transform_params['sharpen'][severity][1])
        spatter = compose_spatter(transform_params['spatter'][severity][0], transform_params['spatter'][severity][1])
        random_contrast = compose_random_contrast(transform_params['random_contrast'][severity])

        for name, tfm in [(f'blur_{severity}', blur),
                          (f'gaussian_noise_{severity}', gaussian_noise),
                          (f'sharpen_{severity}', sharpen), 
                          (f'spatter_{severity}', spatter), 
                          (f'random_contrast_{severity}', random_contrast)
                          ]:
            transformed_images[name] = tfm(image=img)['image']


def apply_transforms(img, gt_bboxes, gt_labels, gt_difficults):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transformed_images = {}
    transformed_bboxes = {}
    transformed_labels = {}
    transformed_sizes = {}
    transformed_difficults = {}

    # Original
    img_original = img.clone()

    if gt_bboxes is None and gt_labels is None:
        apply_affine_transformations_no_bbox(img, transformed_images)
    else:
        apply_affine_transformations(img, gt_bboxes, gt_labels, gt_difficults, transformed_images, 
                                     transformed_bboxes, transformed_labels, transformed_difficults)
    apply_compression_transformation(img, transformed_images)
    apply_noise_injection_transformation(img, transformed_images)

    for t in transformed_images:
        transformed_images[t] = pytorch_normalize(at.tonumpy((transformed_images[t].transpose(2, 0, 1) / 255.0)))
        transformed_images[t] = torch.from_numpy(transformed_images[t]).to(device).unsqueeze(0)

    transformed_images['original'] = img_original
    # print(f"Applied transformations: {list(transformed_images.keys())}")
    # print(f"Applied {len(transformed_images)} transformations")

    return transformed_images, transformed_bboxes, transformed_labels, transformed_sizes, transformed_difficults



# Affine
    # transformed_images['smallest_max_size'] = smallest_max_size(image=img)['image'] # Same as resize
    # transformed_images['longest_max_size'] = longest_max_size(image=img)['image'] # Same as resize
    # transformed_images['random_scale'] = random_scale(image=img)['image'] # Same as resize, but random
    # transformed_images['optical_distortion'] = od(image=img)['image'] # Similar to elastic transform
    # transformed_images['random_rotate'] = random_rotate(image=img)['image'] # Similar to rotate, but random
    # transformed_images['vertical_flip'] = vertical_flip(image=img)['image'] # Similar to rotate
    # transformed_images['horizontal_flip'] = horizontal_flip(image=img)['image'] # Similar to rotate
    # transformed_images['transpose'] = transpose(image=img)['image'] # Similar to rotate

# Compression
    # transformed_images['clahe'] = clahe(image=img)['image'] # similar to original
    # transformed_images['fancy_pca'] = fancy_pca(image=img)['image'] # similar to original
    # transformed_images['posterize'] = posterize(image=img)['image'] # similar to original
    # transformed_images['multiplicative_noise'] = multiplicative_noise(image=img)['image'] # less intense than gaussian noise
    # transformed_images['median_blur'] = median_blur(image=img)['image'] # blur is more intense

# Noise injection
    # transformed_images['solarize_equalize'] = solarize_equalize(image=img)['image'] # only colour differences, invert_img has largest colour change
    # transformed_images['random_snow'] = random_snow(image=img)['image'] # similar to spatter
    # transformed_images['random_rain'] = random_rain(image=img)['image'] # similar to spatter
    # transformed_images['equalize'] = equalize(image=img)['image'] # little difference from original
    # transformed_images['coarse_dropout'] = coarse_dropout(image=img)['image'] # little difference from original
    # transformed_images['random_gamma'] = random_gamma(image=img)['image'] # only colour differences, invert_img has largest colour change
    # transformed_images['channel_shuffle'] = channel_shuffle(image=img)['image'] # only colour differences, invert_img has largest colour change
    # transformed_images['to_gray'] = to_gray(image=img)['image'] # only colour differences, invert_img has largest colour change
    # transformed_images['to_sepia'] = to_sepia(image=img)['image'] # only colour differences, invert_img has largest colour change
    # transformed_images['rgb_shift'] = rgb_shift(image=img)['image'] # only colour differences, invert_img has largest colour change
    # transformed_images['channel_dropout'] = channel_dropout(image=img)['image'] # mostly colour differences, invert_img has largest colour change
    # transformed_images['color_jitter'] = color_jitter(image=img)['image'] # random, difficult to reproduce
    # transformed_images['auto_contrast'] = auto_contrast(image=img)['image'] # similar to sharpen, but less contrast
    # transformed_images['additive_noise'] = additive_noise(image=img)['image'] # slight difference from original
    # transformed_images['isonoise'] = isonoise(image=img)['image'] # less noise than gaussian noise
    # transformed_images['shot_noise'] = shot_noise(image=img)['image'] # similar to gaussian noise
    # transformed_images['gaussian_blur'] = gaussian_blur(image=img)['image'] # less blur than random_fog
    # transformed_images['glass_blur'] = glass_blur(image=img)['image'] # less blur than random_fog
    # transformed_images['motion_blur'] = motion_blur(image=img)['image'] # less blur than 'normal' blur
    # transformed_images['advanced_blur'] = advanced_blur(image=img)['image'] # less blur than 'normal' blur
    # transformed_images['random_sunflare'] = random_sunflare(image=img)['image'] # change in brightness, use random_contrast instead
    # transformed_images['random_shadow'] = random_shadow(image=img)['image'] # change in brightness, use random_contrast instead
    # transformed_images['random_fog'] = random_fog(image=img)['image'] # similar to blur, randomisation difficult to reproduce
