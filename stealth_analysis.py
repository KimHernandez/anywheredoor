from __future__ import  absolute_import
import itertools
import os
import time

import matplotlib
import torch
import torchvision.transforms.functional as F
from tqdm import tqdm

from data.dataset import Dataset, TestDataset, clip_image, inverse_normalize, preprocess, pytorch_normalize
from data.dataloader import get_dataloader
from torch.utils import data as data_
from data.util import get_num_classes, resize_bbox, rgb_to_ycbcr
from model import FasterRCNNVGG16, AutoEncoder, UNet
from trainer import FasterRCNNTrainer
from utils import array_tool as at
from utils.config import config
from utils.vis_tool import Visualizer, fig4vis, normalize, vis_fft_spectrum, vis_image, vis_std, vis_radial_spectrum, vis_radial_spectra, draw_bbox
from utils.frequency_tool import compute_fft, generate_trigger_magnitude, compute_radial_frequency, generate_uniform_spectral_image, normalize_spectrum, radial_profile_to_mask, generate_trigger_image
from utils.backdoor_tool import insert_fft_trigger, bbox_label_poisoning, create_mask_from_bbox, crop_to_mask, poison_image, resize_image
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

import numpy as np

# fix for ulimit
# https://github.com/pytorch/pytorch/issues/973#issuecomment-346405667
import resource


rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (min(20480, rlimit[1]), rlimit[1]))

matplotlib.use('agg')


def poison_image_learnable(image, trigger, mask=None, spectral_mask_model=None, radii=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    radial_mask = None

    if mask is None:
        img_crop = image
        trigger_crop = trigger
    else:
        img_crop, img_mask_crop, img_bbox = crop_to_mask(image, mask)
        trigger_crop, trigger_mask_crop, trigger_bbox = crop_to_mask(trigger, mask)

    # Compute FFT of the original image and spatial trigger
    fft_img_mag, fft_img_phase = compute_fft(img_crop)
    fft_atk_mag, _ = compute_fft(trigger_crop)

    # [Option 1] Apply learnable spectral mask
    if config.spectral_mask_type == 'learnable':
        learned_spectrum = spectral_mask_model()
        radial_mask = radial_profile_to_mask(radii, learned_spectrum, H=img_crop.shape[2], W=img_crop.shape[3], threshold=None)
        fft_atk_mag_masked = fft_atk_mag * torch.fft.ifftshift(radial_mask)
    # [Option 2] Apply 'fixed' spectral mask
    elif config.spectral_mask_type == 'fixed':
        radial_mask = generate_trigger_magnitude(device, H=img_crop.shape[2], W=img_crop.shape[3], spectral_slope=0.0)

        fft_atk_mag_masked = fft_atk_mag * radial_mask
    else:
        fft_atk_mag_masked = fft_atk_mag

    # Combine trigger magnitude with original image phase
    # Epsilon determines trigger visibility/strength
    fft_combined_mag = (1 - config.epsilon) * fft_img_mag + config.epsilon * fft_atk_mag_masked
    fft_combined = fft_combined_mag * torch.exp(1j * fft_img_phase)

    combined_mag = torch.fft.fftshift(fft_combined_mag, dim=(-2, -1))

    # Reconstruct the trigger in the spatial domain using inverse FFT
    atk_trigger = torch.real(torch.fft.ifft2(fft_combined))

    if mask is None:
        atk_trigger_masked = atk_trigger
        atk_img = clip_image(atk_trigger)
    else:
        atk_trigger_masked = atk_trigger * img_mask_crop

        # Apply trigger to image
        atk_img = insert_fft_trigger(image.clone(), atk_trigger, img_mask_crop, img_bbox, None, feather_px=3)
        
    return atk_img, fft_img_mag, fft_img_phase, fft_atk_mag_masked, fft_atk_mag, fft_combined_mag, atk_trigger_masked, atk_trigger, radial_mask


def main(type, debug, image_name):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config._parse(kwargs)

    training_set, training_dataloader = get_dataloader(dataset=Dataset(config),
                                                    num_subset=1 if debug else 1000,
                                                    shuffle=False,                         # No random shuffling
                                                    pin_memory=True,                       # Copy tensors into CUDA pinned memory before returning them
                                                    num_workers=config.test_num_workers)   # #subprocesses for data laoding
    print(f"Training dataset size: {len(training_set)} samples")

    # Load Faster R-CNN model
    n_fg_class = get_num_classes(config.dataset)
    faster_rcnn = FasterRCNNVGG16(n_fg_class=n_fg_class)
    print('Faster R-CNN construct completed')

    # Load trainer
    trainer = FasterRCNNTrainer(faster_rcnn,opt=config).to(device)
    
    if config.load_path is None:
        raise ValueError("Please specify the path to the pretrained model using load_path=...")
    
    trainer.load(config.load_path)
    print(f"Loaded pretrained model from {config.load_path}")

    # Load attack model
    if config.atk_model == "autoencoder": atk_model = AutoEncoder().to(device)
    elif config.atk_model == "unet": atk_model = UNet(n_channels=3, n_classes=3).to(device)
    else: raise Exception("Unknown atk_model")

    if config.load_path_atk:
        atk_model.load(config.load_path_atk)
        print(f"Loaded pretrained atk_model from {config.load_path_atk}")

    metric_values = {}

    if image_name is not None:
        dataset = Dataset(config)
        idx = dataset.db.ids.index(image_name)
        img, bbox, label, scale = dataset.db.get_example(idx)

        _, H, W = img.shape
        img = preprocess(img, 600, 1000)
        _, o_H, o_W = img.shape
        scale = o_H / H
        bbox = resize_bbox(bbox, (H, W), (o_H, o_W))

        bbox_ = torch.from_numpy(bbox).unsqueeze(0)
        label_ = torch.from_numpy(label).unsqueeze(0)
        img = torch.from_numpy(img).unsqueeze(0)

        # -------------------------------- Backdoor Injection --------------------------------
        # Poison the bounding boxes and labels for the given attack type and target class
        atk_bbox_, atk_label_, modified_bbox, is_global = bbox_label_poisoning(bbox=bbox_,
                                                                            label_=label_,
                                                                            image_size=(img.shape[2], img.shape[3]),
                                                                            num_classes=n_fg_class,
                                                                            attack_type=config.attack_type,
                                                                            target_class=config.target_class)
        
        # Create a mask based on the modified bounding boxes and whether the attack is global or not
        mask = create_mask_from_bbox(img, modified_bbox, is_global).to(device)

        # Get attack model output (= trigger) and apply mask
        # Generate spatial trigger
        spatial_trigger = atk_model(resize_image(img,(700,700)))
        resized_spatial_trigger = resize_image(spatial_trigger,(img.shape[2],img.shape[3])) 
        masked_atk_model_out = resized_spatial_trigger * mask

        if type == 'spectral':
            # ---------------------------------- Frequency Trigger ---------------------------------
            atk_img, fft_img_mag, fft_img_phase, fft_atk_mag_masked, fft_atk_mag, fft_combined_mag, atk_trigger_masked, atk_trigger = \
                            poison_image(img, resized_spatial_trigger, mask)
        elif type == 'learnable':
            # ---------------------------------- Learnable Frequency Trigger ---------------------------------
            atk_img, fft_img_mag, fft_img_phase, fft_atk_mag_masked, fft_atk_mag, fft_combined_mag, atk_trigger_masked, atk_trigger, radial_mask = \
                            poison_image_learnable(img, resized_spatial_trigger, mask)
        elif type == 'masked':
            trigger = config.epsilon * masked_atk_model_out
            atk_img = clip_image(img + trigger)

        result = stealth_metrics(debug=debug, clean_img=img, atk_img=atk_img, masked_out=masked_atk_model_out, mask=mask, writer=trainer.writer)

        for metric_name, metric_value in result.items():
            metric_values.setdefault(metric_name, []).append(metric_value)

    else:
        for ii, (img, bbox_, label_, scale) in tqdm(enumerate(training_dataloader), total=len(training_set)):
            scale = at.scalar(scale)

            # Move data to device (GPU or CPU)
            img, bbox, label = img.to(device).float(), bbox_.to(device), label_.to(device)

            # -------------------------------- Backdoor Injection --------------------------------
            # Poison the bounding boxes and labels for the given attack type and target class
            atk_bbox_, atk_label_, modified_bbox, is_global = bbox_label_poisoning(bbox=bbox_,
                                                                                label_=label_,
                                                                                image_size=(img.shape[2], img.shape[3]),
                                                                                num_classes=n_fg_class,
                                                                                attack_type=config.attack_type,
                                                                                target_class=config.target_class)
            
            # Create a mask based on the modified bounding boxes and whether the attack is global or not
            mask = create_mask_from_bbox(img, modified_bbox, is_global).to(device)

            # Get attack model output (= trigger) and apply mask
            # Generate spatial trigger
            spatial_trigger = atk_model(resize_image(img,(700,700)))
            resized_spatial_trigger = resize_image(spatial_trigger,(img.shape[2],img.shape[3])) 
            masked_atk_model_out = resized_spatial_trigger * mask

            if type == 'spectral':
                # ---------------------------------- Frequency Trigger ---------------------------------
                atk_img, fft_img_mag, fft_img_phase, fft_atk_mag_masked, fft_atk_mag, fft_combined_mag, atk_trigger_masked, atk_trigger = \
                                poison_image(img, resized_spatial_trigger, mask)
            elif type == 'learnable':
                # ---------------------------------- Learnable Frequency Trigger ---------------------------------
                atk_img, fft_img_mag, fft_img_phase, fft_atk_mag_masked, fft_atk_mag, fft_combined_mag, atk_trigger_masked, atk_trigger, radial_mask = \
                                poison_image_learnable(img, resized_spatial_trigger, mask)
            elif type == 'masked':
                trigger = config.epsilon * masked_atk_model_out
                atk_img = clip_image(img + trigger)

            result = stealth_metrics(debug=debug, clean_img=img, atk_img=atk_img, masked_out=masked_atk_model_out, mask=mask, writer=trainer.writer)

            for metric_name, metric_value in result.items():
                metric_values.setdefault(metric_name, []).append(metric_value)

    average_results = {
        metric_name: float(np.mean(values))
        for metric_name, values in metric_values.items()
    }

    print_metrics(average_results['l2_norm'], average_results['psnr'], average_results['ssim'], average_results['l2_norm_crop'], average_results['psnr_crop'], average_results['ssim_crop'])
    print(f"Stealth analysis completed. Results saved in {config.log_dir} directory.")


def print_metrics(l2_norm, psnr, ssim, l2_norm_crop, psnr_crop, ssim_crop):
    print("====================================")
    print("Metrics for the entire image:")
    print(f"L2 norm: {l2_norm}")
    print(f"PSNR: {psnr}")
    print(f"SSIM: {ssim}")
    print("\n")
    print("Metrics for the cropped image:")
    print(f"L2 norm: {l2_norm_crop}")
    print(f"PSNR: {psnr_crop}")
    print(f"SSIM: {ssim_crop}")
    print("====================================")


def stealth_metrics(debug, clean_img, atk_img, masked_out, mask, writer):
    type = 'spectral'

    result = {}

    clean_img_crop = crop_to_mask(clean_img, mask)[0]
    atk_img_crop = crop_to_mask(atk_img, mask)[0]

    # -------------------------------- Start stealth analysis -----------------------------------
    clean_img_ = inverse_normalize(at.tonumpy(clean_img.squeeze(0)))
    clean_img_crop_ = inverse_normalize(at.tonumpy(clean_img_crop.squeeze(0)))
    atk_img_ = inverse_normalize(at.tonumpy(atk_img.squeeze(0)))
    atk_img_crop_ = inverse_normalize(at.tonumpy(atk_img_crop.squeeze(0)))
    masked_out_img = inverse_normalize(at.tonumpy(masked_out.squeeze(0)))

    delta = atk_img_ - clean_img_
    print(delta.min(), delta.max(), delta.mean(), delta.std())

    if debug:
        ax = vis_image(clean_img_)
        data = fig4vis(ax)
        writer.img_many(f"Images", {f'clean_image': data})

        ax = vis_image(clean_img_crop_)
        data = fig4vis(ax)
        writer.img_many(f"Images", {f'clean_image_crop': data})

        ax = vis_image(atk_img_)
        data = fig4vis(ax)
        writer.img_many(f"Images", {f'atk_image': data})

        ax = vis_image(atk_img_crop_)
        data = fig4vis(ax)
        writer.img_many(f"Images", {f'atk_image_crop': data})

        ax = vis_image(masked_out_img, greyscale=False)
        data = fig4vis(ax)
        writer.img_many(f"Images", {f'masked_output': data})

        residual_cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
            "dark_center_residual",
            [
                "#9ecae1",
                "#08519c",
                "#202020",
                "#99000d",
                "#fcae91"
            ]
        )
        residual_figure, residual_axis = plt.subplots(figsize=(8, 6))
        residual_values = delta.mean(axis=0)
        residual_limit = 20
        residual_image = residual_axis.imshow(
            residual_values,
            cmap=residual_cmap,
            vmin=-residual_limit,
            vmax=residual_limit
        )
        residual_axis.set_title("Residual (attacked - clean)")
        residual_axis.axis("off")
        residual_figure.colorbar(
            residual_image,
            ax=residual_axis,
            fraction=0.046,
            pad=0.04,
            label="Pixel difference"
        )
        ax = residual_axis
        data = fig4vis(ax)
        writer.img_many(f"Images", {f'residual': data})

    # ------------------------------- Compute Metrics -----------------------------------
    # Compute L2 norm, PSNR, and SSIM for the entire image
    delta = atk_img - clean_img
    relative_diff = delta.flatten(1).norm(p=2, dim=1) / (
        clean_img.flatten(1).norm(p=2, dim=1) + 1e-8
    )
    clean_img = np.transpose(clean_img_ / 255.0, (1, 2, 0)).astype(np.float32)
    atk_img = np.transpose(atk_img_ / 255.0, (1, 2, 0)).astype(np.float32)

    psnr = peak_signal_noise_ratio(clean_img, atk_img, data_range=1.0)
    ssim = structural_similarity(clean_img, atk_img, channel_axis=-1, data_range=1.0)

    result['l2_norm'] = relative_diff.item()
    result['psnr'] = psnr
    result['ssim'] = ssim

    # Compute L2 norm, PSNR, and SSIM for the cropped image
    delta_crop = atk_img_crop - clean_img_crop
    relative_diff_crop = delta_crop.flatten(1).norm(p=2, dim=1) / (
        clean_img_crop.flatten(1).norm(p=2, dim=1) + 1e-8
    )

    clean_img_crop = np.transpose(clean_img_crop_ / 255.0, (1, 2, 0)).astype(np.float32)
    atk_img_crop = np.transpose(atk_img_crop_ / 255.0, (1, 2, 0)).astype(np.float32)

    psnr_crop = peak_signal_noise_ratio(clean_img_crop, atk_img_crop, data_range=1.0)
    ssim_crop = structural_similarity(clean_img_crop, atk_img_crop, channel_axis=-1, data_range=1.0)

    result['l2_norm_crop'] = relative_diff_crop.item()
    result['psnr_crop'] = psnr_crop
    result['ssim_crop'] = ssim_crop

    if debug:
        print_metrics(relative_diff.item(), psnr, ssim, relative_diff_crop.item(), psnr_crop, ssim_crop)

    return result


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()

    # collect arbitrary key=value arguments
    parser.add_argument('overrides', nargs='*')

    args = parser.parse_args()

    kwargs = {}
    for item in args.overrides:
        key, value = item.split('=')
        kwargs[key] = value

    # config
    type = 'masked' # 'spectral' | 'masked' | 'learnable'
    debug = True # True | False
    # image_name = "001888" #cat
    # image_name = "001911" #airplane in blue sky
    # image_name = "001972" #dog
    image_name = "000225" #sheep
    # image_name = None # "XXXX" | None for random image

    if debug==False and image_name is not None:
        raise ValueError("If debug is False, please set image_name to None")

    main(type=type, debug=debug, image_name=image_name)
