from __future__ import  absolute_import
import itertools
import os
import time
from PIL import Image

import matplotlib
import torch
import torchvision.transforms.functional as F
from tqdm import tqdm

from data.dataset import Dataset, TestDataset, clip_image, inverse_normalize, preprocess, pytorch_normalize
from data.dataloader import get_dataloader
from torch.utils import data as data_
from data.util import get_num_classes, resize_bbox, rgb_to_ycbcr
from trainer import FasterRCNNTrainer
from utils import array_tool as at
from utils.config import config
from utils.spectral_mask import LearnableSpectrum
from utils.transformations import apply_transforms
from utils.vis_tool import Visualizer, fig4vis, normalize, vis_fft_spectrum, vis_image, vis_radial_spectrum, vis_radial_spectra, draw_bbox
from utils.frequency_tool import compute_fft, compute_radial_frequency, generate_uniform_spectral_image, normalize_spectrum, radial_profile_to_mask, generate_trigger_image
from utils.backdoor_tool import bbox_label_poisoning, resize_image
import matplotlib.pyplot as plt

import numpy as np

# fix for ulimit
# https://github.com/pytorch/pytorch/issues/973#issuecomment-346405667
import resource


rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (min(20480, rlimit[1]), rlimit[1]))

matplotlib.use('agg')

def get_image(name=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    training_set, training_dataloader = get_dataloader(dataset=Dataset(config),
                                                    num_subset=1,
                                                    shuffle=False,                         # No random shuffling
                                                    pin_memory=True,                       # Copy tensors into CUDA pinned memory before returning them
                                                    num_workers=config.test_num_workers)   # #subprocesses for data laoding
    print(f"Training dataset size: {len(training_set)} samples")

    # test_set, test_dataloader = get_dataloader(dataset=TestDataset(config),
    #                                             num_subset=1,
    #                                             shuffle=False,                         # No random shuffling
    #                                             pin_memory=True,                       # Copy tensors into CUDA pinned memory before returning them
    #                                             num_workers=config.test_num_workers)   # #subprocesses for data laoding
    # print(f"Test dataset size: {len(test_set)} samples")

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

    if name is not None:
            dataset = Dataset(config)
            idx = dataset.db.ids.index(name)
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
    
            # ---------------------------------- Frequency Trigger ---------------------------------
            atk_img, fft_img_mag, fft_img_phase, fft_atk_mag_masked, fft_atk_mag, fft_combined_mag, atk_trigger_masked, atk_trigger = \
                            poison_image(img, resized_spatial_trigger, mask)
    
            return (img, bbox_, label_, scale), atk_img, atk_trigger, masked_atk_model_out, mask, trainer.writer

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

        # ---------------------------------- Frequency Trigger ---------------------------------
        atk_img, fft_img_mag, fft_img_phase, fft_atk_mag_masked, fft_atk_mag, fft_combined_mag, atk_trigger_masked, atk_trigger = \
                        poison_image(img, resized_spatial_trigger, mask)

        # ---------------------------------- Mask-based Trigger ---------------------------------
        trigger = config.epsilon * masked_atk_model_out
        atk_img = clip_image(img + trigger)
        fft_atk_mag_masked = None

    # return (img, bbox_, label_, scale), atk_img, fft_atk_mag_masked, trainer.writer
    return (img, bbox_, label_, scale), atk_img, atk_trigger, masked_atk_model_out, mask, trainer.writer


def frequency_analysis(**kwargs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config._parse(kwargs)

    fft_magnitude_original = None

    # ----------------------- [Option 1] Load test image from the dataset --------------------------
    # img_collection, trigger_image, fft_atk, writer = get_image()
    # img, gt_bboxes_, gt_labels_, scale = img_collection
    # gt_difficults_ = None

    # img, sizes, gt_bboxes_, gt_labels_, gt_difficults_ = img_collection
    
    # --------------------- [Option 1b] Load trigger image from AutoEncoder ------------------------
    # test_image, trigger_image, fft_atk, writer = get_image()
    # img = trigger_image
    # gt_bboxes_ = None
    # gt_labels_ = None
    # gt_difficults_ = None

    # -------------------------------- [Option 2] Generate Image -----------------------------------
    # spectral_slope = 0.0 for uniform spectral image
    # spectral_slope = -2.0 for statistical natural image
    # spectral_slope = -3.0 for typical VOC dataset image
    # writer = Visualizer()
    # uniform_img = generate_uniform_spectral_image(
    #     size=512,
    #     spectral_slope=-3.0,
    #     device=device,
    # )

    # img = uniform_img.unsqueeze(0)   # (B,C,H,W)
    # img = img.to(device).float()

    # gt_bboxes_ = None
    # gt_labels_ = None
    # gt_difficults_ = None

    # ------------------------ [Option 3] Structured trigger fft trigger ---------------------------
    # writer = Visualizer()
    # # img = generate_trigger_image(device=device, H=512, W=512, spectral_slope=-3.0)
    # img = generate_trigger_image(device=device, H=512, W=512, spectral_slope=0.0)
    # img = img.unsqueeze(0)

    # gt_bboxes_ = None
    # gt_labels_ = None
    # gt_difficults_ = None

    # ------------------------ [Option 4] Atk trigger image ---------------------------
    # test_image, trigger_image, fft_atk_mag_masked, writer = get_image()

    # gt_bboxes_ = None
    # gt_labels_ = None
    # gt_difficults_ = None

    # img = generate_trigger_image(device=device, H=512, W=512, spectral_slope=0.0, magnitude=fft_atk_mag_masked)

    # ------------------------ [Option 5] Specific image ---------------------------
    image_name = "000474" # car used in report
    # image_name = None

    test_image, trigger_image, trigger_image_crop, masked_out, mask, writer = get_image(name=image_name)
    img = trigger_image_crop

    gt_bboxes_ = None
    gt_labels_ = None
    gt_difficults_ = None

    # -------------------------------- Start frequency analysis -----------------------------------
    eps = 1e-12  # small constant to avoid division by zero
    
    radii = torch.linspace(0, 0.5, steps=config.num_bins + 1, device=device)
    powers, phases = {}, {}
    attenuations, attenuations_phase = {}, {}

    transformed_images, transformed_bboxes, transformed_labels, transformed_sizes, transformed_difficults = \
        apply_transforms(img, gt_bboxes_, gt_labels_, gt_difficults_)

    for t in transformed_images:
        transformed_img = transformed_images[t]

        transformed_img_ = inverse_normalize(at.tonumpy(transformed_img.squeeze(0)))

        bbox_ = transformed_bboxes[t] if t in transformed_bboxes else gt_bboxes_
        label_ = transformed_labels[t] if t in transformed_labels else gt_labels_

        if bbox_ is None or label_ is None:
            ax = vis_image(transformed_img_, greyscale=True if t == 'grayscale' else False)
            data = fig4vis(ax)
            writer.img_many(f"Images", {f'{t}': data})
        else:
            gt_img = draw_bbox(config.dataset, transformed_img_, at.tonumpy(bbox_[0]), at.tonumpy(label_[0]))
            writer.img_many("Images", {f'{t}': gt_img})

        # Compute the 2D Fourier Transform of the transformed image
        fft_img_mag, fft_img_phase = compute_fft(transformed_img)
        fft_img_mag_shifted = torch.fft.fftshift(fft_img_mag, dim=(-2, -1))
        fft_img_phase_shifted = torch.fft.fftshift(fft_img_phase, dim=(-2, -1))

        if t == 'original':
            fft_magnitude_original = fft_img_mag_shifted.clone()

        writer.img_many(f"Magnitude Spectrum", {f'{t}':  normalize(torch.log1p(fft_img_mag_shifted))})
        # [Optional] Plot phase spectrum
        # writer.img_many(f"Phase Spectrum", {f'{t}': (fft_img_phase_shifted + torch.pi) / (2 * torch.pi)})

        # Compute the radial power spectrum of the transformed image
        power, phase = compute_radial_frequency(fft_img_mag_shifted, fft_img_phase_shifted, radii)
        powers[t] = power
        phases[t] = phase

    for t in transformed_images:
        if t != 'original':
            attenuations[t] = 10 * torch.log10(powers[t] / (powers['original'] + eps))
            attenuations_phase[t] = torch.exp(1j * (phases[t] - phases['original']))

    # Visualize attenuation factor for each transformation
    ax_attenuation = vis_radial_spectra(radii, attenuations, log_scale=False)
    data_attenuation = fig4vis(ax_attenuation)
    writer.img_many("Radial Spectra", {'attenuation_factor': data_attenuation})

    # [Optional] Visualize attenuation phase factor for each transformation
    # ax_attenuation_phase = vis_radial_spectra(radii, attenuations_phase, log_scale=False)
    # data_attenuation_phase = fig4vis(ax_attenuation_phase)
    # writer.img_many("Radial Spectra", {'attenuation_phase_factor': data_attenuation_phase})

    # Visualize the radial power spectra of all transformations on the same plot
    ax_radial_all = vis_radial_spectra(radii, powers)
    data_radial_all = fig4vis(ax_radial_all)
    writer.img_many("Radial Spectra", {'radial_power_spectrum': data_radial_all})

    # [Optional] Visualize the radial phase spectra of all transformations on the same plot
    ax_radial_all = vis_radial_spectra(radii, phases)
    data_radial_all = fig4vis(ax_radial_all)
    writer.img_many("Radial Spectra", {'radial_phase_spectrum': data_radial_all})

    stacked_attenuations_db = torch.stack([attenuations[t] for t in transformed_images.keys() if t != 'original'])
    
    worst_case = {}
    worst_case['amplification'] = stacked_attenuations_db.max(dim=0).values
    worst_case['attenuation'] = stacked_attenuations_db.min(dim=0).values
    worst_case['abs'] = stacked_attenuations_db.abs().max(dim=0).values
    ax_worst = vis_radial_spectra(radii, worst_case, log_scale=False)
    data_worst = fig4vis(ax_worst)
    writer.img_many("Radial Spectra", {'worst_case': data_worst})

    # ------------------------------------- Save results ----------------------------------------
    # ----------------------- [Option 2] Radial power profile --------------------------
    # results = {
    #     'radii': radii,
    #     'profile': powers['original'],
    #     'magnitude_spectrum': fft_magnitude_original,
    # }
    # torch.save(results, f"checkpoint_attenuations/{time.strftime('%Y-%m-%d_%H-%M-%S')}_radial_mask_no_structure_band.pt")

    print(f"Frequency analysis completed. Results saved in {config.log_dir} directory.")


def test_mask(**kwargs):
    config._parse(kwargs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ----------------------- [Option 2] Load profile --------------------------
    results = torch.load(config.load_path_freq_analysis)
    radii = torch.linspace(0, 0.5, steps=config.num_bins + 1, device=device)
    profile = results['profile']
    magnitude_spectrum = results['magnitude_spectrum']

    writer = Visualizer()

    ax_worst = vis_radial_spectrum(radii, profile, 'worst_case', log_scale=False)
    data_worst = fig4vis(ax_worst)
    writer.img_many("Radial Spectra", {'worst_case': data_worst})

    normalized_attenuation = normalize_spectrum(profile)
    ax_normalized = vis_radial_spectrum(radii, normalized_attenuation, 'normalized', log_scale=False)
    data_normalized = fig4vis(ax_normalized)
    writer.img_many("Radial Spectra", {'normalized_attenuation': data_normalized})

    radial_mask = radial_profile_to_mask(radii, normalized_attenuation, H=512, W=512, threshold=None, device=device)

    ax = vis_image(at.tonumpy(radial_mask.unsqueeze(0)), greyscale=True)
    data = fig4vis(ax)
    writer.img_many(f"Mask", {'radial_mask': data})

    # [Option 2 only]
    # ax = vis_image(at.tonumpy(magnitude_spectrum.squeeze(0)), greyscale=True)
    # data = fig4vis(ax)
    # writer.img_many("Radial Spectra", {'saved_radial_mask': data})  

    power_mask, phase_mask = compute_radial_frequency(radial_mask.unsqueeze(0).unsqueeze(0), torch.zeros_like(radial_mask).unsqueeze(0).unsqueeze(0), radii)

    ax_radial_all = vis_radial_spectrum(radii, power_mask, 'radial_mask')
    data_radial_all = fig4vis(ax_radial_all)
    writer.img_many("Radial Spectra", {'radial_power_spectrum': data_radial_all})


def frequency_analysis_ycrcb(**kwargs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config._parse(kwargs)

    attenuations = {}

    # ----------------------- [Option 1] Load test image from the dataset --------------------------
    # img_collection, trigger_image, fft_atk, writer = get_image()
    # img, gt_bboxes_, gt_labels_, scale = img_collection
    # gt_difficults_ = None

    # # img, sizes, gt_bboxes_, gt_labels_, gt_difficults_ = img_collection
    
    # --------------------- [Option 1b] Load trigger image from AutoEncoder ------------------------
    # test_image, trigger_image, fft_atk, writer = get_image()
    # img = trigger_image
    # gt_bboxes_ = None
    # gt_labels_ = None
    # gt_difficults_ = None

    # -------------------------------- [Option 2] Generate Image -----------------------------------
    # spectral_slope = 0.0 for uniform spectral image
    # spectral_slope = -2.0 for statistical natural image
    # spectral_slope = -3.0 for typical VOC dataset image
    # writer = Visualizer()
    # uniform_img = generate_uniform_spectral_image(
    #     size=512,
    #     spectral_slope=-3.0,
    #     device=device,
    # )

    # img = uniform_img.unsqueeze(0)   # (B,C,H,W)
    # img = img.to(device).float()

    # gt_bboxes_ = None
    # gt_labels_ = None
    # gt_difficults_ = None

    # ------------------------ [Option 3] Structured trigger fft trigger ---------------------------
    # writer = Visualizer()
    # # img = generate_trigger_image(device=device, H=512, W=512, spectral_slope=-3.0)
    # img = generate_trigger_image(device=device, H=512, W=512, spectral_slope=0.0)
    # img = img.unsqueeze(0)

    # gt_bboxes_ = None
    # gt_labels_ = None
    # gt_difficults_ = None

    # ------------------------ [Option 4] Atk trigger image ---------------------------
    # test_image, trigger_image, fft_atk_mag_masked, writer = get_image()

    # gt_bboxes_ = None
    # gt_labels_ = None
    # gt_difficults_ = None

    # img = generate_trigger_image(device=device, H=512, W=512, spectral_slope=0.0, magnitude=fft_atk_mag_masked)    

    # ------------------------ [Option 5] Specific image ---------------------------
    image_name = "000474"
    # img, bbox, label, writer = get_image(name=image_name)
    # img = preprocess(img)
    # img = torch.from_numpy(img).unsqueeze(0)

    # gt_bboxes_ = torch.from_numpy(bbox).unsqueeze(0)
    # gt_labels_ = torch.from_numpy(label).unsqueeze(0)
    # gt_difficults_ = None

    test_image_collection, trigger_image, trigger_image_crop, masked_out, mask, writer = get_image(name=image_name)
    img = test_image_collection[0]

    gt_bboxes_ = test_image_collection[1]
    gt_labels_ = test_image_collection[2]
    gt_difficults_ = None

    # -------------------------------- Start frequency analysis -----------------------------------
    eps = 1e-12  # small constant to avoid division by zero
    channels = ['Y', 'Cb', 'Cr']
    
    radii = torch.linspace(0, 0.5, steps=config.num_bins + 1, device=device)
    powers, phases = {}, {}
    attenuations = {c: {} for c in channels}
    a = {}
    ycbcr_imgs = {}

    # ax = vis_image(inverse_normalize(at.tonumpy(test_image[0].squeeze(0))), greyscale=False)
    # data = fig4vis(ax)
    # writer.img_many(f"Images", {f'test_image': data})

    transformed_images, transformed_bboxes, transformed_labels, transformed_sizes, transformed_difficults = \
        apply_transforms(img, gt_bboxes_, gt_labels_, gt_difficults_)

    for t in transformed_images:
        transformed_img = transformed_images[t]

        transformed_img_ = inverse_normalize(at.tonumpy(transformed_img.squeeze(0))) / 255.0  # Normalize to [0, 1] range
        ycbcr_imgs[t] = rgb_to_ycbcr(transformed_img_)

        ax = vis_image(transformed_img_ * 255.0, greyscale=False)
        data = fig4vis(ax)
        writer.img_many(f"Images", {f'{t}': data})


    for t in ycbcr_imgs:
        for i, c in enumerate(channels):

            img = ycbcr_imgs[t][i].unsqueeze(0).unsqueeze(0)
            # Compute the 2D Fourier Transform of the transformed image
            fft_img_mag, fft_img_phase = compute_fft(img)
            fft_img_mag_shifted = torch.fft.fftshift(fft_img_mag, dim=(-2, -1))
            fft_img_phase_shifted = torch.fft.fftshift(fft_img_phase, dim=(-2, -1))

            writer.img_many(f"Magnitude Spectrum", {f'{t}_{c}':  normalize(torch.log1p(fft_img_mag_shifted))})
            # [Optional] Plot phase spectrum
            # writer.img_many(f"Phase Spectrum", {f'{t}_{c}': (fft_img_phase_shifted + torch.pi) / (2 * torch.pi)})

            # Compute the radial power spectrum of the transformed image
            power, phase = compute_radial_frequency(fft_img_mag_shifted, fft_img_phase_shifted, radii)
            powers[f'{t}_{c}'] = power
            phases[f'{t}_{c}'] = phase

    # Visualize the radial power spectra of all transformations on the same plot
    for c in channels:
        powers_filtered = {t: powers[t] for t in powers if t.endswith(f'_{c}')}

        ax_radial_all = vis_radial_spectra(radii, powers_filtered)
        data_radial_all = fig4vis(ax_radial_all)
        writer.img_many("Radial Spectra", {f'radial_power_spectrum_{c}': data_radial_all})

    for t in powers:
        if not str.startswith(t, 'original'):
            if str.endswith(t, '_Y'):
                attenuations['Y'][t] = 10 * torch.log10(powers[t] / (powers['original_Y'] + eps))
                a[t] = 10 * torch.log10(powers[t] / (powers['original_Y'] + eps))
            if str.endswith(t, '_Cr'):
                attenuations['Cr'][t] = 10 * torch.log10(powers[t] / (powers['original_Cr'] + eps))
                a[t] = 10 * torch.log10(powers[t] / (powers['original_Cr'] + eps))
            if str.endswith(t, '_Cb'):
                attenuations['Cb'][t] = 10 * torch.log10(powers[t] / (powers['original_Cb'] + eps))
                a[t] = 10 * torch.log10(powers[t] / (powers['original_Cb'] + eps))

    # Visualize attenuation factor for each transformation
    ax_attenuation = vis_radial_spectra(radii, attenuations['Y'], log_scale=False)
    data_attenuation = fig4vis(ax_attenuation)
    writer.img_many("Radial Spectra", {'attenuation_factor_Y': data_attenuation})

    ax_attenuation = vis_radial_spectra(radii, attenuations['Cr'], log_scale=False)
    data_attenuation = fig4vis(ax_attenuation)
    writer.img_many("Radial Spectra", {'attenuation_factor_Cr': data_attenuation})

    ax_attenuation = vis_radial_spectra(radii, attenuations['Cb'], log_scale=False)
    data_attenuation = fig4vis(ax_attenuation)
    writer.img_many("Radial Spectra", {'attenuation_factor_Cb': data_attenuation})

    # Visualize the attenuation factors for each transformation
    ax_attenuation = vis_radial_spectra(radii, a, log_scale=False)
    data_attenuation = fig4vis(ax_attenuation)
    writer.img_many("Radial Spectra", {'attenuation_factor': data_attenuation})

    worst_case = {c: {} for c in channels}
    for c in channels:
        stacked_attenuations_db = torch.stack([attenuations[c][t] for t in attenuations[c] if t != f'original_{c}'])

        worst_case[c]['amplification'] = stacked_attenuations_db.max(dim=0).values
        worst_case[c]['attenuation'] = stacked_attenuations_db.min(dim=0).values
        worst_case[c]['abs'] = stacked_attenuations_db.abs().max(dim=0).values
        ax_worst = vis_radial_spectra(radii, worst_case[c], log_scale=False)
        data_worst = fig4vis(ax_worst)
        writer.img_many("Radial Spectra", {f'worst_case_{c}': data_worst})

    # ------------------------------------- Save results ----------------------------------------

    print(f"Frequency analysis completed. Results saved in {config.log_dir} directory.")


def test_mask_ycrcb(**kwargs):
    config._parse(kwargs)
    channels = ['Y', 'Cb', 'Cr']
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ----------------------- [Option 1] Load attenuations --------------------------
    results = torch.load(config.load_path_freq_analysis)
    radii = torch.linspace(0, 0.5, steps=config.num_bins + 1, device=device)
    worst_case_abs = results['worst_case']

    writer = Visualizer()

    for c in channels:
        profile = worst_case_abs[c]['abs']

        ax_worst = vis_radial_spectrum(radii, profile, 'worst_case', log_scale=False)
        data_worst = fig4vis(ax_worst)
        writer.img_many("Radial Spectra", {f'worst_case_{c}': data_worst})

        normalized_attenuation = normalize_spectrum(profile)
        ax_normalized = vis_radial_spectrum(radii, normalized_attenuation, 'normalized', log_scale=False)
        data_normalized = fig4vis(ax_normalized)
        writer.img_many("Radial Spectra", {f'normalized_attenuation_{c}': data_normalized})

        radial_mask = radial_profile_to_mask(radii, normalized_attenuation, H=512, W=512, threshold=None, device=device)

        ax = vis_image(at.tonumpy(radial_mask.unsqueeze(0)), greyscale=True)
        data = fig4vis(ax)
        writer.img_many(f"Mask", {f'radial_mask_{c}': data})

        power_mask, phase_mask = compute_radial_frequency(radial_mask.unsqueeze(0).unsqueeze(0), torch.zeros_like(radial_mask).unsqueeze(0).unsqueeze(0), radii)

        ax_radial_all = vis_radial_spectrum(radii, power_mask, 'radial_mask')
        data_radial_all = fig4vis(ax_radial_all)
        writer.img_many("Radial Spectra", {f'radial_power_spectrum_{c}': data_radial_all})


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

    # test_mask(**kwargs)
    frequency_analysis(**kwargs)
    # frequency_analysis_ycrcb(**kwargs)
    # test_mask_ycrcb(**kwargs)
