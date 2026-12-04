from __future__ import  absolute_import
import os
import random

import matplotlib
import torch
from tqdm import tqdm
import numpy as np

import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from torch.utils import data as data_
from data.util import get_num_classes, resize_bbox
from data.dataloader import get_dataloader
from data.dataset import TestDataset, Dataset, inverse_normalize, clip_image, preprocess
from model import FasterRCNNVGG16
from model.trigger_generator import TriggerDisentangle
from trainer import FasterRCNNTrainer

from utils import array_tool as at
from utils.config import config
from utils.vis_tool import draw_bbox, vis_image, fig4vis
from utils.eval_tool import eval, eval_asr
from utils.backdoor_tool import bbox_label_poisoning, poison_image, generate_modes


# fix for ulimit
# https://github.com/pytorch/pytorch/issues/973#issuecomment-346405667
import resource

rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (min(20480, rlimit[1]), rlimit[1]))

matplotlib.use('agg')


def main(debug, image_name):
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
    trainer = FasterRCNNTrainer(faster_rcnn, opt=config).to(device)
    
    if config.load_path:
        trainer.load(config.load_path)
        print(f"Loaded pretrained model from {config.load_path}")

    # Load attack model and optimizer
    atk_model = TriggerDisentangle(config.epsilon, 3, (config.mask_size, config.mask_size), config.input_dim, device)
    atk_optimizer = torch.optim.Adam(atk_model.parameters(), lr=config.lr_atk, betas=(config.beta_1, config.beta_2))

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
        atk_bbox_, atk_label_, modified_bbox = bbox_label_poisoning(bbox=bbox_,
                                                                            label_=label_,
                                                                            image_size=(img.shape[2], img.shape[3]),
                                                                            num_classes=n_fg_class,
                                                                            attack_type=config.attack_type,
                                                                            target_class=config.target_class)
        
        atk_img, trigger, padded_trigger = poison_image(img, atk_model, modified_bbox)

        result = stealth_metrics(debug=debug, clean_img=img, atk_img=atk_img, trigger=trigger, padded_trigger=padded_trigger, writer=trainer.writer)

        for metric_name, metric_value in result.items():
            metric_values.setdefault(metric_name, []).append(metric_value)

    else:
        for ii, (img, bbox_, label_, scale) in tqdm(enumerate(training_dataloader), total=len(training_set)):
            scale = at.scalar(scale)

            # Move data to device (GPU or CPU)
            img, bbox, label = img.to(device).float(), bbox_.to(device), label_.to(device)

            # -------------------------------- Backdoor Injection --------------------------------
            # Poison the bounding boxes and labels for the given attack type and target class
            atk_bbox_, atk_label_, modified_bbox = bbox_label_poisoning(bbox=bbox_,
                                                                                label_=label_,
                                                                                image_size=(img.shape[2], img.shape[3]),
                                                                                num_classes=n_fg_class,
                                                                                attack_type=config.attack_type,
                                                                                target_class=config.target_class)
            
            atk_img, trigger, padded_trigger = poison_image(img, atk_model, modified_bbox)

            result = stealth_metrics(debug=debug, clean_img=img, atk_img=atk_img, trigger=trigger, padded_trigger=padded_trigger, writer=trainer.writer)

            for metric_name, metric_value in result.items():
                metric_values.setdefault(metric_name, []).append(metric_value)

    average_results = {
        metric_name: float(np.mean(values))
        for metric_name, values in metric_values.items()
    }

    print_metrics(average_results['l2_norm'], average_results['psnr'], average_results['ssim'])
    print(f"Stealth analysis completed. Results saved in {config.log_dir} directory.")


def print_metrics(l2_norm, psnr, ssim):
    print("====================================")
    print("Metrics for the entire image:")
    print(f"L2 norm: {l2_norm}")
    print(f"PSNR: {psnr}")
    print(f"SSIM: {ssim}")
    print("====================================")


def stealth_metrics(debug, clean_img, atk_img, trigger, padded_trigger, writer):
    result = {}

    # -------------------------------- Start stealth analysis -----------------------------------
    clean_img_ = inverse_normalize(at.tonumpy(clean_img.squeeze(0)))
    atk_img_ = inverse_normalize(at.tonumpy(atk_img.squeeze(0)))

    delta = atk_img_ - clean_img_
    # print(delta.min(), delta.max(), delta.mean(), delta.std())

    if debug:
        ax = vis_image(clean_img_)
        data = fig4vis(ax)
        writer.img_many(f"Images", {f'clean_image': data})

        ax = vis_image(atk_img_)
        data = fig4vis(ax)
        writer.img_many(f"Images", {f'atk_image': data})

        trigger_vis = (trigger.detach().cpu() / config.epsilon).clamp(0, 1)
        writer.img_many("Trigger", {"trigger": trigger_vis})

        padded_trigger_vis = (padded_trigger.detach().cpu() / config.epsilon).clamp(0, 1)
        writer.img_many("Trigger", {"padded trigger": padded_trigger_vis})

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

    if debug:
        print_metrics(relative_diff.item(), psnr, ssim)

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
    debug = False # True | False
    # image_name = "001888" #cat
    # image_name = "001911" #airplane in blue sky
    # image_name = "001972" #dog
    # image_name = "000225" #sheep
    image_name = None # "XXXX" | None for random image

    if debug==False and image_name is not None:
        raise ValueError("If debug is False, please set image_name to None")

    main(debug=debug, image_name=image_name)
