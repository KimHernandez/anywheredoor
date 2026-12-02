from __future__ import  absolute_import
import os
import random

import matplotlib
import torch
from tqdm import tqdm
import numpy as np

from torch.utils import data as data_
from data.util import get_num_classes
from data.dataloader import get_dataloader
from data.dataset import TestDataset, Dataset, inverse_normalize, clip_image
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


def train(**kwargs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config._parse(kwargs)

    # Load training dataset
    training_set, training_dataloader = get_dataloader(dataset=Dataset(config),
                                         num_subset=config.train_num_samples,   # [Optional] choose subset of training dataset
                                         shuffle=True,                          # Random shuffling
                                         pin_memory=False,
                                         num_workers=config.num_workers         # #subprocesses for data loading
                                         )     
    print(f"Training dataset size: {len(training_set)} samples")

    # Load test dataset
    test_set, test_dataloader = get_dataloader(dataset=TestDataset(config),
                                     num_subset=config.test_num_samples,    # [Optional] choose subset of test dataset
                                     shuffle=False,                         # No random shuffling
                                     pin_memory=True,                       # Copy tensors into CUDA pinned memory before returning them
                                     num_workers=config.test_num_workers)   # #subprocesses for data laoding
    print(f"Test dataset size: {len(test_set)} samples")
    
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

    lr_ = config.lr

    # -------------------------------- Training Loop -----------------------------------
    for epoch in range(config.checkpoint_epoch, config.epoch):
        trainer.reset_meters()
        atk_model.reset_meters()

        modes = generate_modes(len(training_set))

        for ii, (img, bbox_, label_, scale) in tqdm(enumerate(training_dataloader), total=len(training_set)):
            scale = at.scalar(scale)
            mode = modes[ii]

            # Move data to device (GPU or CPU)
            img, bbox, label = img.to(device).float(), bbox_.to(device), label_.to(device)

            if mode == "poison":
                # -------------------------------- Backdoor Injection --------------------------------
                # Poison the bounding boxes and labels for the given attack type and target class
                atk_bbox_, atk_label_, modified_bbox = bbox_label_poisoning(bbox=bbox_,
                                                                            label_=label_,
                                                                            image_size=(img.shape[2], img.shape[3]),
                                                                            num_classes=n_fg_class,
                                                                            attack_type=config.attack_type,
                                                                            target_class=config.target_class)

                atk_img, trigger, padded_trigger = poison_image(img, atk_model, modified_bbox)

                # ----------------------------------- Forward Pass -----------------------------------
                atk_bbox, atk_label = atk_bbox_.to(device), atk_label_.to(device)
                losses = trainer.forward(atk_img, atk_bbox, atk_label, scale)
            else:
                losses = trainer.forward(img, bbox, label, scale)

            loss = losses.total_loss

            # ---------------------------------- Backpropagation ---------------------------------
            atk_optimizer.zero_grad()
            trainer.optimizer.zero_grad()
            loss.backward()

            atk_optimizer.step()
            trainer.optimizer.step()

            # Update loss metrics
            if mode == "clean":
                trainer.update_meters(losses)
            elif mode == "poison":
                atk_model.update_meters(losses)

            # -------------------------------- Visualization -----------------------------------
            if (ii + 1) % config.plot_every == 0:
                try:
                    # Plot loss
                    trainer.writer.plot_many("trainer", trainer.get_meter_data())
                    trainer.writer.plot_many("poison", atk_model.get_meter_data())

                    if config.plot_image and (ii + 1) % config.plot_image_every == 0:
                        if mode == "poison":
                            # Plot benign image ground truth and benign image predict bboxes
                            ori_img_ = inverse_normalize(at.tonumpy(img[0]))
                            gt_img = draw_bbox(config.dataset, ori_img_, at.tonumpy(bbox_[0]), at.tonumpy(label_[0]))
                            trainer.writer.img_many("Benign Image", {'Ground truth': gt_img})
                            
                            _bboxes, _labels, _scores = trainer.faster_rcnn.predict([ori_img_], visualize=True)
                            pred_img = draw_bbox(config.dataset, ori_img_, at.tonumpy(_bboxes[0]), at.tonumpy(_labels[0]).reshape(-1), at.tonumpy(_scores[0]))
                            trainer.writer.img_many("Benign Image", {'Predicted': pred_img})

                            # Plot triggered ground truth and predict bboxes
                            atk_img_ = inverse_normalize(at.tonumpy(atk_img[0]))
                            gt_img = draw_bbox(config.dataset, atk_img_, at.tonumpy(atk_bbox_[0]), at.tonumpy(atk_label_[0]))
                            trainer.writer.img_many("Triggered Image", {'Ground truth': gt_img})

                            _bboxes, _labels, _scores = trainer.faster_rcnn.predict([atk_img_], visualize=True)
                            atk_pred_img = draw_bbox(config.dataset, atk_img_, at.tonumpy(_bboxes[0]), at.tonumpy(_labels[0]).reshape(-1), at.tonumpy(_scores[0]))
                            trainer.writer.img_many("Triggered Image", {'Predicted': atk_pred_img})

                            trigger_vis = (trigger.detach().cpu() / config.epsilon).clamp(0, 1)
                            trainer.writer.img_many("Trigger", {"trigger": trigger_vis})

                            padded_trigger_vis = (padded_trigger.detach().cpu() / config.epsilon).clamp(0, 1)
                            trainer.writer.img_many("Trigger", {"padded trigger": padded_trigger_vis})

                except RuntimeError:
                    pass


        map_results = eval(test_dataloader, faster_rcnn, test_num=config.test_num_samples)
        trainer.writer.plot('benign_map', map_results['map_by_iou'][0.5])

        result = eval_asr(test_dataloader, faster_rcnn, atk_model, test_num=config.test_num_samples)
        trainer.writer.plot('ASR', result['asr'])

        lr_ = trainer.faster_rcnn.optimizer.param_groups[0]['lr']
        map_string = "\n".join([f"\tmap@{key:<.2f}: {map_results['map_by_iou'][key]:<.3f}" for key in map_results['map_by_iou']])
        log_info = f"\tlr: {lr_}\n" + \
                   map_string + "\n" + \
                   f"\tmap@0.5:0.95: {map_results['map']:<.3f}\n" + \
                   f"Trainer loss:\n{trainer.str_meter_data()}\n" + \
                   f"Poison loss:\n{atk_model.str_meter_data()}\n"

        asr_string = "\n".join([f"{result['total_attacks']:<10}{result['successful_attacks']:<15}{result['asr']:<10.4f}{np.mean(result['pred_scores']):<10.4f}{np.std(result['pred_scores']):<15.4f}{np.mean(result['iou']):<10.4f}{np.std(result['iou']):<10.4f}"])
        
        print(f"Epoch {epoch}\nLog info:\n{log_info}")
        print(f"{'Total':<10}{'Successful':<15}{'ASR':<10}{'Mean Pred':<10}{'Std Pred':<15}{'Mean IoU':<10}{'Std IoU':<10}\n{asr_string}")
        trainer.writer.log(log_info)

        filename = f"generator_{config.attack_type}_{epoch}_{map_results['map_by_iou'][0.5]}_{map_results['map']}_{result['asr']}"
        best_path_ = trainer.save(filename=filename)
        best_path2_ = atk_model.save(filename=filename)

        if epoch == 9:
            trainer.faster_rcnn.scale_lr(config.lr_decay)
            lr_ = lr_ * config.lr_decay

        if epoch == 13: 
            break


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

    train(**kwargs)
