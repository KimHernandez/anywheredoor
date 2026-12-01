from __future__ import  absolute_import
import itertools
import os

import matplotlib
import torch
from tqdm import tqdm
import numpy as np

from data.dataloader import get_dataloader
from data.dataset import Dataset, TestDataset, inverse_normalize, clip_image
from data.util import get_num_classes
from model import FasterRCNNVGG16
from model.base_model import Meters
from torch.utils import data as data_
from trainer import FasterRCNNTrainer
from utils import array_tool as at
from utils.vis_tool import draw_bbox
from utils.eval_tool import eval
from utils.config import config

from utils.backdoor_tool import bbox_label_poisoning, poison_region, generate_modes
from utils.eval_tool import eval_asr


# fix for ulimit
# https://github.com/pytorch/pytorch/issues/973#issuecomment-346405667
import resource

rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (min(20480, rlimit[1]), rlimit[1]))

matplotlib.use('agg')


def train_fbao(**kwargs):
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

    lr_ = config.lr

    # Create loss meters
    poison_meter = Meters()

    # -------------------------------- Training Loop -----------------------------------
    for epoch in range(config.checkpoint_epoch, config.epoch):
        trainer.reset_meters()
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

                # ---------------------------------- Frequency Trigger ---------------------------------
                atk_img = img.clone()
                for bbox in modified_bbox:
                    mask_tensor = torch.zeros((img.shape[2], img.shape[3]), dtype=torch.uint8)

                    ymin, xmin, ymax, xmax = [int(x) for x in bbox]
                    mask_tensor[ymin:ymax, xmin:xmax] = 1

                    poisoned_region = poison_region(img, mask_tensor)

                    atk_img[:, :, ymin:ymax, xmin:xmax] = poisoned_region

                atk_img = clip_image(atk_img)
                
                atk_bbox, atk_label = atk_bbox_.to(device), atk_label_.to(device)
                losses = trainer.forward(atk_img, atk_bbox, atk_label, scale)
            else:
                losses = trainer.forward(img, bbox, label, scale)

            loss = losses.total_loss

            # ---------------------------------- Backpropagation ---------------------------------
            # Zero gradients, perform backpropagation
            trainer.optimizer.zero_grad()
            loss.backward()

            # Update model parameters based on gradients
            trainer.optimizer.step()

            # Update loss metrics
            if mode == "clean":
                trainer.update_meters(losses)
            elif mode == "poison":
                poison_meter.update_meters(losses)

            # -------------------------------- Visualization -----------------------------------
            if (ii + 1) % config.plot_every == 0:
                try:
                    # Plot loss
                    trainer.writer.plot_many("trainer", trainer.get_meter_data())
                    trainer.writer.plot_many("poison", poison_meter.get_meter_data())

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

                except RuntimeError:
                    pass

        
        # -------------------------------- Evaluation -----------------------------------
        eval_result, eval_result05095 = eval(test_dataloader, faster_rcnn, test_num=config.test_num_samples)
        results = eval_asr(trainer.writer, test_dataloader, 
                          faster_rcnn, 
                          test_num=config.test_num_samples)

        trainer.writer.plot('map0.5', eval_result['map'])

        asr_string = "\n".join([f"{results['total_attacks']:<10}{results['successful_attacks']:<15}{results['asr']:<10.4f}{np.mean(results['pred_scores']):<10.4f}{np.std(results['pred_scores']):<15.4f}{np.mean(results['iou']):<10.4f}{np.std(results['iou']):<10.4f}"])
    
        trainer.writer.log(f"{'Total attacks':<15}{'Successful attacks':<15}{'ASR':<15}{'Mean Prediction':<15}{'Std Prediction':<15}{'Mean IoU':<15}{'Std IoU':<15}\n{asr_string}")
        trainer.writer.plot('ASR', results['asr'])
        
        lr_ = trainer.faster_rcnn.optimizer.param_groups[0]['lr']
        log_info = f"\tlr: {lr_}\n\tmap0.5: {eval_result['map']}\n\tmap0.5:0.95: {eval_result05095['map']}\n" + \
                   f"Trainer loss:\n{trainer.str_meter_data()}\n" + \
                   f"Poison loss:\n{poison_meter.str_meter_data()}\n"
        
        print(f"Epoch {epoch}\nLog info:\n{log_info}")
        print(f"{'Total':<10}{'Successful':<15}{'ASR':<10}{'Mean Pred':<10}{'Std Pred':<15}{'Mean IoU':<10}{'Std IoU':<10}\n{asr_string}")
        trainer.writer.log(log_info)
        
        filename = f"{config.attack_type}_{epoch}_{eval_result['map']}_{eval_result05095['map']}_{results['asr']}"
        best_path_ = trainer.save(best_asr=filename)

        # Adjust learning rate and attack parameters based on epoch milestones
        if epoch == 15:
            lr_ = lr_ * config.lr_decay
            trainer.faster_rcnn.scale_lr(config.lr_decay)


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

    train_fbao(**kwargs)
