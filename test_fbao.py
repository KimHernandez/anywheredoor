from __future__ import  absolute_import

import matplotlib
import torch
import numpy as np

from data.dataloader import get_dataloader
from data.dataset import TestDataset
from data.util import get_num_classes
from model import FasterRCNNVGG16
from trainer import FasterRCNNTrainer
from utils.config import config

from utils.eval_tool import eval_asr_transformations


# fix for ulimit
# https://github.com/pytorch/pytorch/issues/973#issuecomment-346405667
import resource

rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (min(20480, rlimit[1]), rlimit[1]))

matplotlib.use('agg')


def test_fbao(**kwargs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config._parse(kwargs)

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

        
    # -------------------------------- Evaluation -----------------------------------
    results = eval_asr_transformations(test_dataloader,
                                       faster_rcnn, 
                                       test_num=config.test_num_samples)

    asr_string = "\n".join([f"{t:<25}{results[t]['total_attacks']:<10}{results[t]['successful_attacks']:<15}{results[t]['asr']:<10.4f}{np.mean(results[t]['pred_scores']):<10.4f}{np.std(results[t]['pred_scores']):<15.4f}{np.mean(results[t]['iou']):<10.4f}{np.std(results[t]['iou']):<10.4f}" for t in results])
    print(f"{'Transformation':<25}{'Total':<10}{'Successful':<15}{'ASR':<10}{'Mean Pred':<10}{'Std Pred':<15}{'Mean IoU':<10}{'Std IoU':<10}\n{asr_string}")

    trainer.writer.log(f"{'Transformation':<25}{'Total attacks':<15}{'Successful attacks':<15}{'ASR':<15}{'Mean Prediction':<15}{'Std Prediction':<15}{'Mean IoU':<15}{'Std IoU':<15}\n{asr_string}")
        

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

    test_fbao(**kwargs)
