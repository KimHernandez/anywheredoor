import torch
import torch.nn as nn

import time
import os

from utils import array_tool as at
from utils.meter import AverageValueMeter

from collections import namedtuple

LossTuple = namedtuple('LossTuple',
                       ['rpn_loc_loss',
                        'rpn_cls_loss',
                        'roi_loc_loss',
                        'roi_cls_loss',
                        'total_loss'
                        ])

class BaseModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.meters = {k: AverageValueMeter() for k in LossTuple._fields}  # average loss

    def load(self, path, map_location=None):
        if map_location is None:
            map_location = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        state_dict = torch.load(path, map_location=map_location)
        self.load_state_dict(state_dict)
        return self

    def get_optimizer(self, params, opt):
        if opt.use_adam_atk:
            return torch.optim.Adam(params, lr=opt.lr_atk)
        return torch.optim.SGD(params, lr=opt.lr_atk, momentum=0.9)
    
    def update_meters(self, losses):
        loss_d = {k: at.scalar(v) for k, v in losses._asdict().items()}
        for key, meter in self.meters.items():
            meter.add(loss_d[key])

    def reset_meters(self):
        for meter in self.meters.values():
            meter.reset()

    def get_meter_data(self):
        return {k: v.value()[0] for k, v in self.meters.items()}
    
    def str_meter_data(self):
        meter_data = self.get_meter_data()
        meter_str = '\n'.join([f"\t{k}: {v:.4f}" for k, v in meter_data.items()])
        return meter_str

    def save(self, **kwargs):
        timestr = time.strftime("%Y-%m-%d_%H-%M-%S")
        save_path = f"checkpoints/{timestr}"
        for k_, v_ in kwargs.items():
            save_path += f'_{v_}'
        save_dir = os.path.dirname(save_path)
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        torch.save(self.state_dict(), save_path)


class Meters():
    def __init__(self):
        self.meters = {k: AverageValueMeter() for k in LossTuple._fields}  # average loss

    def update_meters(self, losses):
        loss_d = {k: at.scalar(v) for k, v in losses._asdict().items()}
        for key, meter in self.meters.items():
            meter.add(loss_d[key])

    def reset_meters(self):
        for meter in self.meters.values():
            meter.reset()

    def get_meter_data(self):
        return {k: v.value()[0] for k, v in self.meters.items()}
    
    def str_meter_data(self):
        meter_data = self.get_meter_data()
        meter_str = '\n'.join([f"\t{k}: {v:.4f}" for k, v in meter_data.items()])
        return meter_str
