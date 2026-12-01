from __future__ import  absolute_import
from __future__ import  division
import torch as t
from torch.utils.data import ConcatDataset
from data.voc_dataset import ConcatVOCBboxDataset, VOCBboxDataset
from data.coco_dataset import COCOBboxDataset
from skimage import transform as sktsf
from torchvision import transforms as tvtsf
import torchvision.transforms.functional as F
from data import util
import numpy as np
from utils.config import config
from utils import array_tool as at


IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)
IMAGENET_MIN  = ((np.array([0,0,0]) - np.array(IMAGENET_DEFAULT_MEAN)) / np.array(IMAGENET_DEFAULT_STD)).min()
IMAGENET_MAX  = ((np.array([1,1,1]) - np.array(IMAGENET_DEFAULT_MEAN)) / np.array(IMAGENET_DEFAULT_STD)).max()


# Ensure pixel values are valid after applying the trigger
def clip_image(img):
    return t.clamp(img, IMAGENET_MIN, IMAGENET_MAX)


def resize_image(img, size):
    return t.nn.functional.interpolate(img, size=size, mode='bilinear', align_corners=False)


def inverse_normalize(img):
    # approximate un-normalize for visualize
    return (img * 0.225 + 0.45).clip(min=0, max=1) * 255


def normalize_image(img):
    """
    img: torch.Tensor, shape (C, H, W)], range [IMAGENET_MIN, IMAGENET_MAX]
    Return image in [0, 1] range
    """
    return inverse_normalize(at.tonumpy(img)) / 255.0


def pytorch_normalize(img, grad=False):
    """
    https://github.com/pytorch/vision/issues/223
    return appr -1~1 RGB
    """ 
    normalize = tvtsf.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225])

    if grad:
        img = normalize(img)
        return img
    else:
        img = normalize(t.from_numpy(img))
        return img.numpy()


def caffe_normalize(img):
    """
    return appr -125-125 BGR
    """
    img = img[[2, 1, 0], :, :]  # RGB-BGR
    img = img * 255
    mean = np.array([122.7717, 115.9465, 102.9801]).reshape(3, 1, 1)
    img = (img - mean).astype(np.float32, copy=True)
    return img


def preprocess(img, min_size=600, max_size=1000):
    """Preprocess an image for feature extraction.

    The length of the shorter edge is scaled to :obj:`self.min_size`.
    After the scaling, if the length of the longer edge is longer than
    :param min_size:
    :obj:`self.max_size`, the image is scaled to fit the longer edge
    to :obj:`self.max_size`.

    After resizing the image, the image is subtracted by a mean image value
    :obj:`self.mean`.

    Args:
        img (~numpy.ndarray): An image. This is in CHW and RGB format.
            The range of its value is :math:`[0, 255]`.

    Returns:
        ~numpy.ndarray: A preprocessed image.

    """
    C, H, W = img.shape
    scale1 = min_size / min(H, W)
    scale2 = max_size / max(H, W)
    scale = min(scale1, scale2)
    img = img / 255.
    img = sktsf.resize(img, (C, H * scale, W * scale), mode='reflect',anti_aliasing=False)
    # both the longer and shorter should be less than
    # max_size and min_size
    normalize = pytorch_normalize

    return normalize(img)


class Transform(object):

    def __init__(self, min_size=600, max_size=1000):
        self.min_size = min_size
        self.max_size = max_size

    def __call__(self, in_data):
        img, bbox, label = in_data
        _, H, W = img.shape
        img = preprocess(img, self.min_size, self.max_size)
        _, o_H, o_W = img.shape
        scale = o_H / H
        bbox = util.resize_bbox(bbox, (H, W), (o_H, o_W))

        # horizontally flip
        img, params = util.random_flip(
            img, x_random=True, return_param=True)
        bbox = util.flip_bbox(
            bbox, (o_H, o_W), x_flip=params['x_flip'])

        return img, bbox, label, scale


class Dataset:
    def __init__(self, config):
        self.config = config
        self.db = self.get_db()
        self.tsf = Transform(config.min_size, config.max_size)

    def get_db(self):
        if self.config.dataset == 'voc2007':
            return VOCBboxDataset(self.config.data_dir)
        elif self.config.dataset == 'voc2007_2012':
            db2007 = VOCBboxDataset(self.config.data_dir, year='2007')
            db2012 = VOCBboxDataset(self.config.data_dir, year='2012')
            return ConcatVOCBboxDataset([db2007, db2012])
        elif self.config.dataset == 'coco':
            return COCOBboxDataset(self.config.data_dir)
        else:
            raise ValueError(f'unsupported dataset {config.dataset}')

    def __getitem__(self, idx):
        ori_img, bbox, label, difficult = self.db.get_example(idx)

        img, bbox, label, scale = self.tsf((ori_img, bbox, label))
        # TODO: check whose stride is negative to fix this instead copy all
        # some of the strides of a given numpy array are negative.
        return img.copy(), bbox.copy(), label.copy(), scale

    def __len__(self):
        return len(self.db)


class TestDataset:
    def __init__(self, config, split='test', use_difficult=True):
        self.config = config
        
        if config.dataset == 'voc2007' or config.dataset == 'voc2007_2012':
            self.db = VOCBboxDataset(config.data_dir, split=split, use_difficult=use_difficult)
        elif config.dataset == 'coco':
            self.db = COCOBboxDataset(config.data_dir, split='val2017')
        else:
            raise ValueError(f'unsupported dataset {config.dataset}')

    def __getitem__(self, idx):
        ori_img, bbox, label, difficult = self.db.get_example(idx)
        # img = preprocess(ori_img)

        _, H, W = ori_img.shape
        img = preprocess(ori_img, config.min_size, config.max_size)
        _, o_H, o_W = img.shape
        scale = o_H / H
        bbox = util.resize_bbox(bbox, (H, W), (o_H, o_W))

        return img, img.shape[1:], bbox, label, difficult

    def __len__(self):
        return len(self.db)
