from pprint import pprint

# Default Configs for training
# NOTE that, config items could be overwriten by passing argument through command line.
# e.g. voc-data-dir='./data/'

class Config:
    # data
    dataset = 'voc2007' #or coco or voc2007_2012
    data_dir = '../datasets/VOCdevkit/'
    min_size = 600  # image resize
    max_size = 1000 # image resize
    num_workers = 2
    test_num_workers = 1
    train_num_samples = None  # None | int, None for full dataset
    test_num_samples = None   # None | int, None for full dataset

    # AnywhereDoor specific
    poison_rate = 0.5 # default: 0.5
    epsilon = 0.05
    mask_size = 30
    input_dim = 20
    lr_atk = 0.1
    beta_1 = 0.5
    beta_2 = 0.999

    # sigma for l1_smooth_loss
    rpn_sigma = 3.
    roi_sigma = 1.

    attack_type = 'd'
    target_class = 14

    # param for optimizer
    # 0.0005 in origin paper but 0.0001 in tf-faster-rcnn
    weight_decay = 0.0005
    lr_decay = 0.1  # 1e-3 -> 1e-4
    lr = 1e-3

    # visualisation
    plot_every = 100  # visualise every N iterations
    plot_image_every = 500
    plot_image = True # visualise image or not
    log_dir = "runs_anywheredoor" # tensorboard log dir

    # training
    epoch = 14
    checkpoint_epoch = 0

    use_adam = False # Use Adam optimizer
    use_drop = False # use dropout in RoIHead

    # model
    load_path = "model/fasterrcnn_12211511_0.701052458187_torchvision_pretrain.pth"
    load_path_atk = None

    # Robustness Analysis
    severity_levels = ['light']
    transform_params = {
        'original': {},
        'rotation': {
            'light': 5,
            'medium': 15,
            'heavy': 30
        },
        'elastic_transform': {
            'light': 10,
            'medium': 25,
            'heavy': 40
        },
        'resize': {
            'light': 0.9,
            'medium': 0.75,
            'heavy': 0.5
        },
        'bbox_crop': {
            'light': 0.01,
            'medium': 0.05,
            'heavy': 0.1
        },
        'webp_compression': {
            'light': 90,
            'medium': 70,
            'heavy': 50
        },
        'jpeg_compression': {
            'light': 90,
            'medium': 70,
            'heavy': 50
        },
        'downscale': {
            'light': 0.75,
            'medium': 0.5,
            'heavy': 0.25
        },
        'blur': {
            'light': 3,
            'medium': 7,
            'heavy': 11
        },
        'gaussian_noise': {
            'light': 0.02,
            'medium': 0.05,
            'heavy': 0.1
        },
        'sharpen': {
            'light': (0.1, 0.2),
            'medium': (0.2, 0.4),
            'heavy': (0.4, 0.7)
        },
        'spatter': {
            'light': (0.1, 0.3),
            'medium': (0.2, 0.5),
            'heavy': (0.3, 0.6)
        },
        'random_contrast': {
            'light': 0.1,
            'medium': 0.2,
            'heavy': 0.3
        }
    }

    def _parse(self, kwargs):
        state_dict = self._state_dict()
        for k, v in kwargs.items():
            if k not in state_dict:
                raise ValueError(f"UnKnown Option: {k}")
            
            value = self._parse_value(v)

            setattr(self, k, value)

        print('======user config========')
        pprint(self._state_dict())
        print('==========end============')

    def _state_dict(self):
        return {k: getattr(self, k) for k in Config.__dict__.keys() \
                if not k.startswith('_')}
    
    def _parse_value(self, value):
        if value[:4] == 'int_':
            return int(value[4:])
        elif value[:6] == 'float_':
            return float(value[6:])
        elif value.lower() == 'true':
            return True
        elif value.lower() == 'false':
            return False
        elif value.lower() == 'none':
            return None
        elif value[:5] == 'list_':
            return [self._parse_value(v) for v in value[5:].split(',')]
        else:
            return value

config = Config()
