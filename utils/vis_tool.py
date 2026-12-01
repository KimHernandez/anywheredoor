import time

import numpy as np
import matplotlib
import torch as t

from torch.utils.tensorboard import SummaryWriter

import datetime as dt
import time

matplotlib.use('Agg')
from matplotlib import pyplot as plot

from data.voc_dataset import VOC_BBOX_LABEL_NAMES
from data.coco_dataset import COCO_BBOX_LABEL_NAMES

from utils.config import config


def vis_image(img, greyscale=False, ax=None):
    """Visualize a color image.

    Args:
        img (~numpy.ndarray): An array of shape :math:`(3, height, width)`.
            This is in RGB format and the range of its value is
            :math:`[0, 255]`.
        ax (matplotlib.axes.Axis): The visualization is displayed on this
            axis. If this is :obj:`None` (default), a new axis is created.

    Returns:
        ~matploblib.axes.Axes:
        Returns the Axes object with the plot for further tweaking.

    """

    if ax is None:
        fig = plot.figure()
        ax = fig.add_subplot(1, 1, 1)
    # CHW -> HWC
    img = img.transpose((1, 2, 0))
    ax.imshow(np.clip(img, 0, 255).astype(np.uint8), cmap='gray') if greyscale else ax.imshow(img.astype(np.uint8))
    return ax

def vis_std(img, cmap, ax=None):
    if ax is None:
        fig = plot.figure()
        ax = fig.add_subplot(1, 1, 1)
    img = img.transpose((1, 2, 0))
    ax.imshow(img, cmap=cmap)
    return ax


def vis_fft_spectrum(spectrum, nx, ny, ax=None):
    """Visualize the magnitude/phase spectrum of a Fourier transform.

    Args:
        spectrum (~numpy.ndarray): An array of shape :math:`(height, width)`.
            This represents the magnitude or phase spectrum of a Fourier transform.
        ax (matplotlib.axes.Axis): The visualization is displayed on this
            axis. If this is :obj:`None` (default), a new axis is created.

    Returns:
        ~matploblib.axes.Axes:
        Returns the Axes object with the plot for further tweaking.
    """

    if ax is None:
        fig = plot.figure()
        ax = fig.add_subplot(1, 1, 1)
    ax.imshow(spectrum, cmap='gray', extent=(-nx/2,nx/2,-ny/2,ny/2))
    return ax


def fft_to_image(fft, type):
    if type == "magnitude":
        fft_mag_shift = t.fft.fftshift(fft, dim=(-2, -1))
        magnitude_img = normalize(t.log1p(fft_mag_shift))
        return magnitude_img
    
    if type == "phase":
        fft_phase_shift = t.fft.fftshift(fft, dim=(-2, -1))
        phase_img = (fft_phase_shift + t.pi) / (2 * t.pi)
        return phase_img
    
    raise ValueError("Invalid type. Must be 'magnitude' or 'phase'.")

def normalize(x):
    xmin = x.amin(dim=(-2, -1), keepdim=True)
    xmax = x.amax(dim=(-2, -1), keepdim=True)
    return (x - xmin) / (xmax - xmin + 1e-8)

def vis_radial_spectrum(radii, spectrum, label, log_scale=True, ax=None):
    """Visualize multiple radial power spectra on the same plot.

    Args:
        radii_dict (dict of ~numpy.ndarray): A dictionary of arrays, each of shape :math:`(N,)`.
            Each array represents the radial distances from the center.
        spectrum_dict (dict of ~numpy.ndarray): A dictionary of arrays, each of shape :math:`(N,)`.
            Each array represents the spectrum corresponding to each radial distance for a different image.
        ax (matplotlib.axes.Axis): The visualization is displayed on this
            axis. If this is :obj:`None` (default), a new axis is created.

    Returns:
        ~matploblib.axes.Axes:
        Returns the Axes object with the plot for further tweaking.
    """
    if isinstance(radii, t.Tensor):
        radii = radii.detach().cpu().numpy()
    if isinstance(spectrum, t.Tensor):
        spectrum = spectrum.detach().cpu().numpy()

    fig = None
    if ax is None:
        fig = plot.figure()
        ax = fig.add_subplot(1, 1, 1)

    n = min(radii.shape[0], spectrum.shape[0])
    if log_scale:
        ax.semilogy(radii[:n], spectrum[:n], label=f'{label}')
    else:
        ax.plot(radii[:n], spectrum[:n], label=f'{label}')

    ax.set_xlabel('Radial Frequency')
    if log_scale:
        ax.set_ylabel('Power/Phase (log scale)')
    else:
        ax.set_ylabel('Power/Phase (dB)')
    ax.set_title('Radial Power/Phase Spectra')
    ax.grid(True, alpha=0.3)
        
    if fig is not None:
        leg = ax.legend(loc='center left', bbox_to_anchor=(1.0, 0.5))
        fig.add_artist(leg)
        fig.tight_layout()

    return ax


def vis_radial_spectra(radii, spectrum_dict, log_scale=True, ax=None):
    if ax is None:
        fig = plot.figure()
        ax = fig.add_subplot(1, 1, 1)

    for transformation in spectrum_dict:
        ax = vis_radial_spectrum(radii, spectrum_dict[transformation], label=transformation, log_scale=log_scale, ax=ax)
        
    leg = ax.legend(loc='center left', bbox_to_anchor=(1.0, 0.5))
    fig.add_artist(leg)
    fig.tight_layout()

    return ax


def vis_bbox(img, bbox, label=None, score=None, ax=None, dataset=None):
    """Visualize bounding boxes inside image.

    Args:
        img (~numpy.ndarray): An array of shape :math:`(3, height, width)`.
            This is in RGB format and the range of its value is
            :math:`[0, 255]`.
        bbox (~numpy.ndarray): An array of shape :math:`(R, 4)`, where
            :math:`R` is the number of bounding boxes in the image.
            Each element is organized
            by :math:`(y_{min}, x_{min}, y_{max}, x_{max})` in the second axis.
        label (~numpy.ndarray): An integer array of shape :math:`(R,)`.
            The values correspond to id for label names stored in
            :obj:`label_names`. This is optional.
        score (~numpy.ndarray): A float array of shape :math:`(R,)`.
             Each value indicates how confident the prediction is.
             This is optional.
        label_names (iterable of strings): Name of labels ordered according
            to label ids. If this is :obj:`None`, labels will be skipped.
        ax (matplotlib.axes.Axis): The visualization is displayed on this
            axis. If this is :obj:`None` (default), a new axis is created.

    Returns:
        ~matploblib.axes.Axes:
        Returns the Axes object with the plot for further tweaking.

    """
    if dataset == 'voc2007' or dataset == 'voc2007_2012':
        label_names = list(VOC_BBOX_LABEL_NAMES) + ['bg']
    elif dataset == 'coco':
        label_names = list(COCO_BBOX_LABEL_NAMES) + ['bg']

    # add for index `-1`
    if label is not None and not len(bbox) == len(label):
        raise ValueError('The length of label must be same as that of bbox')
    if score is not None and not len(bbox) == len(score):
        raise ValueError('The length of score must be same as that of bbox')

    # Returns newly instantiated matplotlib.axes.Axes object if ax is None
    ax = vis_image(img, ax=ax)

    # If there is no bounding box to display, visualize the image and exit.
    if len(bbox) == 0:
        return ax

    for i, bb in enumerate(bbox):
        xy = (bb[1], bb[0])
        height = bb[2] - bb[0]
        width = bb[3] - bb[1]
        ax.add_patch(plot.Rectangle(
            xy, width, height, fill=False, edgecolor='red', linewidth=2))

        caption = list()

        if label is not None and label_names is not None:
            lb = label[i]
            if not (-1 <= lb < len(label_names)):  # modfy here to add backgroud
                raise ValueError('No corresponding name is given')
            caption.append(label_names[lb])
        if score is not None:
            sc = score[i]
            caption.append('{:.2f}'.format(sc))

        if len(caption) > 0:
            ax.text(bb[1], bb[0],
                    ': '.join(caption),
                    style='italic',
                    bbox={'facecolor': 'white', 'alpha': 0.5, 'pad': 0})
    return ax


def fig2data(fig):
    """
    brief Convert a Matplotlib figure to a 4D numpy array with RGBA 
    channels and return it

    @param fig: a matplotlib figure
    @return a numpy 3D array of RGBA values
    """
    # draw the renderer
    fig.canvas.draw()

    # Get the RGBA buffer from the figure
    w, h = fig.canvas.get_width_height()
    buf = np.fromstring(fig.canvas.tostring_argb(), dtype=np.uint8)
    buf.shape = (w, h, 4)

    # canvas.tostring_argb give pixmap in ARGB mode. Roll the ALPHA channel to have it in RGBA mode
    buf = np.roll(buf, 3, axis=2)
    return buf.reshape(h, w, 4)


def fig4vis(fig):
    """
    convert figure to ndarray
    """
    ax = fig.get_figure()
    img_data = fig2data(ax).astype(np.int32)
    plot.close()
    # HWC->CHW
    return img_data[:, :, :3].transpose((2, 0, 1)) / 255.


def draw_bbox(dataset, *args, **kwargs):
    fig = vis_bbox(*args, **kwargs, dataset=dataset)
    data = fig4vis(fig)
    return data


class Visualizer(object):
    """
    wrapper for tensorboard SummaryWriter
    you can still access naive SummaryWriter function
    due to the implementation of `__getattr__`
    """

    def __init__(self):
        timezone_offset = +2.0 # UTC+2
        tzinfo = dt.timezone(dt.timedelta(hours=timezone_offset))
        run_id = f"{dt.datetime.now(tzinfo).strftime('%Y-%m-%d_%H-%M-%S')}_{config.attack_type}"
        self.writer = SummaryWriter(log_dir=f"{config.log_dir}/{run_id}")

        # e.g.('loss',23) the 23th value of loss
        self.index = {}
        self.log_text = ''

    def plot_many(self, prefix, d):
        """
        plot multi values
        @params d: dict (name,value) i.e. ('loss',0.11)
        """
        for k, v in d.items():
            if v is not None:
                self.plot(f"{prefix}/{k}", v)

    def plot(self, name, y):
        step = self.index.get(name, 0)
        self.writer.add_scalar(name, float(y), step)
        
        self.index[name] = step + 1

    def img_many(self, prefix, d):
        for k, v in d.items():
            self.img(f"{prefix}/{k}", v)

    def img(self, name, img_):
        step = self.index.get(name, 0)

        # accept numpy OR tensor
        if isinstance(img_, np.ndarray):
            img_ = t.from_numpy(img_)

        if not t.is_tensor(img_):
            raise TypeError(f"{name}: expected Tensor or ndarray, got {type(img_)}")

        # now safe
        if img_.dim() == 4:
            img_ = img_[0]

        self.writer.add_image(name, img_.float(), step)
        self.index[name] = step + 1

    def log(self, info):
        """
        self.log({'loss':1,'lr':0.0001})
        """
        text = f"[{time.strftime('%Y-%m-%d_%H-%M-%S')}] {info}"

        self.writer.add_text('log', text, global_step=len(self.log_text))
        self.log_text += text + '\n'

    def state_dict(self):
        return {
            'index': self.index,
            'log_text': self.log_text,
        }

    def __getattr__(self, name):
        return getattr(self.writer, name)
    
    def close(self):
        self.writer.close()
