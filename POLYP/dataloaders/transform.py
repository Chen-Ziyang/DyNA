import numpy as np
from batchgenerators.transforms.abstract_transforms import Compose
from batchgenerators.transforms.spatial_transforms import SpatialTransform_2, MirrorTransform
from batchgenerators.transforms.color_transforms import BrightnessMultiplicativeTransform, GammaTransform, ContrastAugmentationTransform, FancyColorTransform
from batchgenerators.transforms.noise_transforms import GaussianNoiseTransform, GaussianBlurTransform


def get_sfda_transform():
    tr_transforms = []
    tr_transforms.append(BrightnessMultiplicativeTransform((0.5, 1.5), per_channel=True, p_per_sample=0.75))
    tr_transforms.append(ContrastAugmentationTransform((0.5, 1.5), per_channel=True, p_per_sample=0.75))
    tr_transforms.append(GammaTransform(gamma_range=(0.5, 2), invert_image=True, per_channel=True, p_per_sample=0.75))
    tr_transforms.append(GaussianNoiseTransform(noise_variance=(0, 0.05), p_per_sample=0.5))
    tr_transforms.append(GaussianBlurTransform(blur_sigma=(0.5, 1.5), different_sigma_per_channel=True,
                                               p_per_channel=0.5, p_per_sample=0.5))
    tr_transforms = Compose(tr_transforms)
    return tr_transforms


def collate_fn_sfda_transform(batch):
    image, label, name = zip(*batch)
    image = np.stack(image, 0)
    label = np.stack(label, 0)
    name = np.stack(name, 0)
    data_dict = {'data': image, 'ori': image, 'mask': label, 'name': name}
    tr_transforms = get_sfda_transform()
    data_dict = tr_transforms(**data_dict)
    return data_dict
