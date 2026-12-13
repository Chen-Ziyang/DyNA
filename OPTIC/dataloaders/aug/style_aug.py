from batchgenerators.transforms.abstract_transforms import Compose
from batchgenerators.transforms.color_transforms import BrightnessMultiplicativeTransform, GammaTransform, ContrastAugmentationTransform
from batchgenerators.transforms.noise_transforms import GaussianNoiseTransform, GaussianBlurTransform


def get_strong_style_transform():
    trans = []
    trans.append(BrightnessMultiplicativeTransform((0.5, 1.5), per_channel=True, p_per_sample=0.75))
    trans.append(ContrastAugmentationTransform((0.5, 1.5), per_channel=True, p_per_sample=0.75))
    trans.append(GammaTransform(gamma_range=(0.5, 2), invert_image=True, per_channel=True, p_per_sample=0.75))
    trans.append(GaussianNoiseTransform(noise_variance=(0, 0.05), p_per_sample=0.5))
    trans.append(GaussianBlurTransform(blur_sigma=(0.5, 1.5), different_sigma_per_channel=True,
                                       p_per_channel=0.5, p_per_sample=0.5))
    trans = Compose(trans)
    return trans


def get_weak_style_transform():
    trans = []
    trans.append(BrightnessMultiplicativeTransform((0.75, 1.25), per_channel=True, p_per_sample=0.25))
    trans.append(ContrastAugmentationTransform((0.75, 1.25), per_channel=True, p_per_sample=0.25))
    trans = Compose(trans)
    return trans

