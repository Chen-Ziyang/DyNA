import os
import json
import torch, cv2, time
import numpy as np
import argparse, sys, datetime
from config import Logger, EpochLR
from torch.autograd import Variable
from utils.convert import AdaBN
from utils.memory import Memory
from utils.prompt import Prompt
from utils.metrics import calculate_metrics
from networks.ResUnet_TTA import ResUnet
from torch.utils.data import DataLoader
from dataloaders.OPTIC_dataloader import OPTIC_dataset
from dataloaders.transform import collate_fn_wo_transform, collate_fn_sfda_transform
from dataloaders.normalize import normalize_image_to_0_1, normalize_image_to_m1_1
from dataloaders.convert_csv_to_list import convert_labeled_list
from copy import deepcopy
import torch.nn.functional as F
import random
from dataloaders.aug.spatial_aug import Rotate_and_Flip
from tensorboardX import SummaryWriter
from teacher_student import *


torch.set_num_threads(1)


def get_threshold(pred, back=0.1, fore=0.9):
    bins = int((fore-back)*1000)
    pixel_counts = torch.histc(pred, bins=bins, min=back, max=fore).cpu()
    total_pixels = torch.sum((pred > back) & (pred < fore)).cpu()
    sum_all = torch.dot(torch.arange(back, fore, (fore-back)/bins).float(), pixel_counts)

    count_background = torch.cumsum(pixel_counts, dim=0)
    count_foreground = total_pixels - count_background

    mean_background = torch.cumsum(torch.arange(back, fore, (fore-back)/bins).float() * pixel_counts, dim=0) / (count_background + 1e-7)
    mean_foreground = (sum_all - mean_background * count_background) / (count_foreground + 1e-7)

    between_class_variance = count_background * count_foreground * (mean_background - mean_foreground) ** 2

    optimal_threshold = torch.argmax(between_class_variance)
    return (optimal_threshold.item()+1)*(fore-back)/bins+back


def clip_grad_norm(parameters, max_norm, norm_type=2.0):
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    parameters = [p for p in parameters if p.grad is not None]
    max_norm = float(max_norm)
    norm_type = float(norm_type)
    if len(parameters) == 0:
        return torch.tensor(0.)
    device = parameters[0].grad.device
    total_norm = torch.norm(torch.stack([torch.norm(p.grad.detach(), norm_type).to(device) for p in parameters]), norm_type)
    clip_coef = max_norm / (total_norm + 1e-6)
    if clip_coef < 1:
        for p in parameters:
            p.grad.detach().mul_(clip_coef.to(p.grad.device))
    return total_norm


class InfoMaxLoss(torch.nn.Module):
    def __init__(self):
        super(InfoMaxLoss, self).__init__()
        self.eps = 1e-6
    def forward(self, inputs):
        Lent = - inputs * torch.log(inputs + self.eps)
        p_mean = inputs.mean(dim=0, keepdims=True)
        Ldiv = p_mean * torch.log(p_mean + self.eps)
        loss = Lent.mean() + Ldiv.sum()
        return loss


class CustomBCELoss(torch.nn.Module):
    def __init__(self, reduction='mean'):
        super(CustomBCELoss, self).__init__()
        self.reduction = reduction
        self.eps = 1e-6

    def forward(self, inputs, targets, weight=None):
        loss = -(targets * torch.log(inputs + self.eps) + (1. - targets) * torch.log(1. - inputs + self.eps))
        if weight is not None:
            loss = loss * weight
        if self.reduction == 'mean':
            loss = torch.mean(loss)
        elif self.reduction == 'sum':
            loss = torch.sum(loss)
        return loss


def augment_lowfreq(input, beta=0.01, t=2.0):
    batch, _, imgH, imgW = input.size()
    lowfreq_H, lowfreq_W = int(imgH * beta), int(imgW * beta)
    padding_H, padding_W = (imgH - lowfreq_H) // 2, (imgW - lowfreq_W) // 2

    fft = torch.fft.fft2(input.clone(), dim=(-2, -1))

    # extract amplitude and phase of both ffts
    amp_src, pha_src = torch.abs(fft), torch.angle(fft)
    amp_src = torch.fft.fftshift(amp_src)

    # low-frequency augmentation
    low_freq = amp_src[:, :, padding_H:padding_H+lowfreq_H, padding_W:padding_W+lowfreq_W]
    aug_lowfreq = torch.normal(mean=low_freq.mean(dim=0).repeat(batch, 1, 1, 1),
                               std=low_freq.std(dim=0).repeat(batch, 1, 1, 1) / t)
    amp_src[:, :, padding_H:padding_H+lowfreq_H, padding_W:padding_W+lowfreq_W] = aug_lowfreq

    # recompose fft
    amp_src = torch.fft.ifftshift(amp_src)
    real = torch.cos(pha_src) * amp_src
    imag = torch.sin(pha_src) * amp_src
    fft_src_ = torch.complex(real=real, imag=imag)
    src_in_trg = torch.fft.ifft2(fft_src_, dim=(-2, -1), s=[imgH, imgW]).real
    return src_in_trg


def recon_highfreq(input, beta=0.01):
    batch, _, imgH, imgW = input.size()
    lowfreq_H, lowfreq_W = int(imgH * beta), int(imgW * beta)
    padding_H, padding_W = (imgH - lowfreq_H) // 2, (imgW - lowfreq_W) // 2

    fft = torch.fft.fft2(input.clone(), dim=(-2, -1))

    # extract amplitude and phase of both ffts
    amp_src, pha_src = torch.abs(fft), torch.angle(fft)
    amp_src = torch.fft.fftshift(amp_src)

    # low-frequency remove
    amp_src[:, :, padding_H:padding_H + lowfreq_H, padding_W:padding_W + lowfreq_W] = 0.0

    # recompose fft
    amp_src = torch.fft.ifftshift(amp_src)
    real = torch.cos(pha_src) * amp_src
    imag = torch.sin(pha_src) * amp_src
    fft_src_ = torch.complex(real=real, imag=imag)
    src_in_trg = torch.fft.ifft2(fft_src_, dim=(-2, -1), s=[imgH, imgW]).real
    return src_in_trg


def get_prototype(feas, pred_binary):
    prototype = []
    for c in range(pred_binary.shape[1]):
        pro = (feas * pred_binary[:, c].unsqueeze(1)).sum(dim=(-1, -2)) / (pred_binary[:, c].sum(dim=(-1, -2)) + 1).unsqueeze(-1)
        prototype.append(pro)
    return torch.stack(prototype)


class Day_Night_Adaptation:
    def __init__(self, config):
        # Save Log
        time_now = datetime.datetime.now().__format__("%Y%m%d_%H%M%S_%f")
        log_root = os.path.join(config.path_save_log, 'Day-Night-Adaptation')
        self.result_path = os.path.join(config.path_save_result, str(config.Source_Dataset), str(config.Target_Dataset))  # Save Results
        if not os.path.exists(log_root):
            os.makedirs(log_root)
        if not os.path.exists(self.result_path):
            os.makedirs(self.result_path)

        self.log_path = os.path.join(log_root, time_now + '_' + config.Source_Dataset + '-2-' +
                                     str(config.Target_Dataset) + '.log')
        # self.original_stdout = sys.stdout
        # sys.stdout = Logger(self.log_path, sys.stdout)

        # Data Loading
        target_test_csv = []
        for target in config.Target_Dataset:
            target_test_csv.append('SFDA-'+target + '_test.csv')
        ts_img_list, ts_label_list = convert_labeled_list(config.dataset_root, target_test_csv)
        tta_dataset = OPTIC_dataset(config.dataset_root, ts_img_list, ts_label_list,
                                    config.image_size, img_normalize=True)
        self.tta_loader = DataLoader(dataset=tta_dataset,
                                     batch_size=config.tta_batchsize,
                                     shuffle=False,
                                     pin_memory=True,
                                     drop_last=False,
                                     collate_fn=collate_fn_wo_transform,
                                     num_workers=config.num_workers)
        self.image_size = config.image_size
        self.tta_batchsize = config.tta_batchsize
        print('Total Test Images: ', len(ts_img_list))

        # Model
        self.load_model = os.path.join(config.model_root, str(config.Source_Dataset))  # Pre-trained Source Model
        self.backbone = config.backbone

        # GPU
        self.device = config.device

        # Path
        self.dataset_root = config.dataset_root

        ### Nighttime: Source-free domain adaptation
        # Training
        self.bceloss = CustomBCELoss()
        self.imloss = InfoMaxLoss()
        self.sfda_batchsize = config.sfda_batchsize
        self.sfda_epoch = config.sfda_epoch
        # Optimizer
        self.sfda_optim = config.sfda_optim
        self.sfda_lr = config.sfda_lr
        # Loss Selection
        self.self_training_loss = config.self_training_loss
        # Threshold and EMA param
        self.sfda_thres = config.sfda_thres
        self.sfda_ema = config.sfda_ema

        ### Daytime: Test-time adaptation
        self.Day_Test_Num = int(config.Day_Test_Ratio * len(ts_img_list))
        # Training
        self.tta_iters = config.tta_iters
        # Optimizer
        self.tta_optim = config.tta_optim
        self.tta_lr = config.tta_lr
        # Prompt
        self.prompt_alpha = config.prompt_alpha
        # Warm-up Statistics
        self.warm_n = config.warm_n
        # Initialize the pre-trained model and optimizer
        self.build_model()
        # Memory Bank
        self.memory_size = config.memory_size
        self.neighbor = config.neighbor
        self.memory_bank = Memory(size=config.memory_size, dimension=self.prompt.data_prompt.numel())

        # Print Information
        for arg, value in vars(config).items():
            print(f"{arg}: {value}")
        self.print_prompt()
        print('***' * 20)

    def build_model(self):
        self.prompt = Prompt(prompt_alpha=self.prompt_alpha, image_size=self.image_size).to(self.device)
        self.model = ResUnet(resnet=self.backbone, num_classes=2, pretrained=False, newBN=AdaBN, warm_n=self.warm_n).to(self.device)
        checkpoint = torch.load(os.path.join(self.load_model, 'last-Res_Unet.pth'))
        self.model.load_state_dict(checkpoint, strict=False)

        # Optimizer Initialization
        if self.tta_optim == 'SGD':
            self.tta_optimizer = torch.optim.SGD(
                self.prompt.parameters(),
                lr=self.tta_lr,
                momentum=0.99,
                nesterov=True,
                weight_decay=0.0
            )
        elif self.tta_optim == 'Adam':
            self.tta_optimizer = torch.optim.Adam(
                self.prompt.parameters(),
                lr=self.tta_lr,
                betas=(0.9, 0.99),
                weight_decay=0.0
            )
        else:
            raise NotImplementedError("No such optimizer")

    def print_prompt(self):
        num_params = 0
        for p in self.prompt.parameters():
            num_params += p.numel()
        print("The number of total parameters: {}".format(num_params))

    def run(self):
        writer = SummaryWriter(self.log_path.replace('.log', '.writer'))
        metric_dict = ['Disc_Dice', 'Disc_ASD', 'Cup_Dice', 'Cup_ASD']

        # Valid on Target
        metrics_test = [[], [], [], []]
        images_for_sfda, labels_for_sfda = [], []
        self.historical_prompts = {}

        print('Daytime: Test-time adaptation...')
        for batch, data in enumerate(self.tta_loader):
            x, y, path = data['data'], data['mask'], data['name']
            x = torch.from_numpy(x).to(dtype=torch.float32)
            y = torch.from_numpy(y).to(dtype=torch.float32)
            x, y = Variable(x).to(self.device), Variable(y).to(self.device)

            # Test-time adaptation during Daytime
            pred_logit, trained_prompt = self.Day_TTA(x)

            for bs in range(len(path)):
                # Store the Prompt
                self.historical_prompts.update({path[bs][0]: (pred_logit[bs].detach().cpu(), trained_prompt[bs])})

                # Store the Path
                images_for_sfda.append(path[bs][0])
                labels_for_sfda.append(path[bs][1])

            # Calculate the metrics
            seg_output = torch.sigmoid(pred_logit)
            metrics = calculate_metrics(seg_output.detach().cpu(), y.detach().cpu())
            for i in range(len(metrics)):
                assert isinstance(metrics[i], list), "The metrics value is not list type."
                metrics_test[i] += metrics[i]

            # draw_output = (seg_output.detach().cpu().numpy() * 255).astype(np.uint8)
            # img_name = path[0][0].split('/')[-2] + '-' + path[0][0].split('/')[-1].split('.')[0]
            # # Optic Cup
            # cv2.imwrite(self.result_path + '/' + img_name + '_OC.png', draw_output[0][1])
            # # Optic Disc
            # cv2.imwrite(self.result_path + '/' + img_name + '_OD.png', draw_output[0][0])

            # Save
            writer.add_scalar('Dice Score', (metrics[0][0] + metrics[2][0]) / 2, batch + 1)

            if ((batch + 1)*self.tta_batchsize) % self.Day_Test_Num == 0 and (batch+1) != len(self.tta_loader):
                print('Nighttime: Source-free domain adaptation... Test images=' + str((batch + 1)*self.tta_batchsize))
                # Source-free domain adaptation during Nighttime
                if torch.cuda.is_available() and 'cuda' in str(self.device):
                    torch.cuda.synchronize()
                night_start_time = time.perf_counter()
                self.Night_SFDA(images_for_sfda, labels_for_sfda)
                if torch.cuda.is_available() and 'cuda' in str(self.device):
                    torch.cuda.synchronize()
                night_duration = time.perf_counter() - night_start_time
                print('Nighttime adaptation wall-clock duration: {:.2f} s)'.format(
                    night_duration
                ))
                images_for_sfda, labels_for_sfda = [], []
                print('Daytime: Test-time adaptation...')

        test_metrics_y = np.mean(metrics_test, axis=1)
        test_dice = (np.array(metrics_test[0])+np.array(metrics_test[2]))/2
        print_test_metric_mean = {}
        for i in range(len(test_metrics_y)):
            print_test_metric_mean[metric_dict[i]] = test_metrics_y[i]
        print("Test Metrics: ", print_test_metric_mean)
        print('Mean Dice:', (print_test_metric_mean['Disc_Dice'] + print_test_metric_mean['Cup_Dice']) / 2, '\n')

        writer.close()
        # sys.stdout.close()
        # sys.stdout = self.original_stdout
        return print_test_metric_mean, test_dice

    def Day_TTA(self, x):
        self.model.eval()
        self.prompt.train()
        self.model.change_BN_status(new_sample=True)

        # Initialize Prompt
        if len(self.memory_bank.memory.keys()) >= self.neighbor:
            _, low_freq = self.prompt(x)
            init_data = self.memory_bank.get_neighbours(keys=low_freq.cpu().numpy(), k=self.neighbor)
        else:
            init_data = torch.ones((1, 3, self.prompt.prompt_size, self.prompt.prompt_size)).data
        self.prompt.update(init_data)

        # Train Prompt for n iters (1 iter in our VPTTA)
        for tr_iter in range(self.tta_iters):
            prompt_x, _ = self.prompt(x)
            self.model(prompt_x)
            times, bn_loss = 0, 0
            for nm, m in self.model.named_modules():
                if isinstance(m, AdaBN):
                    bn_loss = bn_loss + m.bn_loss
                    times += 1
            loss = bn_loss / times

            self.tta_optimizer.zero_grad()
            loss.backward()
            self.tta_optimizer.step()
            self.model.change_BN_status(new_sample=False)

        # Inference
        self.model.eval()
        self.prompt.eval()
        with torch.no_grad():
            prompt_x, low_freq = self.prompt(x)
            pred_logit, fea, head_input, _ = self.model(prompt_x)

        # Update the Memory Bank
        self.memory_bank.push(keys=low_freq.cpu().numpy(), logits=self.prompt.data_prompt.detach().cpu().numpy())
        return pred_logit, self.prompt.data_prompt.detach().cpu().data

    def Night_SFDA(self, images_list, labels_list):
        if self.sfda_epoch == 0: return
        # Dataloader Initialization
        sfda_dataset = OPTIC_dataset(self.dataset_root, images_list, labels_list, self.image_size, img_normalize=False)
        sfda_loader = DataLoader(dataset=sfda_dataset,
                                 batch_size=self.sfda_batchsize,
                                 shuffle=True,
                                 pin_memory=True,
                                 drop_last=True,
                                 collate_fn=collate_fn_sfda_transform,
                                 num_workers=config.num_workers)
        iterations = len(sfda_loader)
        epoch_nums = self.sfda_epoch

        # Model Initialization
        self.model.change_BN_status(new_sample=False)
        model = deepcopy(self.model)
        model_ga = copy_model(self.model)
        model_ema = copy_model(self.model)

        sfda_prompt = Prompt(prompt_alpha=self.prompt_alpha, image_size=self.image_size,
                             batch_size=self.sfda_batchsize).to(self.device)
        sfda_prompt.eval()
        model_ga.eval()
        model_ema.eval()
        model.train()
        iters = 1

        # Optimizer Initialization
        if self.sfda_optim == 'SGD':
            sfda_optimizer = torch.optim.SGD(
                model.parameters(),
                lr=self.sfda_lr,
                momentum=0.99,
                nesterov=True
            )
        elif self.sfda_optim == 'Adam':
            sfda_optimizer = torch.optim.Adam(
                model.parameters(),
                lr=self.sfda_lr,
                betas=(0.9, 0.99)
            )
        else:
            raise NotImplementedError("No such optimizer")
        sfda_scheduler = EpochLR(sfda_optimizer, epochs=epoch_nums, gamma=0.9)

        weak_transform = Rotate_and_Flip()
        for epoch in range(epoch_nums):
            loss_items = {'Total_Loss': 0.0}
            for key in self.self_training_loss.keys(): loss_items[key] = 0.0
            for batch, data in enumerate(sfda_loader):
                x, ori_x, y, path = data['data'], data['ori'], data['mask'], data['name']
                x = Variable(torch.from_numpy(normalize_image_to_0_1(x)).to(dtype=torch.float32)).to(self.device)
                ori_x = Variable(torch.from_numpy(normalize_image_to_0_1(ori_x)).to(dtype=torch.float32)).to(self.device)
                y = Variable(torch.from_numpy(y).to(dtype=torch.float32))

                # Pseudo Label
                with torch.no_grad():
                    previous_pred, pre_prompts = [], []
                    for p in path:
                        pred_, prompt_ = self.historical_prompts[p[0]]
                        previous_pred.append(pred_.sigmoid())
                        pre_prompts.append(prompt_)
                previous_pred = torch.stack(previous_pred).to(self.device)
                pre_prompts = torch.stack(pre_prompts).to(self.device)
                sfda_prompt.update(pre_prompts)

                ### Teacher Prediction
                prompt_x, ___ = sfda_prompt(ori_x)
                # prompt_x = normalize_image_to_0_1(augment_lowfreq(prompt_x.detach(), self.prompt_alpha, t=3.0))
                factor = random.randrange(-1, 5)
                aug_x = weak_transform(prompt_x, factor)
                with torch.no_grad():
                    pred_tea, fea_tea, head_input_tea, _ = model_ema(aug_x)
                    pred_tea = weak_transform.inverse(pred_tea, factor)
                pred_tea = pred_tea.sigmoid().detach()

                ### Global Student Prediction
                prompt_x, ___ = sfda_prompt(ori_x)
                # prompt_x = normalize_image_to_0_1(augment_lowfreq(prompt_x.detach(), self.prompt_alpha, t=3.0))
                factor = random.randrange(-1, 5)
                aug_x = weak_transform(prompt_x, factor)
                with torch.no_grad():
                    pred_glo, fea_glo, head_input_glo, _ = model_ga(aug_x)
                    pred_glo = weak_transform.inverse(pred_glo, factor)
                pred_glo = pred_glo.sigmoid().detach()

                ### Student Prediction
                # aug_x = normalize_image_to_0_1(augment_lowfreq(x.detach(), self.prompt_alpha, t=1.0))
                prompt_x, ___ = sfda_prompt(x)
                pred_stu, fea_stu, head_input_stu, recon_stu = model(prompt_x.detach())
                pred_stu = pred_stu.sigmoid()

                # Get index
                fore_thres = back_thres = self.sfda_thres
                fore_index = (pred_tea > fore_thres) & (previous_pred > fore_thres) & (pred_glo > fore_thres)
                back_index = (pred_tea <= back_thres) & (previous_pred <= back_thres) & (pred_glo <= back_thres)
                pseudo_index = fore_index | back_index

                # Get Weight
                tau = 1.0
                weight_ali = torch.exp(torch.abs(previous_pred - pred_stu)/tau).detach()[pseudo_index]
                weight_glo = torch.exp(torch.abs(pred_glo - pred_stu)/tau).detach()[pseudo_index]
                weight_tea = torch.exp(torch.abs(pred_tea - pred_stu)/tau).detach()[pseudo_index]

                # Total Loss
                total_loss = 0

                # Calculate Align Loss
                if 'Align_Loss' in self.self_training_loss.keys():
                    # align_loss = self.bceloss(pred_stu[pseudo_index], previous_pred[pseudo_index], weight_ali)
                    align_loss = torch.nn.BCELoss()(pred_stu[pseudo_index], previous_pred[pseudo_index])
                    total_loss += self.self_training_loss['Align_Loss'] * align_loss
                    loss_items['Align_Loss'] += align_loss.item()
                # Calculate Teacher Loss
                if 'Teacher_Loss' in self.self_training_loss.keys():
                    # teacher_loss = self.bceloss(pred_stu[pseudo_index], pred_glo[pseudo_index], weight_glo) + \
                    #                self.bceloss(pred_stu[pseudo_index], pred_tea[pseudo_index], weight_tea)
                    teacher_loss = torch.nn.BCELoss()(pred_stu[pseudo_index], pred_tea[pseudo_index]) + \
                                   torch.nn.BCELoss()(pred_stu[pseudo_index], pred_glo[pseudo_index])
                    total_loss += self.self_training_loss['Teacher_Loss'] * teacher_loss
                    loss_items['Teacher_Loss'] += teacher_loss.item()
                # Calculate High-frequency Reconstruction Loss
                if 'Recon_Loss' in self.self_training_loss.keys():
                    highfreq_x = normalize_image_to_m1_1(recon_highfreq(ori_x.detach(), self.prompt_alpha))
                    recon_index = (pred_tea[:, 0, :, :] > fore_thres) & \
                                  (pred_glo[:, 0, :, :] > fore_thres) & \
                                  (previous_pred[:, 0, :, :] > fore_thres)
                    recon_index = recon_index.unsqueeze(1).repeat(1, 3, 1, 1)
                    recon_loss = torch.nn.MSELoss()(recon_stu.tanh()[recon_index], highfreq_x.detach()[recon_index])
                    total_loss += self.self_training_loss['Recon_Loss'] * recon_loss
                    loss_items['Recon_Loss'] += recon_loss.item()
                # Calculate Feature Consistency Loss
                if 'Feature_Loss' in self.self_training_loss.keys():
                    pred_tea_small = F.interpolate(pred_tea, fea_tea[1].shape[2:], mode='bilinear')
                    pred_glo_small = F.interpolate(pred_glo, fea_glo[1].shape[2:], mode='bilinear')
                    previous_pred_small = F.interpolate(previous_pred, fea_glo[1].shape[2:], mode='bilinear')
                    small_fore_index = (pred_tea_small[:, 0, :, :] > fore_thres) & \
                                       (pred_glo_small[:, 0, :, :] > fore_thres) & \
                                       (previous_pred_small[:, 0, :, :] > fore_thres)
                    small_fore_index = small_fore_index.unsqueeze(1).repeat(1, fea_tea[1].shape[1], 1, 1)

                    feature_loss = F.l1_loss(fea_stu[1][small_fore_index], fea_tea[1][small_fore_index].detach(), reduction='mean') + \
                                   F.l1_loss(fea_stu[1][small_fore_index], fea_glo[1][small_fore_index].detach(), reduction='mean')
                    total_loss += self.self_training_loss['Feature_Loss'] * feature_loss
                    loss_items['Feature_Loss'] += feature_loss.item()
                # Calculate Prototype Loss
                if 'Prototype_Loss' in self.self_training_loss.keys():
                    pred_binary = torch.ones_like(pred_stu)
                    pred_binary[torch.where(pred_binary <= fore_thres)] = 0
                    prototype_stu = get_prototype(head_input_stu, pred_binary)

                    pred_binary = torch.ones_like(pred_tea)
                    pred_binary[torch.where(pred_binary <= fore_thres)] = 0
                    prototype_tea = get_prototype(head_input_tea, pred_binary)

                    pred_binary = torch.ones_like(pred_glo)
                    pred_binary[torch.where(pred_binary <= fore_thres)] = 0
                    prototype_glo = get_prototype(head_input_glo, pred_binary)

                    prototype_loss = F.l1_loss(prototype_stu, prototype_tea.detach(), reduction='mean') + \
                                     F.l1_loss(prototype_stu, prototype_glo.detach(), reduction='mean')
                    total_loss += self.self_training_loss['Prototype_Loss'] * prototype_loss
                    loss_items['Prototype_Loss'] += prototype_loss.item()
                # Calculate Information Maximization Loss
                if 'IM_Loss' in self.self_training_loss.keys():
                    im_loss = self.imloss(inputs=pred_stu)
                    total_loss += self.self_training_loss['IM_Loss'] * im_loss
                    loss_items['IM_Loss'] += im_loss.item()
                # Calculate BN Statistics Alignment Loss
                if 'BN_Loss' in self.self_training_loss.keys():
                    times, bn_loss = 0, 0
                    for nm, m in model.named_modules():
                        if isinstance(m, AdaBN):
                            bn_loss = bn_loss + m.bn_loss
                            times += 1
                    bn_loss = bn_loss / times
                    total_loss += self.self_training_loss['BN_Loss'] * bn_loss
                    loss_items['BN_Loss'] += bn_loss.item()

                # Student Backward
                sfda_optimizer.zero_grad()
                total_loss.backward()
                clip_grad_norm(model.parameters(), 5)
                sfda_optimizer.step()

                # Global student update
                model_ga = update_global_average_variables(global_model=model_ga, model=model, iters=iters)

                # Teacher update
                model_ema = update_ema_variables(ema_model=model_ema, model=model_ga, alpha_teacher=self.sfda_ema, iters=iters)

                iters += 1
                loss_items['Total_Loss'] += total_loss.item()
            sfda_scheduler.step()
            print('Epoch{:}/{:}:'.format(epoch+1, epoch_nums),
                  ', '.join(f'{key}={value/len(sfda_loader):.4f}' for key, value in loss_items.items()))
        self.model.load_state_dict(model_ema.state_dict(), strict=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # Dataset
    parser.add_argument('--Source_Dataset', type=str, default='RIM_ONE_r3',
                        help='RIM_ONE_r3/REFUGE/ORIGA/REFUGE_Valid/Drishti_GS')
    parser.add_argument('--Target_Dataset', nargs='+', type=str)

    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--image_size', type=int, default=512)

    # Model
    parser.add_argument('--backbone', type=str, default='resnet34', help='resnet34/resnet50')

    # Test images per day
    parser.add_argument('--Day_Test_Ratio', type=float, default=0.1)

    ### Daytime: Test-time adaptation
    # Optimizer
    parser.add_argument('--tta_optim', type=str, default='Adam', help='SGD/Adam')
    parser.add_argument('--tta_lr', type=float, default=0.05)
    # Training
    parser.add_argument('--tta_batchsize', type=int, default=1)
    parser.add_argument('--tta_iters', type=int, default=1)
    # Hyperparameters in memory bank, prompt, and warm-up statistics
    parser.add_argument('--memory_size', type=int, default=40)
    parser.add_argument('--neighbor', type=int, default=16)
    parser.add_argument('--prompt_alpha', type=float, default=0.01)
    parser.add_argument('--warm_n', type=int, default=5)

    ### Nighttime: Source-free domain adaptation
    # Optimizer
    parser.add_argument('--sfda_optim', type=str, default='SGD', help='SGD/Adam')
    parser.add_argument('--sfda_lr', type=float, default=0.001)
    # Training
    parser.add_argument('--sfda_batchsize', type=int, default=4)
    parser.add_argument('--sfda_epoch', type=int, default=10)
    # Loss Selection
    parser.add_argument('--self_training_loss', type=json.loads, default={'Align_Loss': 1.0, 'Teacher_Loss': 1.0},
                        help='Teacher_Loss/Recon_Loss/Feature_Loss/Prototype_Loss/IM_Loss/BN_Loss')
    # Threshold and EMA param
    parser.add_argument('--sfda_thres', type=float, default=0.5)
    parser.add_argument('--sfda_ema', type=float, default=0.995)

    # Path
    parser.add_argument('--path_save_result', type=str, default='./OPTIC/results')
    parser.add_argument('--path_save_log', type=str, default='./OPTIC/logs')
    parser.add_argument('--model_root', type=str, default='./OPTIC/models')
    parser.add_argument('--dataset_root', type=str, default='./data/Fundus')

    # Cuda (default: the first available device)
    parser.add_argument('--device', type=str, default='cuda:0')

    config = parser.parse_args()

    domains = ['RIM_ONE_r3', 'REFUGE', 'ORIGA', 'REFUGE_Valid', 'Drishti_GS']
    if config.Source_Dataset not in domains:
        parser.error('Unknown source dataset: ' + config.Source_Dataset)
    targets = config.Target_Dataset or [d for d in domains if d != config.Source_Dataset]
    if any(t not in domains or t == config.Source_Dataset for t in targets):
        parser.error('Targets must be known domains different from the source.')
    if not 0 < config.Day_Test_Ratio <= 1:
        parser.error('Day_Test_Ratio must be in (0, 1].')
    metrics = {}
    for target in targets:
        config.Target_Dataset = [target]
        DNA = Day_Night_Adaptation(config)
        metric, _ = DNA.run()
        metrics[target] = metric
    print(metrics)
