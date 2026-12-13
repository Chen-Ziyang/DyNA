import os
import json
import random
import torch, cv2
import numpy as np
import argparse, sys, datetime, time
import torch.nn.functional as F
from config import Logger, EpochLR
from torch.autograd import Variable
from utils.metrics import calculate_metrics
from utils.convert import AdaBN
from utils.memory import Memory
from utils.prompt import Prompt
from networks.PraNet_Res2Net_TTA import PraNet
from torch.utils.data import DataLoader
from dataloaders.POLYP_dataloader import POLYP_dataset
from dataloaders.convert_csv_to_list import convert_labeled_list
from dataloaders.transform import collate_fn_sfda_transform
from dataloaders.normalize import normalize_image
from teacher_student import *
from dataloaders.aug.spatial_aug import Rotate_and_Flip

torch.set_num_threads(1)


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


class Day_Night_Adaptation:
    def __init__(self, config):
        # Save Log
        time_now = datetime.datetime.now().__format__("%Y%m%d_%H%M%S_%f")
        log_root = os.path.join(config.path_save_log, 'Day-Night-Adaptation')
        self.result_path = os.path.join(config.path_save_result, str(config.Source_Dataset), str(config.Target_Dataset))  # Save Results
        if not os.path.exists(self.result_path):
            os.makedirs(self.result_path)
        if not os.path.exists(log_root):
            os.makedirs(log_root)
        self.log_path = os.path.join(log_root, time_now + '_' + config.Source_Dataset + '-2-' +
                                     str(config.Target_Dataset) + '.log')
        self.original_stdout = sys.stdout
        sys.stdout = Logger(self.log_path, sys.stdout)

        # Data Loading
        target_test_csv = []
        for target in config.Target_Dataset:
            target_test_csv.append('SFDA-' + target + '_test.csv')
        ts_img_list, ts_label_list = convert_labeled_list(config.dataset_root, target_test_csv)
        target_test_dataset = POLYP_dataset(config.dataset_root, ts_img_list, ts_label_list,
                                            config.image_size)
        self.tta_loader = DataLoader(dataset=target_test_dataset,
                                     batch_size=config.tta_batchsize,
                                     shuffle=False,
                                     pin_memory=True,
                                     drop_last=False,
                                     num_workers=config.num_workers)
        self.image_size = config.image_size
        self.tta_batchsize = config.tta_batchsize
        print('Total Test Images: ', len(ts_img_list))

        # Model
        self.load_model = os.path.join(config.model_root, str(config.Source_Dataset))  # Pre-trained Source Model

        # GPU
        self.device = config.device

        # Path
        self.dataset_root = config.dataset_root

        ### Nighttime: Source-free domain adaptation
        # Training
        self.sfda_batchsize = config.sfda_batchsize
        self.sfda_epoch = config.sfda_epoch
        self.sfda_ema = config.sfda_ema
        # Optimizer
        self.sfda_optim = config.sfda_optim
        self.sfda_lr = config.sfda_lr
        # Loss Selection
        self.self_training_loss = config.self_training_loss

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
        self.day_tta_total_time = 0.0
        self.day_tta_total_samples = 0
        self.day_tta_prompt_params = self._count_learnable_params(self.prompt)
        self.day_tta_gflops = None
        self.day_tta_profile_batch_size = None
        self.day_tta_profile_failed = False
        self.night_sfda_model_params = self._count_learnable_params(self.model)
        self.night_sfda_gflops = None
        self.night_sfda_profile_batch_size = None
        self.night_sfda_profile_failed = False
        self.night_sfda_stats_printed = False

        # Print Information
        for arg, value in vars(config).items():
            print(f"{arg}: {value}")
        self.print_prompt()
        print('***' * 20)

    def build_model(self):
        self.prompt = Prompt(prompt_alpha=self.prompt_alpha, image_size=self.image_size).to(self.device)
        self.model = PraNet(warm_n=self.warm_n).to(self.device)
        checkpoint = torch.load(os.path.join(self.load_model, 'pretrain-PraNet.pth'))
        self.model.load_state_dict(checkpoint, strict=True)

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

    def print_prompt(self):
        num_params = 0
        for p in self.prompt.parameters():
            num_params += p.numel()
        print("The number of total parameters: {}".format(num_params))

    def _count_learnable_params(self, module):
        return sum(p.numel() for p in module.parameters() if p.requires_grad)

    def _estimate_model_forward_gflops(self, model, sample_input):
        total_flops = [0.0]
        hooks = []

        def _pair(value):
            return value if isinstance(value, tuple) else (value, value)

        def _numel(output):
            if isinstance(output, torch.Tensor):
                return output.numel()
            if isinstance(output, (list, tuple)):
                for item in output:
                    if isinstance(item, torch.Tensor):
                        return item.numel()
            return 0

        def conv_hook(module, inputs, output):
            if not isinstance(output, torch.Tensor):
                return
            kernel_h, kernel_w = _pair(module.kernel_size)
            out_h, out_w = output.shape[2], output.shape[3]
            batch_size, out_channels = output.shape[0], output.shape[1]
            in_channels = module.in_channels // module.groups
            bias_ops = 1 if module.bias is not None else 0
            total_flops[0] += batch_size * out_channels * out_h * out_w * (2 * in_channels * kernel_h * kernel_w + bias_ops)

        def linear_hook(module, inputs, output):
            if isinstance(output, torch.Tensor):
                bias_ops = 1 if module.bias is not None else 0
                total_flops[0] += output.numel() * (2 * module.in_features + bias_ops)

        def bn_hook(module, inputs, output):
            total_flops[0] += 4 * _numel(output)

        def relu_hook(module, inputs, output):
            total_flops[0] += _numel(output)

        def pool_hook(module, inputs, output):
            if not isinstance(output, torch.Tensor):
                return
            kernel_h, kernel_w = _pair(getattr(module, 'kernel_size', 1))
            total_flops[0] += output.numel() * kernel_h * kernel_w

        for module in model.modules():
            if isinstance(module, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
                hooks.append(module.register_forward_hook(conv_hook))
            elif isinstance(module, torch.nn.Linear):
                hooks.append(module.register_forward_hook(linear_hook))
            elif isinstance(module, torch.nn.BatchNorm2d):
                hooks.append(module.register_forward_hook(bn_hook))
            elif isinstance(module, (torch.nn.ReLU, torch.nn.LeakyReLU, torch.nn.PReLU)):
                hooks.append(module.register_forward_hook(relu_hook))
            elif isinstance(module, (torch.nn.MaxPool2d, torch.nn.AvgPool2d)):
                hooks.append(module.register_forward_hook(pool_hook))

        try:
            with torch.no_grad():
                model(sample_input)
        finally:
            for hook in hooks:
                hook.remove()
        return total_flops[0] / 1e9

    def _sync_device(self):
        if torch.cuda.is_available() and torch.device(self.device).type == 'cuda':
            torch.cuda.synchronize(torch.device(self.device))

    def run(self):
        metric_dict = ['Dice', 'Enhanced_Align', 'Structure_Measure']

        # Valid on Target
        metrics_test = [[], [], []]
        images_for_sfda, labels_for_sfda = [], []
        historical_prompts = {}

        for batch, data in enumerate(self.tta_loader):
            x, y, img_path, label_path = data
            x, y = Variable(x).to(self.device), Variable(y).to(self.device)

            # Test-time adaptation during Daytime
            pred_logit, trained_prompt = self.Day_TTA(x)

            for bs in range(len(img_path)):
                # Store the Prompt
                historical_prompts.update({img_path[bs]: (pred_logit[bs].detach().cpu(), trained_prompt[bs])})

                # Store the Path
                images_for_sfda.append(img_path[bs])
                labels_for_sfda.append(label_path[bs])

            # Calculate the metrics
            seg_output = torch.sigmoid(pred_logit)
            metrics = calculate_metrics(seg_output.detach().cpu(), y.detach().cpu())
            for i in range(len(metrics)):
                assert isinstance(metrics[i], list), "The metrics value is not list type."
                metrics_test[i] += metrics[i]

            draw_output = (seg_output.detach().cpu().numpy() * 255).astype(np.uint8)
            img_name = img_path[0].split('/')[-2] + '-' + img_path[0].split('/')[-1].split('.')[0]
            cv2.imwrite(self.result_path + '/' + img_name + '.png', draw_output[0][0])

            if ((batch + 1)*self.tta_batchsize) % self.Day_Test_Num == 0 and (batch+1) != len(self.tta_loader):
                print('Nighttime: Source-free domain adaptation... Test images=' + str((batch + 1)*self.tta_batchsize))
                # Source-free domain adaptation during Nighttime
                self.Night_SFDA(images_for_sfda, labels_for_sfda, historical_prompts)
                images_for_sfda, labels_for_sfda = [], []
                print('Daytime: Test-time adaptation...')

        test_metrics_y = np.mean(metrics_test, axis=1)
        print_test_metric_mean = {}
        for i in range(len(test_metrics_y)):
            print_test_metric_mean[metric_dict[i]] = test_metrics_y[i]
        print("Test Metrics Mean: ", print_test_metric_mean)
        if self.day_tta_total_samples > 0:
            print('Day_TTA average time: {:.6f} s/sample'.format(self.day_tta_total_time / self.day_tta_total_samples))
        print('Day_TTA prompt learnable parameters: {}'.format(self.day_tta_prompt_params))
        if self.day_tta_gflops is not None and self.day_tta_profile_batch_size is not None:
            print('Day_TTA runtime GFLOPs: {:.4f} GFLOPs/batch (batch_size={}), {:.4f} GFLOPs/sample'.format(
                self.day_tta_gflops,
                self.day_tta_profile_batch_size,
                self.day_tta_gflops / self.day_tta_profile_batch_size
            ))
        return print_test_metric_mean, metrics_test

    def Day_TTA(self, x):
        self._sync_device()
        day_tta_start_time = time.perf_counter()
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
            pred_logit = self.model(prompt_x)
        self._sync_device()
        self.day_tta_total_time += time.perf_counter() - day_tta_start_time
        # Update the Memory Bank
        self.memory_bank.push(keys=low_freq.cpu().numpy(), logits=self.prompt.data_prompt.detach().cpu().numpy())

        self.day_tta_total_samples += x.shape[0]
        if self.day_tta_gflops is None and not self.day_tta_profile_failed:
            try:
                model_forward_gflops = self._estimate_model_forward_gflops(self.model, prompt_x.detach())
                self.day_tta_gflops = model_forward_gflops * (self.tta_iters + 1)
                self.day_tta_profile_batch_size = x.shape[0]
            except Exception as err:
                self.day_tta_profile_failed = True
                print('Day_TTA GFLOPs profiling failed: {}'.format(err))
        return pred_logit, self.prompt.data_prompt.detach().cpu().data

    def Night_SFDA(self, images_list, labels_list, historical_prompts):
        self._sync_device()
        night_sfda_start_time = time.perf_counter()
        # Dataloader Initialization
        sfda_dataset = POLYP_dataset(self.dataset_root, images_list, labels_list, self.image_size, transform=False)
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
        night_sfda_profile_batch = None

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
                x = Variable(torch.from_numpy(normalize_image(x)).to(dtype=torch.float32)).to(self.device)
                ori_x = Variable(torch.from_numpy(normalize_image(ori_x)).to(dtype=torch.float32)).to(self.device)
                y = Variable(torch.from_numpy(y).to(dtype=torch.float32))

                # Pseudo Label
                with torch.no_grad():
                    previous_pred, pre_prompts = [], []
                    for p in path:
                        pred_, prompt_ = historical_prompts[p[0]]
                        previous_pred.append(pred_.sigmoid())
                        pre_prompts.append(prompt_)
                previous_pred = torch.stack(previous_pred).to(self.device)
                pre_prompts = torch.stack(pre_prompts).to(self.device)
                if night_sfda_profile_batch is None:
                    night_sfda_profile_batch = {
                        'x': x.detach().clone(),
                        'pre_prompts': pre_prompts.detach().clone(),
                    }
                sfda_prompt.update(pre_prompts)

                ### Teacher Prediction
                prompt_x, ___ = sfda_prompt(ori_x)
                # prompt_x = normalize_image_to_0_1(augment_lowfreq(prompt_x.detach(), self.prompt_alpha, t=3.0))
                factor = random.randrange(-1, 5)
                aug_x = weak_transform(prompt_x, factor)
                with torch.no_grad():
                    pred_tea = model_ema(aug_x)
                    pred_tea = weak_transform.inverse(pred_tea, factor)
                pred_tea = pred_tea.sigmoid().detach()

                ### Global Student Prediction
                prompt_x, ___ = sfda_prompt(ori_x)
                # prompt_x = normalize_image_to_0_1(augment_lowfreq(prompt_x.detach(), self.prompt_alpha, t=3.0))
                factor = random.randrange(-1, 5)
                aug_x = weak_transform(prompt_x, factor)
                with torch.no_grad():
                    pred_glo = model_ga(aug_x)
                    pred_glo = weak_transform.inverse(pred_glo, factor)
                pred_glo = pred_glo.sigmoid().detach()

                ### Student Prediction
                # aug_x = normalize_image_to_0_1(augment_lowfreq(x.detach(), self.prompt_alpha, t=1.0))
                prompt_x, ___ = sfda_prompt(x)
                pred_stu = model(prompt_x.detach())
                pred_stu = pred_stu.sigmoid()

                # Get index
                fore_thres = back_thres = 0.5
                fore_index = (pred_tea > fore_thres) & (pred_glo > fore_thres) & (previous_pred > fore_thres)
                back_index = (pred_tea <= back_thres) & (pred_glo <= back_thres) & (previous_pred <= back_thres)
                pseudo_index = fore_index | back_index

                # Total Loss
                total_loss = 0

                # Calculate Align Loss
                if 'Align_Loss' in self.self_training_loss.keys():
                    align_loss = torch.nn.BCELoss()(pred_stu[pseudo_index], previous_pred[pseudo_index])
                    total_loss += self.self_training_loss['Align_Loss'] * align_loss
                    loss_items['Align_Loss'] += align_loss.item()
                # Calculate Teacher Loss
                if 'Teacher_Loss' in self.self_training_loss.keys():
                    teacher_loss = torch.nn.BCELoss()(pred_stu[pseudo_index], pred_glo[pseudo_index]) + \
                                   torch.nn.BCELoss()(pred_stu[pseudo_index], pred_tea[pseudo_index])
                    total_loss += self.self_training_loss['Teacher_Loss'] * teacher_loss
                    loss_items['Teacher_Loss'] += teacher_loss.item()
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
        self._sync_device()
        night_sfda_total_time = time.perf_counter() - night_sfda_start_time
        if self.night_sfda_gflops is None and not self.night_sfda_profile_failed and night_sfda_profile_batch is not None:
            try:
                sfda_prompt.update(night_sfda_profile_batch['pre_prompts'])
                prompt_x_profile, _ = sfda_prompt(night_sfda_profile_batch['x'])
                model_forward_gflops = self._estimate_model_forward_gflops(model, prompt_x_profile.detach())
                self.night_sfda_gflops = model_forward_gflops * 5
                self.night_sfda_profile_batch_size = night_sfda_profile_batch['x'].shape[0]
            except Exception as err:
                self.night_sfda_profile_failed = True
                print('Night_SFDA GFLOPs profiling failed: {}'.format(err))
        print('Night_SFDA total time: {:.6f} s'.format(night_sfda_total_time))
        if not self.night_sfda_stats_printed:
            print('Night_SFDA model learnable parameters: {}'.format(self.night_sfda_model_params))
            if self.night_sfda_gflops is not None and self.night_sfda_profile_batch_size is not None:
                print('Night_SFDA runtime GFLOPs: {:.4f} GFLOPs/batch (batch_size={}), {:.4f} GFLOPs/sample'.format(
                    self.night_sfda_gflops,
                    self.night_sfda_profile_batch_size,
                    self.night_sfda_gflops / self.night_sfda_profile_batch_size
                ))
            self.night_sfda_stats_printed = True


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # Dataset
    parser.add_argument('--Source_Dataset', type=str, default='BKAI',
                        help='BKAI/CVC-ClinicDB/ETIS-LaribPolypDB/Kvasir-SEG')
    parser.add_argument('--Target_Dataset', nargs='+', type=str)

    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--image_size', type=int, default=352)

    # Model
    parser.add_argument('--in_ch', type=int, default=3)
    parser.add_argument('--out_ch', type=int, default=1)

    # Test images per day
    parser.add_argument('--Day_Test_Ratio', type=float, default=0.2)

    ### Daytime: Test-time adaptation
    # Optimizer
    parser.add_argument('--tta_optim', type=str, default='Adam', help='SGD/Adam')
    parser.add_argument('--tta_lr', type=float, default=0.01)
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
    parser.add_argument('--sfda_lr', type=float, default=0.0003)
    # Training
    parser.add_argument('--sfda_batchsize', type=int, default=4)
    parser.add_argument('--sfda_epoch', type=int, default=10)
    parser.add_argument('--sfda_ema', type=float, default=0.999)
    # Loss Selection
    parser.add_argument('--self_training_loss', type=json.loads, default={'Align_Loss': 1.0, 'Teacher_Loss': 1.0},
                        help='Teacher_Loss/Recon_Loss/Feature_Loss/Prototype_Loss/IM_Loss/BN_Loss')

    # Path
    parser.add_argument('--path_save_result', type=str, default='./POLYP/results')
    parser.add_argument('--path_save_log', type=str, default='./POLYP/logs')
    parser.add_argument('--model_root', type=str, default='./POLYP/models')
    parser.add_argument('--dataset_root', type=str, default='./data/Polyp')

    # Cuda (default: the first available device)
    parser.add_argument('--device', type=str, default='cuda:0')

    config = parser.parse_args()

    domains = ['BKAI', 'CVC-ClinicDB', 'ETIS-LaribPolypDB', 'Kvasir-SEG']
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
