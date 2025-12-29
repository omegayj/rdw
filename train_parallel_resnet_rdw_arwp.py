# ==== Global init (moved to the very top) ====
import torch, numpy as np, random

# 调试：定位计算图异常
torch.autograd.set_detect_anomaly(True)


# 统一随机种子
def set_random_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)


# 设备
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

# 实验全局超参（供类/函数使用）
num_classes = 10
chnum = 8
hidnum = 128

wei_mulmin = -0.1
wei_mulmax = 0.1

batchset = [32, 64]
lrset = [0.01, 0.001]
all_epoch = 500
subsetsizeset = [5000, 10000]
stdmultiset = [1]
stdset = [1]
lrforrdw = 0
curstd = 0
# ==== End of global init ====


# !/usr/bin/env python
# coding: utf-8
"""
Parallel training script:
- Base ResNet
- RDW (random weight perturb pairwise consistency) variant
- ARWP (train_marwp.py-style) training (replacing the previous RWP block)
  NOTE: 仅将 RWP 训练逻辑替换为 train_marwp.py 中的 ARWP 方法；其它内容保持不变以便对比。
"""
import os
import math
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import MSELoss, CrossEntropyLoss
from torch.optim import Adam, SGD
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from torch.nn.modules.batchnorm import _BatchNorm





class BasicBlock(nn.Module):
    """Basic Block for resnet 18 and resnet 34

    """

    # BasicBlock and BottleNeck block
    # have different output size
    # we use class attribute expansion
    # to distinct
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        # residual function
        self.residual_function = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels * BasicBlock.expansion, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels * BasicBlock.expansion)
        )

        # shortcut
        self.shortcut = nn.Sequential()

        # the shortcut output dimension is not the same with residual function
        # use 1*1 convolution to match the dimension
        if stride != 1 or in_channels != BasicBlock.expansion * out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * BasicBlock.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * BasicBlock.expansion)
            )

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.residual_function(x) + self.shortcut(x))


class BottleNeck(nn.Module):
    """Residual block for resnet over 50 layers

    """
    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.residual_function = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, stride=stride, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels * BottleNeck.expansion, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels * BottleNeck.expansion),
        )

        self.shortcut = nn.Sequential()

        if stride != 1 or in_channels != out_channels * BottleNeck.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * BottleNeck.expansion, stride=stride, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels * BottleNeck.expansion)
            )

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.residual_function(x) + self.shortcut(x))


class ResNet(nn.Module):

    def __init__(self, block, num_block, num_classes=100):
        super().__init__()

        self.in_channels = chnum

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, chnum, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(chnum),
            nn.ReLU(inplace=True))
        # we use a different inputsize than the original paper
        # so conv2_x's stride is 1
        self.conv2_x = self._make_layer(block, chnum, num_block[0], 1)
        self.conv3_x = self._make_layer(block, chnum * 2, num_block[1], 2)
        self.conv4_x = self._make_layer(block, chnum * 4, num_block[2], 2)
        self.conv5_x = self._make_layer(block, chnum * 8, num_block[3], 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(chnum * 8 * block.expansion, num_classes)

    def _make_layer(self, block, out_channels, num_blocks, stride):
        """make resnet layers(by layer i didnt mean this 'layer' was the
        same as a neuron netowork layer, ex. conv layer), one layer may
        contain more than one residual block

        Args:
            block: block type, basic block or bottle neck block
            out_channels: output depth channel number of this layer
            num_blocks: how many blocks per layer
            stride: the stride of the first block of this layer

        Return:
            return a resnet layer
        """

        # we have num_block blocks per layer, the first block
        # could be 1 or 2, other blocks would always be 1
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride))
            self.in_channels = out_channels * block.expansion

        return nn.Sequential(*layers)

    def forward(self, x):
        output = self.conv1(x)
        output = self.conv2_x(output)
        output = self.conv3_x(output)
        output = self.conv4_x(output)
        output = self.conv5_x(output)
        output = self.avg_pool(output)
        output = output.view(output.size(0), -1)
        output = self.fc(output)

        return output


def resnet18():
    """ return a ResNet 18 object
    """
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes)


def resnet34():
    """ return a ResNet 34 object
    """
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes)


def resnet50():
    """ return a ResNet 50 object
    """
    return ResNet(BottleNeck, [3, 4, 6, 3], num_classes)


def resnet101():
    """ return a ResNet 101 object
    """
    return ResNet(BottleNeck, [3, 4, 23, 3], num_classes)


def resnet152():
    """ return a ResNet 152 object
    """
    return ResNet(BottleNeck, [3, 8, 36, 3], num_classes)


# ============ RDW helpers ============

def generate_random_weights(params, curstd, lrforrdw, device):
    allweis = []
    tmpstd = curstd * lrforrdw
    for param in params:
        curweistd = 0.5 + random.random() / 2
        wei_mulmax = curweistd * tmpstd
        wei_mulmin = -wei_mulmax
        randommean = random.random() * tmpstd - tmpstd / 2
        weights = (torch.rand(param.size()).to(device) * (wei_mulmax - wei_mulmin) + wei_mulmin + randommean)
        allweis.append(weights)
    return allweis


def perturb_parameters(params, allweis):
    with torch.no_grad():
        for param, weight in zip(params, allweis):
            param.data += weight


def restore_parameters(params, allweis):
    with torch.no_grad():
        for param, weight in zip(params, allweis):
            param.data -= weight


class ResNet18rdw(nn.Module):
    def __init__(self):
        super(ResNet18rdw, self).__init__()
        self.md = resnet18()
        self.params = list(self.md.parameters())

    def forward(self, x, curstd, lrforrdw, device):
        y = self.md(x)
        allweis = generate_random_weights(self.params, curstd, lrforrdw, device)
        perturb_parameters(self.params, allweis)
        y2 = self.md(x)
        restore_parameters(self.params, allweis)
        return y, y2


# ============ ARWP (train_marwp.py style) helpers ============
# BN running stats on/off
def _disable_running_stats(module):
    if isinstance(module, _BatchNorm):
        module.backup_momentum = module.momentum
        module.momentum = 0

def _enable_running_stats(module):
    if isinstance(module, _BatchNorm) and hasattr(module, "backup_momentum"):
        module.momentum = module.backup_momentum

def disable_running_stats(model):
    model.apply(_disable_running_stats)

def enable_running_stats(model):
    model.apply(_enable_running_stats)

# Flatten/restore grad helpers
def get_model_grad_vec(model: nn.Module) -> torch.Tensor:
    vec = []
    for _, p in model.named_parameters():
        if p.grad is None:
            vec.append(torch.zeros_like(p).reshape(-1))
        else:
            vec.append(p.grad.detach().reshape(-1))
    return torch.cat(vec, 0)

def update_grad(model: nn.Module, grad_vec: torch.Tensor):
    idx = 0
    for _, p in model.named_parameters():
        shape = p.grad.shape if p.grad is not None else p.data.shape
        size = int(np.prod(shape))
        if p.grad is None:
            p.grad = torch.zeros_like(p.data)
        p.grad.data = grad_vec[idx:idx+size].reshape(shape).clone()
        idx += size

# Cosine scheduler helpers (keep to match原脚本)
def _cosine_annealing(step, total_steps, lr_max, lr_min):
    return lr_min + (lr_max - lr_min) * 0.5 * (1 + np.cos(step / total_steps * np.pi))

def get_cosine_annealing_scheduler(optimizer, epochs, steps_per_epoch, base_lr):
    lr_min = 0.0
    total_steps = epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: _cosine_annealing(step, total_steps, 1, lr_min / base_lr))
    return scheduler


def accuracy(pred, target):
    pred_idx = torch.argmax(pred, dim=-1)
    return (pred_idx == target).float().mean().item()


def ensure_dirs():
    for d in ["svfile", "svfig", "models"]:
        os.makedirs(d, exist_ok=True)


def train_epoch(train_loader, base_model, rdw_model, arwp_model,
                opt_base, opt_rdw, opt_arwp, loss_ce, loss_mse, curstd, lrforrdw,
                arwp_sigma=0.01, arwp_eta=1.0, arwp_beta=0.9, arwp_lambda=0.5, arwp_state=None):
    """单个 epoch 训练（Base + RDW + ARWP），其中 ARWP 的实现来自 train_marwp.py。"""
    if arwp_state is None:
        arwp_state = {}

    # 持久状态（跨 batch / epoch）
    state = arwp_state.setdefault("inner", {})
    step = state.get("step", 0)
    fisher_arr = state.get("fisher_arr", None)  # list of tensors per-param
    g0_vec = state.get("g0", None)

    base_model.train()
    rdw_model.train()
    arwp_model.train()

    total = 0
    correct_base = 0
    correct_rdw1 = 0
    correct_rdw2 = 0
    correct_arwp = 0

    for train_x, train_label in train_loader:
        train_x = train_x.to(device)
        train_label = train_label.to(device)

        # === Base ===
        opt_base.zero_grad()
        out_base = base_model(train_x.float())
        loss_base = loss_ce(out_base, train_label.long())
        loss_base.backward()
        opt_base.step()
        correct_base += (out_base.argmax(dim=-1) == train_label).sum().item()

        # === RDW ===
        opt_rdw.zero_grad()
        out_rdw1, out_rdw2 = rdw_model(train_x.float(), curstd, lrforrdw, device)
        loss_rdw_cls = loss_ce(out_rdw1, train_label.long())
        loss_rdw_cons = loss_mse(out_rdw2, out_rdw1)
        (100 * loss_rdw_cls + loss_rdw_cons).backward()
        opt_rdw.step()
        correct_rdw1 += (out_rdw1.argmax(dim=-1) == train_label).sum().item()
        correct_rdw2 += (out_rdw2.argmax(dim=-1) == train_label).sum().item()

        # === ARWP (train_marwp.py 风格) ===
        # 两步交替：偶数步计算 g0；奇数步加噪求 g1，混合梯度并更新
        if step % 2 == 0:
            enable_running_stats(arwp_model)
            opt_arwp.zero_grad()
            out = arwp_model(train_x.float())
            loss = loss_ce(out, train_label.long())
            loss.backward()
            g0_vec = get_model_grad_vec(arwp_model)
            # 不 step，等待下一小步一起更新
        else:
            disable_running_stats(arwp_model)
            # 生成噪声并加到权重上
            noise = []
            with torch.no_grad():
                for ii, p in enumerate(arwp_model.parameters()):
                    sh = p.data.shape
                    if len(sh) == 0:
                        noise.append(torch.zeros_like(p))
                        continue
                    if len(sh) > 1:
                        # 按行范数构造缩放（与 train_marwp.py 对齐）
                        sh_mul = int(np.prod(sh[1:]))
                        e_w = p.view(sh[0], -1).norm(dim=1, keepdim=True).repeat(1, sh_mul).view(sh)
                        temp = torch.normal(mean=0.0, std=arwp_sigma * (e_w + 1e-16)).to(p.device)
                    else:
                        temp = torch.empty_like(p, device=p.device)
                        temp.normal_(0, arwp_sigma * (p.view(-1).norm().item() + 1e-16))
                    # Fisher 自适应缩放
                    if fisher_arr is not None and len(fisher_arr) > 0:
                        fisher = fisher_arr[ii]
                        if fisher is not None:
                            # 将 fisher 按行 broadcast
                            if len(sh) > 1:
                                sh_mul = int(np.prod(sh[1:]))
                                fisher_b = fisher.view(sh[0], -1).sum(dim=1, keepdim=True).repeat(1, sh_mul).view(sh)
                            else:
                                fisher_b = fisher
                            temp /= torch.sqrt(1 + arwp_eta * fisher_b)
                    noise.append(temp)
                    p.data.add_(temp)

            # 前向 + 反传（带噪）
            out = arwp_model(train_x.float())
            loss = loss_ce(out, train_label.long())
            opt_arwp.zero_grad()
            loss.backward()

            # 更新 fisher = beta * fisher + grad^2
            if fisher_arr is None:
                fisher_arr = [None for _ in arwp_model.parameters()]
            ii = 0
            for p in arwp_model.parameters():
                if p.grad is None:
                    cur = torch.zeros_like(p.data)
                else:
                    cur = p.grad.clone() ** 2
                fisher_arr[ii] = (fisher_arr[ii] * arwp_beta + cur) if (fisher_arr[ii] is not None) else cur
                ii += 1

            # 去噪回到原权重
            with torch.no_grad():
                for p, n in zip(arwp_model.parameters(), noise):
                    p.data.sub_(n)

            # 组装混合梯度并更新
            g1_vec = get_model_grad_vec(arwp_model)
            if g0_vec is None:
                mix = g1_vec
            else:
                mix = arwp_lambda * g1_vec + (1 - arwp_lambda) * g0_vec
            update_grad(arwp_model, mix)
            opt_arwp.step()

            # 评估当前 batch 的 ARWP 预测
            with torch.no_grad():
                out = arwp_model(train_x.float())

            correct_arwp += (out.argmax(dim=-1) == train_label).sum().item()

        # 若是偶数步，我们也统计一次准确率（用未加噪的输出）
        if step % 2 == 0:
            with torch.no_grad():
                out_tmp = arwp_model(train_x.float())
            correct_arwp += (out_tmp.argmax(dim=-1) == train_label).sum().item()

        total += train_label.size(0)
        step += 1

    # 回写状态
    state["step"] = step
    state["fisher_arr"] = fisher_arr
    state["g0"] = g0_vec
    arwp_state["inner"] = state

    return (correct_base / total, correct_rdw1 / total, correct_rdw2 / total, correct_arwp / total), arwp_state


@torch.no_grad()
def eval_epoch(test_loader, base_model, rdw_model, arwp_model, curstd, lrforrdw):
    base_model.eval(); rdw_model.eval(); arwp_model.eval()
    total = 0
    acc_base = acc_rdw1 = acc_rdw2 = acc_arwp = 0
    for test_x, test_label in test_loader:
        test_x = test_x.to(device)
        test_label = test_label.to(device)

        out_base = base_model(test_x.float())
        out_rdw1, out_rdw2 = rdw_model(test_x.float(), curstd, lrforrdw, device)
        out_arwp = arwp_model(test_x.float())

        total += test_label.size(0)
        acc_base += (out_base.argmax(dim=-1) == test_label).sum().item()
        acc_rdw1 += (out_rdw1.argmax(dim=-1) == test_label).sum().item()
        acc_rdw2 += (out_rdw2.argmax(dim=-1) == test_label).sum().item()
        acc_arwp += (out_arwp.argmax(dim=-1) == test_label).sum().item()
    return (acc_base / total, acc_rdw1 / total, acc_rdw2 / total, acc_arwp / total)


def main():
    # Hyperparameters derived from Untitled7.py defaults
    num_classes = 10
    chnum_local = 8
    hidnum_local = 128
    batchset_local = [32, 64]
    lrset_local = [0.01, 0.001]
    all_epoch_local = 500
    subsetsizeset_local = [5000, 10000]
    stdmultiset_local = [1]
    stdset_local = [1]

    # ARWP (train_marwp.py) 默认超参
    arwp_sigma = 0.01
    arwp_eta = 1.0
    arwp_beta = 0.9
    arwp_lambda = 0.5

    ensure_dirs()

    for seed in range(3):
        for batch_size in batchset_local:
            for lr in lrset_local:
                for subset_size in subsetsizeset_local:
                    for stdmulti in stdmultiset_local:
                        for std in stdset_local:
                            set_random_seed(seed)
                            # Data
                            train_ds = datasets.CIFAR10(root='./train', train=True, transform=transforms.Compose([
                                transforms.Resize((32, 32)),
                                transforms.ToTensor(),
                                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                     std=[0.229, 0.224, 0.225])
                            ]), download=True)
                            test_ds = datasets.CIFAR10(root='./test', train=False, transform=transforms.Compose([
                                transforms.Resize((32, 32)),
                                transforms.ToTensor(),
                                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                     std=[0.229, 0.224, 0.225])
                            ]), download=True)

                            train_ds.data = train_ds.data[:subset_size]
                            train_ds.targets = train_ds.targets[:subset_size]
                            test_ds.data = test_ds.data[:subset_size]
                            test_ds.targets = test_ds.targets[:subset_size]

                            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
                            test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

                            # Models
                            base_model = resnet18().to(device)
                            rdw_model = ResNet18rdw().to(device)
                            arwp_model = resnet18().to(device)

                            # sync RDW base and ARWP with base_model init to keep parity
                            rdw_model.md.load_state_dict(base_model.state_dict())
                            arwp_model.load_state_dict(base_model.state_dict())

                            # Estimate curstd as in Untitled7
                            sumstd = 0; cntstd = 0
                            for p in base_model.parameters():
                                sumstd += p.std(); cntstd += 1
                            curstd_local = 1000 * sumstd.item() / cntstd
                            lrforrdw_local = lr

                            # Optimizers
                            opt_base = Adam(base_model.parameters(), lr=lr)
                            opt_rdw = Adam(rdw_model.parameters(), lr=lr)

                            # ARWP 使用标准 SGD，与 train_marwp.py 一致；依旧使用余弦 LR 进行公平对比
                            opt_arwp = SGD(arwp_model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)

                            # Cosine scheduler per-iteration for ARWP (其余保持常数 lr)
                            steps_per_epoch = len(train_loader)
                            arwp_scheduler = get_cosine_annealing_scheduler(opt_arwp, all_epoch_local, steps_per_epoch, lr)

                            loss_ce = CrossEntropyLoss()
                            loss_mse = MSELoss()

                            epochs = np.arange(0, all_epoch_local)
                            # Tracking
                            train_acc_base = np.zeros(all_epoch_local)
                            val_acc_base = np.zeros(all_epoch_local)
                            train_acc_rdw1 = np.zeros(all_epoch_local)
                            train_acc_rdw2 = np.zeros(all_epoch_local)
                            val_acc_rdw1 = np.zeros(all_epoch_local)
                            val_acc_rdw2 = np.zeros(all_epoch_local)
                            train_acc_arwp = np.zeros(all_epoch_local)
                            val_acc_arwp = np.zeros(all_epoch_local)

                            log_path = f"svfile/cifar10_parallel_arwp_sd{seed}_bs{batch_size}_lr{lr}_ch{chnum_local}_ss{subset_size}_hd{hidnum_local}.txt"
                            with open(log_path, "w") as logf:
                                # ARWP 状态（跨 epoch 持续）
                                arwp_state = {}

                                for epoch in range(all_epoch_local):
                                    # Train
                                    (acc_b, acc_r1, acc_r2, acc_ar), arwp_state = train_epoch(
                                        train_loader, base_model, rdw_model, arwp_model,
                                        opt_base, opt_rdw, opt_arwp, loss_ce, loss_mse,
                                        curstd_local, lrforrdw_local,
                                        arwp_sigma=arwp_sigma, arwp_eta=arwp_eta,
                                        arwp_beta=arwp_beta, arwp_lambda=arwp_lambda,
                                        arwp_state=arwp_state
                                    )
                                    # Advance scheduler by steps_per_epoch
                                    for _ in range(steps_per_epoch):
                                        arwp_scheduler.step()

                                    train_acc_base[epoch] = acc_b
                                    train_acc_rdw1[epoch] = acc_r1
                                    train_acc_rdw2[epoch] = acc_r2
                                    train_acc_arwp[epoch] = acc_ar

                                    # Eval
                                    vb, vr1, vr2, varwp = eval_epoch(test_loader, base_model, rdw_model, arwp_model,
                                                                     curstd_local, lrforrdw_local)
                                    val_acc_base[epoch] = vb
                                    val_acc_rdw1[epoch] = vr1
                                    val_acc_rdw2[epoch] = vr2
                                    val_acc_arwp[epoch] = varwp

                                    line = (f"epoch:{epoch}, base_train:{acc_b:.3f}, base_val:{vb:.3f}, "
                                            f"rdw1_train:{acc_r1:.3f}, rdw2_train:{acc_r2:.3f}, "
                                            f"rdw1_val:{vr1:.3f}, rdw2_val:{vr2:.3f}, "
                                            f"arwp_train:{acc_ar:.3f}, arwp_val:{varwp:.3f}\n")
                                    print(line.strip()); logf.write(line)

                                # Plot at the end
                                plt.figure(figsize=(10, 6))
                                plt.plot(epochs, train_acc_base, label='ResNet Train')
                                plt.plot(epochs, val_acc_base, label='ResNet Val')
                                plt.plot(epochs, train_acc_rdw1, label='RDW w1 Train')
                                plt.plot(epochs, val_acc_rdw1, label='RDW w1 Val')
                                plt.plot(epochs, train_acc_rdw2, label='RDW w2 Train')
                                plt.plot(epochs, val_acc_rdw2, label='RDW w2 Val')
                                plt.plot(epochs, train_acc_arwp, label='ARWP Train')
                                plt.plot(epochs, val_acc_arwp, label='ARWP Val')
                                plt.xlabel('Epochs'); plt.ylabel('Accuracy'); plt.title('Parallel Training Accuracies')
                                plt.legend(); plt.grid(True)
                                fig_path = f"svfig/cifar10_parallel_arwp_sd{seed}_bs{batch_size}_lr{lr}_ch{chnum_local}_ss{subset_size}_hd{hidnum_local}.png"
                                plt.savefig(fig_path)

                                # Save models
                                torch.save(base_model, f"models/base_sd{seed}_bs{batch_size}_lr{lr}_ss{subset_size}.pt")
                                torch.save(rdw_model, f"models/rdw_sd{seed}_bs{batch_size}_lr{lr}_ss{subset_size}.pt")
                                torch.save(arwp_model, f"models/arwp_sd{seed}_bs{batch_size}_lr{lr}_ss{subset_size}.pt")


if __name__ == '__main__':
    main()