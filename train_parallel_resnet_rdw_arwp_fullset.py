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
stdset = [1]
lrforrdw = 0
curstd = 0
# ==== End of global init ====


# !/usr/bin/env python
# coding: utf-8
"""
Parallel training script (full dataset):
- Base ResNet
- RDW (random weight perturb pairwise consistency) variant
- ARWP (train_marwp.py-style) training (replacing previous RWP optimizer branch)
  NOTE: 仅将 RWP 训练逻辑替换为 train_marwp.py 中的 ARWP 方法；其它内容保持不变以便对比。
"""
import os
import numpy as np
import torch
import torch.nn as nn
from torch.nn import MSELoss, CrossEntropyLoss
from torch.optim import Adam, SGD
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from torch.nn.modules.batchnorm import _BatchNorm


torch.autograd.set_detect_anomaly(True)
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'


class BasicBlock(nn.Module):
    """Basic Block for resnet 18 and resnet 34"""
    expansion = 1
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.residual_function = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels * BasicBlock.expansion, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels * BasicBlock.expansion)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != BasicBlock.expansion * out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * BasicBlock.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * BasicBlock.expansion)
            )
    def forward(self, x):
        return nn.ReLU(inplace=True)(self.residual_function(x) + self.shortcut(x))


class BottleNeck(nn.Module):
    """Residual block for resnet over 50 layers"""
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
        self.conv2_x = self._make_layer(block, chnum, num_block[0], 1)
        self.conv3_x = self._make_layer(block, chnum * 2, num_block[1], 2)
        self.conv4_x = self._make_layer(block, chnum * 4, num_block[2], 2)
        self.conv5_x = self._make_layer(block, chnum * 8, num_block[3], 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(chnum * 8 * block.expansion, num_classes)
    def _make_layer(self, block, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_channels, out_channels, s))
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


def resnet18():  return ResNet(BasicBlock, [2, 2, 2, 2], num_classes)
def resnet34():  return ResNet(BasicBlock, [3, 4, 6, 3], num_classes)
def resnet50():  return ResNet(BottleNeck, [3, 4, 6, 3], num_classes)
def resnet101(): return ResNet(BottleNeck, [3, 4, 23, 3], num_classes)
def resnet152(): return ResNet(BottleNeck, [3, 8, 36, 3], num_classes)


# ============ RDW helpers ============
def generate_random_weights(params, curstd, lrforrdw, device):
    allweis = []
    tmpstd = curstd * lrforrdw
    import random as _rnd
    for param in params:
        curweistd = 0.5 + _rnd.random() / 2
        wei_mulmax = curweistd * tmpstd
        wei_mulmin = -wei_mulmax
        randommean = _rnd.random() * tmpstd - tmpstd / 2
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
def _disable_running_stats(module):
    if isinstance(module, _BatchNorm):
        module.backup_momentum = module.momentum
        module.momentum = 0

def _enable_running_stats(module):
    if isinstance(module, _BatchNorm) and hasattr(module, "backup_momentum"):
        module.momentum = module.backup_momentum

def disable_running_stats(model): model.apply(_disable_running_stats)

def enable_running_stats(model):  model.apply(_enable_running_stats)


def get_model_grad_vec(model: nn.Module) -> torch.Tensor:
    vec = []
    for _, p in model.named_parameters():
        if p.grad is None:
            vec.append(torch.zeros_like(p).reshape(-1))
        else:
            vec.append(p.grad.detach().reshape(-1))
    return torch.cat(vec, 0) if len(vec) else torch.tensor([])


def update_grad(model: nn.Module, grad_vec: torch.Tensor):
    idx = 0
    for _, p in model.named_parameters():
        shape = p.grad.shape if p.grad is not None else p.data.shape
        size = int(np.prod(shape))
        if p.grad is None:
            p.grad = torch.zeros_like(p.data)
        p.grad.data = grad_vec[idx:idx+size].reshape(shape).clone()
        idx += size


def _cosine_annealing(step, total_steps, lr_max, lr_min):
    import numpy as _np
    return lr_min + (lr_max - lr_min) * 0.5 * (1 + _np.cos(step / total_steps * _np.pi))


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
    if arwp_state is None:
        arwp_state = {}
    state = arwp_state.setdefault("inner", {})
    step = state.get("step", 0)
    fisher_arr = state.get("fisher_arr", None)
    g0_vec = state.get("g0", None)

    base_model.train(); rdw_model.train(); arwp_model.train()

    total = 0
    correct_base = correct_rdw1 = correct_rdw2 = correct_arwp = 0

    for train_x, train_label in train_loader:
        train_x = train_x.to(device)
        train_label = train_label.to(device)

        # Base
        opt_base.zero_grad()
        out_base = base_model(train_x.float())
        loss_base = loss_ce(out_base, train_label.long())
        loss_base.backward()
        opt_base.step()
        correct_base += (out_base.argmax(dim=-1) == train_label).sum().item()

        # RDW
        opt_rdw.zero_grad()
        out_rdw1, out_rdw2 = rdw_model(train_x.float(), curstd, lrforrdw, device)
        loss_rdw_cls = loss_ce(out_rdw1, train_label.long())
        loss_rdw_cons = loss_mse(out_rdw2, out_rdw1)
        (100 * loss_rdw_cls + loss_rdw_cons).backward()
        opt_rdw.step()
        correct_rdw1 += (out_rdw1.argmax(dim=-1) == train_label).sum().item()
        correct_rdw2 += (out_rdw2.argmax(dim=-1) == train_label).sum().item()

        # ARWP two-step
        if step % 2 == 0:
            enable_running_stats(arwp_model)
            opt_arwp.zero_grad()
            out = arwp_model(train_x.float())
            loss = loss_ce(out, train_label.long())
            loss.backward()
            g0_vec = get_model_grad_vec(arwp_model)
        else:
            disable_running_stats(arwp_model)
            noise = []
            with torch.no_grad():
                for ii, p in enumerate(arwp_model.parameters()):
                    sh = p.data.shape
                    if len(sh) == 0:
                        noise.append(torch.zeros_like(p)); continue
                    if len(sh) > 1:
                        sh_mul = int(np.prod(sh[1:]))
                        e_w = p.view(sh[0], -1).norm(dim=1, keepdim=True).repeat(1, sh_mul).view(sh)
                        temp = torch.normal(mean=0.0, std=arwp_sigma * (e_w + 1e-16)).to(p.device)
                    else:
                        temp = torch.empty_like(p, device=p.device)
                        temp.normal_(0, arwp_sigma * (p.view(-1).norm().item() + 1e-16))
                    if fisher_arr is not None and len(fisher_arr) > 0:
                        fisher = fisher_arr[ii]
                        if fisher is not None:
                            if len(sh) > 1:
                                sh_mul = int(np.prod(sh[1:]))
                                fisher_b = fisher.view(sh[0], -1).sum(dim=1, keepdim=True).repeat(1, sh_mul).view(sh)
                            else:
                                fisher_b = fisher
                            temp /= torch.sqrt(1 + arwp_eta * fisher_b)
                    noise.append(temp)
                    p.data.add_(temp)

            out = arwp_model(train_x.float())
            loss = loss_ce(out, train_label.long())
            opt_arwp.zero_grad()
            loss.backward()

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

            with torch.no_grad():
                for p, n in zip(arwp_model.parameters(), noise):
                    p.data.sub_(n)

            g1_vec = get_model_grad_vec(arwp_model)
            mix = g1_vec if g0_vec is None else (arwp_lambda * g1_vec + (1 - arwp_lambda) * g0_vec)
            update_grad(arwp_model, mix)
            opt_arwp.step()

            with torch.no_grad():
                out = arwp_model(train_x.float())
            correct_arwp += (out.argmax(dim=-1) == train_label).sum().item()

        if step % 2 == 0:
            with torch.no_grad():
                out_tmp = arwp_model(train_x.float())
            correct_arwp += (out_tmp.argmax(dim=-1) == train_label).sum().item()

        total += train_label.size(0)
        step += 1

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
    # Hyperparameters
    num_classes = 10
    chnum_local = 8
    hidnum_local = 128
    batchset_local = [32, 64]
    lrset_local = [0.01, 0.001]
    all_epoch_local = 500
    stdset_local = [1]

    # ARWP defaults
    arwp_sigma = 0.01
    arwp_eta = 1.0
    arwp_beta = 0.9
    arwp_lambda = 0.5

    ensure_dirs()

    for seed in range(3):
        for batch_size in batchset_local:
            for lr in lrset_local:
                for std in stdset_local:
                    set_random_seed(seed)
                    # Data (full CIFAR10, no subset slicing)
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

                    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
                    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

                    # Models
                    base_model = resnet18().to(device)
                    rdw_model = ResNet18rdw().to(device)
                    arwp_model = resnet18().to(device)

                    # sync RDW base and ARWP with base_model init to keep parity
                    rdw_model.md.load_state_dict(base_model.state_dict())
                    arwp_model.load_state_dict(base_model.state_dict())

                    # Estimate curstd
                    sumstd = 0; cntstd = 0
                    for p in base_model.parameters():
                        sumstd += p.std(); cntstd += 1
                    curstd_local = 1000 * sumstd.item() / cntstd
                    lrforrdw_local = lr

                    # Optimizers
                    opt_base = Adam(base_model.parameters(), lr=lr)
                    opt_rdw = Adam(rdw_model.parameters(), lr=lr)
                    opt_arwp = SGD(arwp_model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)

                    # Cosine scheduler for ARWP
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

                    log_path = f"svfile/cifar10_parallel_arwp_full_sd{seed}_bs{batch_size}_lr{lr}_ch{chnum_local}_ssfull_hd{hidnum_local}.txt"
                    with open(log_path, "w") as logf:
                        arwp_state = {}
                        for epoch in range(all_epoch_local):
                            (acc_b, acc_r1, acc_r2, acc_ar), arwp_state = train_epoch(
                                train_loader, base_model, rdw_model, arwp_model,
                                opt_base, opt_rdw, opt_arwp, loss_ce, loss_mse,
                                curstd_local, lrforrdw_local,
                                arwp_sigma=arwp_sigma, arwp_eta=arwp_eta,
                                arwp_beta=arwp_beta, arwp_lambda=arwp_lambda,
                                arwp_state=arwp_state
                            )
                            for _ in range(steps_per_epoch):
                                arwp_scheduler.step()

                            train_acc_base[epoch] = acc_b
                            train_acc_rdw1[epoch] = acc_r1
                            train_acc_rdw2[epoch] = acc_r2
                            train_acc_arwp[epoch] = acc_ar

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
                        plt.xlabel('Epochs'); plt.ylabel('Accuracy'); plt.title('Parallel Training Accuracies (Full)')
                        plt.legend(); plt.grid(True)
                        fig_path = f"svfig/cifar10_parallel_arwp_full_sd{seed}_bs{batch_size}_lr{lr}_ch{chnum_local}_ssfull_hd{hidnum_local}.png"
                        plt.savefig(fig_path)

                        # Save models
                        torch.save(base_model, f"models/base_sd{seed}_bs{batch_size}_lr{lr}_ssfull.pt")
                        torch.save(rdw_model, f"models/rdw_sd{seed}_bs{batch_size}_lr{lr}_ssfull.pt")
                        torch.save(arwp_model, f"models/arwp_sd{seed}_bs{batch_size}_lr{lr}_ssfull.pt")


if __name__ == '__main__':
    main()
