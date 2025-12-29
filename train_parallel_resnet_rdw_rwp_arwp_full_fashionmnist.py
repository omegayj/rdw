import torch
import numpy as np
import random
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam, SGD
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from torch.nn.modules.batchnorm import _BatchNorm
from torch.nn import CrossEntropyLoss, MSELoss  # 确保导入这两个损失函数

# 确保可重复性
torch.autograd.set_detect_anomaly(True)


def set_random_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)


# 设备配置
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

# 超参数
num_classes = 10
chnum = 8
hidnum = 128
batch_size = 64
learning_rate = 0.001
epochs = 500
stdset = [1]


# ResNet 模型定义
class BasicBlock(nn.Module):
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


class ResNet(nn.Module):
    def __init__(self, block, num_block, num_classes=100):
        super().__init__()
        self.in_channels = chnum
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, chnum, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(chnum),
            nn.ReLU(inplace=True)
        )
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


def resnet18():
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes)


# RDW 辅助函数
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


# ARWP 辅助类
class ARWP(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, std=0.01, eta=1, beta=0.9, **kwargs):
        assert std >= 0.0, f"Invalid std, should be non-negative: {std}"

        defaults = dict(std=std, **kwargs)
        super(ARWP, self).__init__(params, defaults)

        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)
        self.std = std
        self.eta = eta
        self.beta = beta

    @torch.no_grad()
    def first_step(self, zero_grad=True):
        for group in self.param_groups:
            for p in group["params"]:
                self.state[p]["old_p"] = p.data.clone()
                sh = p.data.shape
                sh_mul = int(np.prod(sh[1:]))

                fisher = None
                pd = p.data
                if "old_g" in self.state[p]:
                    fisher = self.state[p]["old_g"].view(sh[0], -1).sum(dim=1, keepdim=True).repeat(1, sh_mul).view(sh)

                if len(p.data.shape) > 1:
                    e_w = pd.view(sh[0], -1).norm(dim=1, keepdim=True).repeat(1, sh_mul).view(sh)
                    e_w = torch.normal(0, (self.std + 1e-16) * e_w).to(p)
                else:
                    e_w = torch.empty_like(pd).to(p)
                    e_w.normal_(0, self.std * (pd.view(-1).norm().item() + 1e-16))

                if fisher is not None:
                    e_w /= torch.sqrt(1 + self.eta * fisher)

                p.add_(e_w)  # add weight noise

        if zero_grad: self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=True):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None: continue
                p.data = self.state[p]["old_p"]  # get back to "w" from "w + e(w)"
                if "old_g" not in self.state[p]:
                    self.state[p]["old_g"] = p.grad.clone() ** 2
                else:
                    self.state[p]["old_g"] = self.state[p]["old_g"] * self.beta + p.grad.clone() ** 2

        self.base_optimizer.step()  # do the actual update

        if zero_grad: self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is not None, "RWP requires closure, but it was not provided"
        closure = torch.enable_grad()(closure)

        self.first_step(zero_grad=True)
        closure()
        self.second_step()


# 数据集 (FashionMNIST)
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),  # 转为 RGB
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # 归一化到 [-1, 1]
])

train_dataset = datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


# 训练函数
def train_epoch(train_loader, base_model, rdw_model, arwp_model, rwp_model,
                opt_base, opt_rdw, opt_arwp, opt_rwp, loss_ce, loss_mse, curstd, lrforrdw):
    base_model.train()
    rdw_model.train()
    arwp_model.train()
    rwp_model.train()

    total = 0
    correct_base = 0
    correct_rdw1 = 0
    correct_rdw2 = 0
    correct_arwp = 0
    correct_rwp = 0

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

        # ARWP
        opt_arwp.zero_grad()
        out_arwp = arwp_model(train_x.float())
        loss_arwp = loss_ce(out_arwp, train_label.long())
        loss_arwp.backward()
        opt_arwp.step()
        correct_arwp += (out_arwp.argmax(dim=-1) == train_label).sum().item()

        # RWP
        opt_rwp.zero_grad()
        out_rwp = rwp_model(train_x.float())
        loss_rwp = loss_ce(out_rwp, train_label.long())
        loss_rwp.backward()
        opt_rwp.step()
        correct_rwp += (out_rwp.argmax(dim=-1) == train_label).sum().item()

        total += train_label.size(0)

    return (correct_base / total, correct_rdw1 / total, correct_rdw2 / total, correct_arwp / total, correct_rwp / total)


def eval_epoch(test_loader, base_model, rdw_model, arwp_model, rwp_model, curstd, lrforrdw):
    base_model.eval()
    rdw_model.eval()
    arwp_model.eval()
    rwp_model.eval()
    total = 0
    acc_base = acc_rdw1 = acc_rdw2 = acc_arwp = acc_rwp = 0
    for test_x, test_label in test_loader:
        test_x = test_x.to(device)
        test_label = test_label.to(device)
        out_base = base_model(test_x.float())
        out_rdw1, out_rdw2 = rdw_model(test_x.float(), curstd, lrforrdw, device)
        out_arwp = arwp_model(test_x.float())
        out_rwp = rwp_model(test_x.float())
        total += test_label.size(0)
        acc_base += (out_base.argmax(dim=-1) == test_label).sum().item()
        acc_rdw1 += (out_rdw1.argmax(dim=-1) == test_label).sum().item()
        acc_rdw2 += (out_rdw2.argmax(dim=-1) == test_label).sum().item()
        acc_arwp += (out_arwp.argmax(dim=-1) == test_label).sum().item()
        acc_rwp += (out_rwp.argmax(dim=-1) == test_label).sum().item()
    return (acc_base / total, acc_rdw1 / total, acc_rdw2 / total, acc_arwp / total, acc_rwp / total)


# 主训练循环
def main():
    set_random_seed(42)
    # 模型
    base_model = resnet18().to(device)
    rdw_model = ResNet18rdw().to(device)
    arwp_model = resnet18().to(device)
    rwp_model = resnet18().to(device)

    # 优化器
    opt_base = Adam(base_model.parameters(), lr=learning_rate)
    opt_rdw = Adam(rdw_model.parameters(), lr=learning_rate)
    opt_arwp = Adam(arwp_model.parameters(), lr=learning_rate)
    opt_rwp = Adam(rwp_model.parameters(), lr=learning_rate)

    # 损失函数
    loss_ce = CrossEntropyLoss()
    loss_mse = MSELoss()

    # 准备准确率记录
    train_acc_base = np.zeros(epochs)
    val_acc_base = np.zeros(epochs)
    train_acc_rdw1 = np.zeros(epochs)
    train_acc_rdw2 = np.zeros(epochs)
    val_acc_rdw1 = np.zeros(epochs)
    val_acc_rdw2 = np.zeros(epochs)
    train_acc_arwp = np.zeros(epochs)
    val_acc_arwp = np.zeros(epochs)
    train_acc_rwp = np.zeros(epochs)
    val_acc_rwp = np.zeros(epochs)

    for epoch in range(epochs):
        acc_b, acc_r1, acc_r2, acc_arwp, acc_rwp = train_epoch(train_loader, base_model, rdw_model, arwp_model,
                                                               rwp_model,
                                                               opt_base, opt_rdw, opt_arwp, opt_rwp, loss_ce, loss_mse,
                                                               0, 0)
        train_acc_base[epoch] = acc_b
        train_acc_rdw1[epoch] = acc_r1
        train_acc_rdw2[epoch] = acc_r2
        train_acc_arwp[epoch] = acc_arwp
        train_acc_rwp[epoch] = acc_rwp

        val_acc_b, val_acc_r1, val_acc_r2, val_acc_arwp, val_acc_rwp = eval_epoch(test_loader, base_model, rdw_model,
                                                                                  arwp_model, rwp_model, 0, 0)
        val_acc_base[epoch] = val_acc_b
        val_acc_rdw1[epoch] = val_acc_r1
        val_acc_rdw2[epoch] = val_acc_r2
        val_acc_arwp[epoch] = val_acc_arwp
        val_acc_rwp[epoch] = val_acc_rwp

        print(
            f"Epoch {epoch + 1}/{epochs} | Base Model: {acc_b:.4f} | RDW1: {acc_r1:.4f} | RDW2: {acc_r2:.4f} | ARWP: {acc_arwp:.4f} | RWP: {acc_rwp:.4f}")

    # 绘制训练准确率和验证准确率的图像
    plt.figure(figsize=(10, 6))
    plt.plot(range(epochs), train_acc_base, label='ResNet Train')
    plt.plot(range(epochs), val_acc_base, label='ResNet Val')

    # RDW部分，记录w1和w2的准确率
    plt.plot(range(epochs), train_acc_rdw1, label='RDW w1 Train')
    plt.plot(range(epochs), val_acc_rdw1, label='RDW w1 Val')
    plt.plot(range(epochs), train_acc_rdw2, label='RDW w2 Train')
    plt.plot(range(epochs), val_acc_rdw2, label='RDW w2 Val')

    # ARWP部分
    plt.plot(range(epochs), train_acc_arwp, label='ARWP Train')
    plt.plot(range(epochs), val_acc_arwp, label='ARWP Val')

    # RWP部分，训练和验证的准确率
    plt.plot(range(epochs), train_acc_rwp, label='RWP Train')  # RWP的训练准确率
    plt.plot(range(epochs), val_acc_rwp, label='RWP Val')  # RWP的验证准确率

    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('Parallel Training Accuracies')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # 保存图像
    fig_path = f"svfig/cifar10_merged_sd{42}_bs{batch_size}_lr{learning_rate}_ch{chnum}_ssfull_hd{hidnum}.png"
    plt.savefig(fig_path)


if __name__ == "__main__":
    main()
