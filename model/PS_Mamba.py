import math
import torch
import torch.nn.functional as F
from torch import nn
from mamba_ssm import Mamba


class ForgetCalibration(nn.Module):
    def __init__(self, channels, hidden_ratio=0.5):
        super().__init__()
        hidden_dim = max(4, int(channels * hidden_ratio))
        self.context_proj = nn.Sequential(
            nn.Linear(channels, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, channels),
        )
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, forget_score, base_seq, update_seq):
        context = torch.mean(torch.abs(update_seq - base_seq), dim=1)
        context_bias = torch.tanh(self.context_proj(context)).unsqueeze(1)
        calibrated_forget = forget_score * (1.0 + self.scale * context_bias)
        calibrated_forget = torch.clamp(calibrated_forget, min=0.0, max=1.0)
        return calibrated_forget


class TemporalForgetGate(nn.Module):
    def __init__(self, channels, hidden_ratio=0.5):
        super().__init__()
        hidden_dim = max(4, int(channels * hidden_ratio))
        self.decay_rate = nn.Parameter(torch.ones(channels))
        self.score = nn.Sequential(
            nn.Linear(channels * 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, channels),
        )
        self.calibration = ForgetCalibration(channels, hidden_ratio=hidden_ratio)

    def forward(self, base_seq, update_seq):
        batch_size, seq_len, channels = base_seq.shape
        time_steps = torch.linspace(0, 1, steps=seq_len, device=base_seq.device, dtype=base_seq.dtype)
        time_steps = time_steps.view(1, seq_len, 1)
        decay = torch.exp(-F.softplus(self.decay_rate).view(1, 1, channels) * time_steps)
        discrepancy = torch.abs(update_seq - base_seq)
        gate_input = torch.cat([base_seq, discrepancy, decay.expand(batch_size, -1, -1)], dim=-1)
        forget_score = torch.sigmoid(self.score(gate_input))
        return self.calibration(forget_score, base_seq, update_seq)


class SpeMamba(nn.Module):
    def __init__(self, channels, token_num=8, use_residual=True, group_num=4):
        super(SpeMamba, self).__init__()
        self.token_num = token_num
        self.use_residual = use_residual

        self.group_channel_num = math.ceil(channels / token_num)
        self.channel_num = self.token_num * self.group_channel_num

        self.mamba = Mamba(
            d_model=self.group_channel_num,
            d_state=16,
            d_conv=4,
            expand=2,
        )
        self.forget_gate = TemporalForgetGate(self.group_channel_num)

        self.proj = nn.Sequential(
            nn.GroupNorm(group_num, self.channel_num),
            nn.SiLU()
        )

    def padding_feature(self, x):
        batch_size, channels, height, width = x.shape
        if channels < self.channel_num:
            pad_c = self.channel_num - channels
            pad_features = torch.zeros((batch_size, pad_c, height, width), device=x.device, dtype=x.dtype)
            return torch.cat([x, pad_features], dim=1)
        return x

    def forward(self, x):
        x_pad = self.padding_feature(x)
        x_pad = x_pad.permute(0, 2, 3, 1).contiguous()
        batch_size, height, width, c_pad = x_pad.shape
        x_seq = x_pad.view(batch_size * height * width, self.token_num, self.group_channel_num)
        x_update = self.mamba(x_seq)
        forget = self.forget_gate(x_seq, x_update)
        x_update = x_update * (1.0 - forget)
        x_recon = x_update.view(batch_size, height, width, c_pad)
        x_recon = x_recon.permute(0, 3, 1, 2).contiguous()
        x_proj = self.proj(x_recon)
        x_proj = x_proj[:, :x.shape[1], :, :]
        if self.use_residual:
            return x + x_proj
        return x_proj


class SpaMamba(nn.Module):
    def __init__(self, channels, use_residual=True, group_num=4, use_proj=True):
        super(SpaMamba, self).__init__()
        self.use_residual = use_residual
        self.use_proj = use_proj
        self.mamba = Mamba(
            d_model=channels,
            d_state=16,
            d_conv=4,
            expand=2,
        )
        self.forget_gate = TemporalForgetGate(channels)
        if self.use_proj:
            self.proj = nn.Sequential(
                nn.GroupNorm(group_num, channels),
                nn.SiLU()
            )

    def forward(self, x):
        x_re = x.permute(0, 2, 3, 1).contiguous()
        batch_size, height, width, channels = x_re.shape
        x_seq = x_re.view(batch_size, -1, channels)
        x_update = self.mamba(x_seq)
        forget = self.forget_gate(x_seq, x_update)
        x_update = x_update * (1.0 - forget)
        x_recon = x_update.view(batch_size, height, width, channels)
        x_recon = x_recon.permute(0, 3, 1, 2).contiguous()
        if self.use_proj:
            x_recon = self.proj(x_recon)
        if self.use_residual:
            return x_recon + x
        return x_recon


class BothMamba(nn.Module):
    def __init__(self, channels, token_num, use_residual, group_num=4, use_att=True):
        super(BothMamba, self).__init__()
        self.use_att = use_att
        self.use_residual = use_residual
        if self.use_att:
            self.weights = nn.Parameter(torch.ones(2) / 2)
            self.softmax = nn.Softmax(dim=0)

        self.spa_mamba = SpaMamba(channels, use_residual=False, group_num=group_num)
        self.spe_mamba = SpeMamba(channels, token_num=token_num, use_residual=False, group_num=group_num)
        self.fusion_gate = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid(),
        )

    def forward(self, x):
        spa_x = self.spa_mamba(x)
        spe_x = self.spe_mamba(x)
        if self.use_att:
            weights = self.softmax(self.weights)
            fusion_x = spa_x * weights[0] + spe_x * weights[1]
        else:
            fusion_x = spa_x + spe_x
        gate = self.fusion_gate(torch.cat([x, fusion_x, torch.abs(fusion_x - x)], dim=1))
        fusion_x = gate * x + (1.0 - gate) * fusion_x
        if self.use_residual:
            return fusion_x
        return fusion_x - x


class PS_Mamba(nn.Module):
    def __init__(self, in_channels=128, hidden_dim=64, num_classes=10, use_residual=True,
                 mamba_type='both', token_num=4, group_num=4, use_att=True):
        super(PS_Mamba, self).__init__()
        self.mamba_type = mamba_type

        self.patch_embedding = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=hidden_dim, kernel_size=1, stride=1, padding=0),
            nn.GroupNorm(group_num, hidden_dim),
            nn.SiLU()
        )
        if mamba_type == 'spa':
            self.mamba = nn.Sequential(
                SpaMamba(hidden_dim, use_residual=use_residual, group_num=group_num),
                nn.AvgPool2d(kernel_size=2, stride=2, padding=0),
                SpaMamba(hidden_dim, use_residual=use_residual, group_num=group_num),
                nn.AvgPool2d(kernel_size=2, stride=2, padding=0),
                SpaMamba(hidden_dim, use_residual=use_residual, group_num=group_num),
            )
        elif mamba_type == 'spe':
            self.mamba = nn.Sequential(
                SpeMamba(hidden_dim, token_num=token_num, use_residual=use_residual, group_num=group_num),
                nn.AvgPool2d(kernel_size=2, stride=2, padding=0),
                SpeMamba(hidden_dim, token_num=token_num, use_residual=use_residual, group_num=group_num),
                nn.AvgPool2d(kernel_size=2, stride=2, padding=0),
                SpeMamba(hidden_dim, token_num=token_num, use_residual=use_residual, group_num=group_num)
            )
        else:
            self.mamba = nn.Sequential(
                BothMamba(channels=hidden_dim, token_num=token_num, use_residual=use_residual,
                          group_num=group_num, use_att=use_att),
                nn.AvgPool2d(kernel_size=2, stride=2, padding=0),
                BothMamba(channels=hidden_dim, token_num=token_num, use_residual=use_residual,
                          group_num=group_num, use_att=use_att),
                nn.AvgPool2d(kernel_size=2, stride=2, padding=0),
                BothMamba(channels=hidden_dim, token_num=token_num, use_residual=use_residual,
                          group_num=group_num, use_att=use_att),
            )

        self.cls_head = nn.Sequential(
            nn.Conv2d(in_channels=hidden_dim, out_channels=128, kernel_size=1, stride=1, padding=0),
            nn.GroupNorm(group_num, 128),
            nn.SiLU(),
            nn.Conv2d(in_channels=128, out_channels=num_classes, kernel_size=1, stride=1, padding=0)
        )

    def forward(self, x):
        x = self.patch_embedding(x)
        x = self.mamba(x)
        logits = self.cls_head(x)
        return logits
