# models.py
# coding: utf-8

import torch
import torch.nn as nn
import torch.nn.init as init


# --------------------------------------------
# Discriminator_I: input is (nc) x 256 x 256
# (Originally it was 96x96; no change to layer sizes, but now
#  it expects 256×256 input.)
# --------------------------------------------
class Discriminator_I(nn.Module):
    def __init__(self, nc=3, ndf=64, ngpu=1):
        super(Discriminator_I, self).__init__()
        self.ngpu = ngpu
        self.main = nn.Sequential(
            # input is (nc) x 256 x 256
            nn.Conv2d(nc, ndf, 4, 2, 1, bias=False),      # -> (ndf) x 128 x 128
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),  # -> (ndf*2) x 64 x 64
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),  # -> (ndf*4) x 32 x 32
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),  # -> (ndf*8) x 16 x 16
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            # Final conv: kernel 6×6 over a 16×16 feature map → 11×11 output. (Patch-style.)
            nn.Conv2d(ndf * 8, 1, 6, 1, 0, bias=False),     # -> 1 x 11 x 11
            nn.Sigmoid()
        )

    def forward(self, input):
        if input.is_cuda and self.ngpu > 1:
            output = nn.parallel.data_parallel(self.main, input, range(self.ngpu))
        else:
            output = self.main(input)
        # Flatten so that each patch score becomes a separate output scalar
        return output.view(output.size(0), -1).mean(dim=1)  # average across the 11×11 patches


# --------------------------------------------
# Discriminator_V: input is (nc) x T x 256 x 256
# (Originally T=16, 96×96. Now T=20, 256×256.)
# --------------------------------------------
class Discriminator_V(nn.Module):
    def __init__(self, nc=3, ndf=64, T=20, ngpu=1):
        super(Discriminator_V, self).__init__()
        self.ngpu = ngpu
        self.T = T
        self.main = nn.Sequential(
            # input is (nc) x T x 256 x 256
            nn.Conv3d(nc, ndf, 4, 2, 1, bias=False),      # -> (ndf) x (T/2) x 128 x 128
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(ndf, ndf * 2, 4, 2, 1, bias=False),  # -> (ndf*2) x (T/4) x 64 x 64
            nn.BatchNorm3d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),  # -> (ndf*4) x (T/8) x 32 x 32
            nn.BatchNorm3d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),  # -> (ndf*8) x (T/16) x 16 x 16
            nn.BatchNorm3d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            # Flatten and linear to a single scalar
            Flatten(),
            nn.Linear(int((ndf * 8) * (self.T // 16) * 16 * 16), 1),
            nn.Sigmoid()
        )

    def forward(self, input):
        # input shape: (batch_size, nc, T, 256, 256)
        if input.is_cuda and self.ngpu > 1:
            output = nn.parallel.data_parallel(self.main, input, range(self.ngpu))
        else:
            output = self.main(input)
        return output.view(-1)


# --------------------------------------------
# Generator_I: input noise → output (nc) x 256 x 256
# (Originally produced 96×96; now must produce 256×256.)
# We add two more ConvTranspose2d layers so that:
#   1)  nz →  8×8  
#   2)  8×8 → 16×16 → 32×32 → 64×64 → 128×128 → 256×256
# The original architecture scaled 6→12→24→48→96; here we start with a 8×8 PC to end at 256×256.
# --------------------------------------------
class Generator_I(nn.Module):
    def __init__(self, nc=3, ngf=64, nz=60, ngpu=1):
        super(Generator_I, self).__init__()
        self.ngpu = ngpu
        self.main = nn.Sequential(
            # input is Z (nz) → we want 8×8 first
            nn.ConvTranspose2d(nz, ngf * 16, 8, 1, 0, bias=False),  # → (ngf*16) x 8 x 8
            nn.BatchNorm2d(ngf * 16),
            nn.ReLU(True),

            # now upscale 8→16
            nn.ConvTranspose2d(ngf * 16, ngf * 8, 4, 2, 1, bias=False),  # → (ngf*8) x 16 x 16
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),

            # 16→32
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),   # → (ngf*4) x 32 x 32
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),

            # 32→64
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),   # → (ngf*2) x 64 x 64
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),

            # 64→128
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),       # → (ngf) x 128 x 128
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),

            # 128→256
            nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),           # → (nc) x 256 x 256
            nn.Tanh()
        )

    def forward(self, input):
        # input shape: (batch_size * T, nz, 1, 1)
        if input.is_cuda and self.ngpu > 1:
            output = nn.parallel.data_parallel(self.main, input, range(self.ngpu))
        else:
            output = self.main(input)
        return output


# --------------------------------------------
# Simple GRUCell-based motion network (no Variables).
# Same as before, but drop all Variable usage.
# --------------------------------------------
class GRU(nn.Module):
    def __init__(self, input_size, hidden_size, dropout=0, gpu=True):
        super(GRU, self).__init__()
        self._gpu = gpu
        self.hidden_size = hidden_size

        self.gru = nn.GRUCell(input_size, hidden_size)
        self.drop = nn.Dropout(p=dropout)
        self.linear = nn.Linear(hidden_size, input_size)
        self.bn = nn.BatchNorm1d(input_size, affine=False)

    def forward(self, inputs, n_frames):
        # inputs: (batch_size, input_size)
        # outputs: sequence of length n_frames, each (batch_size, input_size)
        outputs = []
        if self._gpu:
            h_t = torch.zeros(inputs.size(0), self.hidden_size, device=inputs.device)
        else:
            h_t = torch.zeros(inputs.size(0), self.hidden_size)

        for _ in range(n_frames):
            h_t = self.gru(inputs, h_t)
            x_t = self.linear(h_t)
            x_t = self.bn(x_t)
            outputs.append(x_t)
            inputs = x_t

        # Stack → (n_frames, batch_size, input_size)
        return torch.stack(outputs, dim=0)

    def initWeight(self, init_forget_bias=1):
        for name, param in self.named_parameters():
            if 'weight' in name:
                init.xavier_uniform_(param)
            elif 'bias' in name and 'gru.bias_ih' in name:
                # PyTorch now uses single bias for GRU; splitting into three gates
                b = param.data
                # bias is (3*hidden_size,), we set the forget gate bias to init_forget_bias
                hidden_size = self.hidden_size
                # i→r, i→z, i→n
                b[hidden_size:2 * hidden_size].fill_(init_forget_bias)
            elif 'bias' in name and 'gru.bias_hh' in name:
                b = param.data
                hidden_size = self.hidden_size
                b[hidden_size:2 * hidden_size].fill_(init_forget_bias)

            else:
                # already initialized or not learnable
                pass


class Flatten(nn.Module):
    def forward(self, input):
        return input.view(input.size(0), -1)
