# models.py
# coding: utf-8

import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F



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
            nn.Conv2d(nc + 1, ndf, 4, 2, 1, bias=False),  # +1 for mask
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 8, 1, 6, 1, 0, bias=False),
            nn.Sigmoid()
        )

    def forward(self, img, mask):
        x = torch.cat([img, mask], dim=1)  # shape: (B, nc+1, H, W)
        if x.is_cuda and self.ngpu > 1:
            output = nn.parallel.data_parallel(self.main, x, range(self.ngpu))
        else:
            output = self.main(x)
        return output.view(output.size(0), -1).mean(dim=1)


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
            nn.Conv3d(nc + 1, ndf, 4, 2, 1, bias=False),  # +1 for mask
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm3d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm3d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm3d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            Flatten(),
            nn.Linear(int((ndf * 8) * (self.T // 16) * 16 * 16), 1),
            nn.Sigmoid()
        )

    def forward(self, video, mask_seq):
        x = torch.cat([video, mask_seq], dim=1)  # shape: (B, nc+1, T, H, W)
        if x.is_cuda and self.ngpu > 1:
            output = nn.parallel.data_parallel(self.main, x, range(self.ngpu))
        else:
            output = self.main(x)
        return output.view(-1)



# --------------------------------------------
# Generator_I: input noise → output (nc) x 256 x 256
# (Originally produced 96×96; now must produce 256×256.)
# We add two more ConvTranspose2d layers so that:
#   1)  nz →  8×8  
#   2)  8×8 → 16×16 → 32×32 → 64×64 → 128×128 → 256×256
# The original architecture scaled 6→12→24→48→96; here we start with a 8×8 PC to end at 256×256.

class SPADE(nn.Module):
    def __init__(self, norm_nc, label_nc=1):  # label_nc=1 for your single mask
        super().__init__()
        self.param_free_norm = nn.BatchNorm2d(norm_nc, affine=False)
        
        # The SPADE modulation layers take the mask input (1 channel) and produce scale and bias
        nhidden = 128
        self.mlp_shared = nn.Sequential(
            nn.Conv2d(label_nc, nhidden, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.mlp_gamma = nn.Conv2d(nhidden, norm_nc, kernel_size=3, padding=1)
        self.mlp_beta = nn.Conv2d(nhidden, norm_nc, kernel_size=3, padding=1)

    def forward(self, x, segmap):
        normalized = self.param_free_norm(x)
        segmap = nn.functional.interpolate(segmap, size=x.size()[2:], mode='nearest')
        
        # Pass your single-channel segmap through mlp
        actv = self.mlp_shared(segmap)
        gamma = self.mlp_gamma(actv)
        beta = self.mlp_beta(actv)
        
        out =normalized * (1 + gamma) + beta
        return out

# --------------------------------------------
class Generator_I_SPADE(nn.Module):
    def __init__(self, nc=3, ngf=64, nz=60, label_nc=1):
        super().__init__()
        # replace conv+SPADE with upsample+SPADEResBlock
        self.fc    = nn.ConvTranspose2d(nz, ngf*16, 8, 1, 0, bias=False)
        self.res1  = SPADEResBlock(ngf*16, ngf*16, label_nc)
        self.up2   = nn.Upsample(scale_factor=2)
        self.res2  = SPADEResBlock(ngf*16, ngf*8,  label_nc)
        self.up3   = nn.Upsample(scale_factor=2)
        self.res3  = SPADEResBlock(ngf*8,  ngf*4,  label_nc)
        self.up4   = nn.Upsample(scale_factor=2)
        self.res4  = SPADEResBlock(ngf*4,  ngf*2,  label_nc)
        self.up5   = nn.Upsample(scale_factor=2)
        self.res5  = SPADEResBlock(ngf*2,  ngf,    label_nc)
        self.up6   = nn.Upsample(scale_factor=2)
        self.conv_out = nn.Conv2d(ngf, nc, 3, padding=1)
        self.tanh     = nn.Tanh()

    def forward(self, z, segmap):
        x = self.fc(z)
        x = self.res1(x, segmap)
        x = self.up2(x)
        x = self.res2(x, segmap)
        x = self.up3(x)
        x = self.res3(x, segmap)
        x = self.up4(x)
        x = self.res4(x, segmap)
        x = self.up5(x)
        x = self.res5(x, segmap)
        x = self.up6(x)
        x = x.contiguous()  # Ensure tensor is contiguous before conv_out
        x = self.conv_out(x)
        return self.tanh(x)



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
        self.bn = nn.LayerNorm(input_size)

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

    def initWeight(self):
        for name, param in self.named_parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)
            else:
                # bias or 1-D vector
                nn.init.zeros_(param)


class Flatten(nn.Module):
    def forward(self, input):
        return input.view(input.size(0), -1)


class SPADEResBlock(nn.Module):
    def __init__(self, fin, fout, label_nc, hidden_nc=None):
        super().__init__()
        hidden_nc = hidden_nc or min(fin, fout)
        self.learned_shortcut = (fin != fout)
        if self.learned_shortcut:
            self.conv_s = nn.Conv2d(fin, fout, 1, bias=False)
        # two SPADE→ReLU→Conv sequences
        self.spade1 = SPADE(fin,       label_nc)
        self.conv1  = nn.Conv2d(fin,   hidden_nc, kernel_size=3, padding=1, bias=False)
        self.spade2 = SPADE(hidden_nc, label_nc)
        self.conv2  = nn.Conv2d(hidden_nc, fout,     kernel_size=3, padding=1, bias=False)
        self.relu   = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x, segmap):
        x_s = self.conv_s(x) if self.learned_shortcut else x
        dx  = self.spade1(x, segmap)
        dx  = self.relu(dx)
        dx  = self.conv1(dx)
        dx  = self.spade2(dx, segmap)
        dx  = self.relu(dx)
        dx  = self.conv2(dx)
        return x_s + dx
