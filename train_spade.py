# train.py
# coding: utf-8

import os
import argparse
import glob
import time
import math
import numpy as np
np.float = float
np.int = int
import cv2
import torch
from torch import nn, optim

from spade_model import Discriminator_I, Discriminator_V, Generator_I_SPADE as Generator_I, GRU

# ----------------------------------------
# ARGPARSE
# ----------------------------------------
parser = argparse.ArgumentParser(description='Start training MoCoGAN with 256×256 frames, T=20')
parser.add_argument('--cuda', type=int, default=1,
                    help='set -1 when you use cpu')
parser.add_argument('--ngpu', type=int, default=1,
                    help='number of GPUs to use')
parser.add_argument('--batch-size', type=int, default=16,
                    help='batch size (default: 16)')
parser.add_argument('--niter', type=int, default=120000,
                    help='number of iterations (default: 120000)')
parser.add_argument('--pre-train', type=int, default=-1,
                    help='set 1 to load pre-trained models')
args = parser.parse_args()

use_cuda = (args.cuda >= 0) and torch.cuda.is_available()
device = torch.device(f"cuda:{args.cuda}" if use_cuda else "cpu")
ngpu = args.ngpu
batch_size = args.batch_size
n_iter = args.niter
pre_train = (args.pre_train == 1)

torch.manual_seed(0)
np.random.seed(0)

if args.cuda >= 0 and torch.cuda.is_available() and args.cuda < torch.cuda.device_count():
    torch.cuda.set_device(args.cuda)
    device = torch.device(f"cuda:{args.cuda}")
else:
    device = torch.device("cpu")

img_size = 256
T = 20
nc = 3

# ----------------------------------------
# LOAD & PREPARE DATA using OpenCV instead of skvideo
# ----------------------------------------
def load_video_cv2(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # BGR to RGB
        frames.append(frame)
    cap.release()
    video_np = np.stack(frames, axis=0)  # (n_frames, H, W, 3)
    return video_np

current_path = os.path.dirname(__file__)
resized_path = os.path.join(current_path, 'resized_data')
files = glob.glob(resized_path + '/*')
videos = [load_video_cv2(f) for f in files]

mask_path = os.path.join(current_path, 'resized_mask')
masks = []
for f in files:
    base_name = os.path.splitext(os.path.basename(f))[0]
    mask_file = os.path.join(mask_path, base_name + '.png')
    mask_img = cv2.imread(mask_file, cv2.IMREAD_GRAYSCALE)
    mask_img = cv2.resize(mask_img, (img_size, img_size))
    mask_tensor = torch.from_numpy(mask_img).unsqueeze(0).float().div(255.0)  # (1, H, W)
    masks.append(mask_tensor)

# Convert each video into tensor (3, n_frames, 256, 256), normalized [0,1]
videos = [torch.from_numpy(v.transpose(3, 0, 1, 2)).float().div(255.0) for v in videos]

n_videos = len(videos)
print(f"Loaded {n_videos} videos from {resized_path}")
video_lengths = [v.size(1) for v in videos]

# Expand masks to have frame dimension same as videos, assuming mask applies to all frames equally
for i in range(len(masks)):
    n_frames = video_lengths[i]
    masks[i] = masks[i].unsqueeze(1).repeat(1, n_frames, 1, 1)  # (1, n_frames, H, W)

# ----------------------------------------
# Functions to trim clips from videos and masks
# ----------------------------------------
def trim(video_tensor):
    n_frames = video_tensor.size(1)
    start = np.random.randint(0, n_frames - (T + 1))
    end = start + T
    return video_tensor[:, start:end, :, :]

def trim_masks(mask_tensor):
    n_frames = mask_tensor.size(1)
    start = np.random.randint(0, n_frames - (T + 1))
    end = start + T
    return mask_tensor[:, start:end, :, :]

def random_choice():
    batch_videos = []
    batch_masks = []
    indices = []
    for _ in range(batch_size):
        idx = np.random.randint(0, n_videos)
        vid = trim(videos[idx])
        mask = trim_masks(masks[idx])
        batch_videos.append(vid)
        batch_masks.append(mask)
        indices.append(idx)
    return torch.stack(batch_videos), torch.stack(batch_masks), indices

# ----------------------------------------
# SET UP MODELS
# ----------------------------------------
ndf = 64
ngf = 64
d_E = 10
hidden_size = 100
d_C = 50
d_M = d_E
nz = d_C + d_M
criterion = nn.BCELoss()

dis_i = Discriminator_I(nc, ndf, ngpu=ngpu).to(device)
dis_v = Discriminator_V(nc, ndf, T=T, ngpu=ngpu).to(device)
gen_i = Generator_I(nc, ngf, nz).to(device)
gru = GRU(d_E, hidden_size, gpu=use_cuda).to(device)
gru.initWeight()

# ----------------------------------------
# OPTIMIZERS & CHECKPOINT SETUP
# ----------------------------------------
lr = 0.0002
betas = (0.5, 0.999)
optim_Di = optim.Adam(dis_i.parameters(), lr=lr, betas=betas)
optim_Dv = optim.Adam(dis_v.parameters(), lr=lr, betas=betas)
optim_Gi = optim.Adam(gen_i.parameters(), lr=lr, betas=betas)
optim_GRU = optim.Adam(gru.parameters(), lr=lr, betas=betas)

trained_path = os.path.join(current_path, 'trained_models')
os.makedirs(trained_path, exist_ok=True)

def checkpoint(model, optimizer, epoch):
    fname = os.path.join(trained_path, f'{model.__class__.__name__}_epoch-{epoch}')
    torch.save(model.state_dict(), fname + '.model')
    torch.save(optimizer.state_dict(), fname + '.state')

def save_video(fake_video_np, epoch):
    # fake_video_np: (T, 3, 256, 256), float [-1,1]
    fake_video_np = (fake_video_np + 1) / 2  # map to [0,1]
    out = (fake_video_np * 255).astype(np.uint8)
    out = out.transpose(0, 2, 3, 1)  # (T, H, W, 3)
    gen_dir = os.path.join(current_path, 'generated_videos')
    os.makedirs(gen_dir, exist_ok=True)
    out_path = os.path.join(gen_dir, f'fakeVideo_epoch-{epoch}.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    height, width = out.shape[1], out.shape[2]
    writer = cv2.VideoWriter(out_path, fourcc, 20, (width, height))  # 20 fps
    for i in range(out.shape[0]):
        frame = cv2.cvtColor(out[i], cv2.COLOR_RGB2BGR)
        writer.write(frame)
    writer.release()

def save_mask_video(mask_video_np, epoch):
    # mask_video_np: (T, 1, 256, 256), values in [0,1]
    mask_video_np = (mask_video_np * 255).astype(np.uint8)
    # Expand channel dimension to 3 for video writing
    mask_video_np = mask_video_np.repeat(3, axis=1)
    mask_video_np = mask_video_np.transpose(0, 2, 3, 1)  # (T, H, W, 3)
    gen_dir = os.path.join(current_path, 'generated_masks')
    os.makedirs(gen_dir, exist_ok=True)
    out_path = os.path.join(gen_dir, f'fakeMask_epoch-{epoch}.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    height, width = mask_video_np.shape[1], mask_video_np.shape[2]
    writer = cv2.VideoWriter(out_path, fourcc, 20, (width, height))
    for i in range(mask_video_np.shape[0]):
        frame = cv2.cvtColor(mask_video_np[i], cv2.COLOR_RGB2BGR)
        writer.write(frame)
    writer.release()

# ----------------------------------------
# OPTIONALLY LOAD PRE-TRAINED WEIGHTS
# ----------------------------------------
if pre_train:
    dis_i.load_state_dict(torch.load(os.path.join(trained_path, 'Discriminator_I.model')))
    dis_v.load_state_dict(torch.load(os.path.join(trained_path, 'Discriminator_V.model')))
    gen_i.load_state_dict(torch.load(os.path.join(trained_path, 'Generator_I.model')))
    gru.load_state_dict(torch.load(os.path.join(trained_path, 'GRU.model')))
    optim_Di.load_state_dict(torch.load(os.path.join(trained_path, 'Discriminator_I.state')))
    optim_Dv.load_state_dict(torch.load(os.path.join(trained_path, 'Discriminator_V.state')))
    optim_Gi.load_state_dict(torch.load(os.path.join(trained_path, 'Generator_I.state')))
    optim_GRU.load_state_dict(torch.load(os.path.join(trained_path, 'GRU.state')))

# ----------------------------------------
# HELPER for BCE loss + backward (image-level)
# ----------------------------------------
def bp_i(inputs, masks, label_value, retain_graph=False):
    # inputs: (B, C, H, W), masks: (B,1,H,W)
    labels = torch.full((inputs.size(0),), label_value, device=device)
    outputs = dis_i(inputs, masks)    # pass mask to SPADE Discriminator_I
    loss = criterion(outputs, labels)
    loss.backward(retain_graph=retain_graph)
    return loss.item(), outputs.mean().item()

# ----------------------------------------
# HELPER for BCE loss + backward (video-level)
# ----------------------------------------
def bp_v(inputs, masks, label_value, retain_graph=False):
    # inputs: (B, C, T, H, W), masks: (B,1,T,H,W)
    labels = torch.full((inputs.size(0),), label_value, device=device)
    outputs = dis_v(inputs, masks)
    loss = criterion(outputs, labels)
    loss.backward(retain_graph=retain_graph)
    return loss.item(), outputs.mean().item()

# ----------------------------------------
# GENERATE Z for fake videos
# ----------------------------------------
def gen_z(n_frames):
    z_C = torch.randn(batch_size, d_C, device=device)
    z_C = z_C.unsqueeze(1).repeat(1, n_frames, 1)
    eps = torch.randn(batch_size, d_E, device=device)

    z_M = gru(eps, n_frames).transpose(1, 0)
    z_all = torch.cat((z_M, z_C), dim=2)
    return z_all.view(batch_size, n_frames, nz, 1, 1)

# ----------------------------------------
# TRAINING LOOP
# ----------------------------------------
print(f"Starting training on device {device}, T={T}, img_size={img_size}…")
start_time = time.time()

for epoch in range(1, n_iter + 1):
    # Initialize generator losses to default values
    err_Gv, err_Gi = 0.0, 0.0

    real_videos, real_masks, video_indices = random_choice()
    real_videos = real_videos.to(device)
    real_masks = real_masks.to(device)
    real_videos = real_videos * 2 - 1       # scale [0,1]→[-1,1] for tanh output

    idx = np.random.randint(0, T)
    real_img = real_videos[:, :, idx, :, :]
    real_mask_img = real_masks[:, :, idx, :, :]

    Z = gen_z(T)                            # fix to T frames
    Z = Z.contiguous().view(batch_size * T, nz, 1, 1)

    # prepare masks for generator: (B*T,1,H,W)
    mask_frames = real_masks.permute(0,2,1,3,4)\
                   .contiguous().view(batch_size*T, 1, img_size, img_size)

    fake_frames = gen_i(Z, mask_frames)
    fake_videos = fake_frames.view(batch_size, T, nc, img_size, img_size)
    fake_videos = fake_videos.permute(0, 2, 1, 3, 4)

    idx_f = np.random.randint(0, T)
    fake_img = fake_videos[:, :, idx_f, :, :]
    fake_mask_img = real_masks[:, :, idx_f, :, :]

    dis_v.zero_grad()
    err_Dv_real, Dv_real_mean = bp_v(real_videos, real_masks, 0.9)
    err_Dv_fake, Dv_fake_mean = bp_v(fake_videos.detach(), real_masks, 0.0)
    optim_Dv.step()

    dis_i.zero_grad()
    err_Di_real, Di_real_mean = bp_i(real_img, real_mask_img, 0.9)
    err_Di_fake, Di_fake_mean = bp_i(fake_img.detach(), fake_mask_img, 0.0)
    optim_Di.step()

    gen_i.zero_grad()
    gru.zero_grad()
    err_Gv, _ = bp_v(fake_videos, real_masks, 0.9, retain_graph=True)
    err_Gi, _ = bp_i(fake_img, fake_mask_img, 0.9)
    optim_Gi.step()
    optim_GRU.step()

    if epoch % 100 == 0:
        elapsed = time.time() - start_time
        hrs = int(elapsed // 3600)
        mins = int((elapsed % 3600) // 60)
        secs = int(elapsed % 60)
        print(f"[{epoch}/{n_iter}] ({hrs}h {mins}m {secs}s) "
              f"Loss_Di: {err_Di_real+err_Di_fake:.4f} "
              f"Loss_Dv: {err_Dv_real+err_Dv_fake:.4f} "
              f"Loss_Gi: {err_Gi:.4f} "
              f"Loss_Gv: {err_Gv:.4f} "
              f"Di_real_mean {Di_real_mean:.4f} "
              f"Di_fake_mean {Di_fake_mean:.4f} "
              f"Dv_real_mean {Dv_real_mean:.4f} "
              f"Dv_fake_mean {Dv_fake_mean:.4f}")

    if epoch % 1000 == 0:
        sample_video = fake_videos[0].detach().cpu().numpy()
        sample_video = sample_video.transpose(1, 0, 2, 3)
        save_video(sample_video, epoch)
        # Also save the corresponding mask video for the first sample in the batch
        sample_mask = real_masks[0].detach().cpu().numpy()  # shape: (1, T, H, W)
        sample_mask = sample_mask.squeeze(0)               # now (T, H, W)
        sample_mask = sample_mask[:, None, :, :]            # reshape back to (T, 1, H, W)
        save_mask_video(sample_mask, epoch)

    if epoch % 10000 == 0:
        checkpoint(dis_i, optim_Di, epoch)
        checkpoint(dis_v, optim_Dv, epoch)
        checkpoint(gen_i, optim_Gi, epoch)
        checkpoint(gru,   optim_GRU, epoch)
