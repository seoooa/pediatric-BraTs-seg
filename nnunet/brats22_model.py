# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import torch
import torch.nn as nn
from torchsummary import summary
from monai.networks.utils import one_hot
import matplotlib.pyplot as plt
import torch.nn.functional as F

normalizations = {
    "instancenorm3d": nn.InstanceNorm3d,
    "instancenorm2d": nn.InstanceNorm2d,
    "batchnorm3d": nn.BatchNorm3d,
    "batchnorm2d": nn.BatchNorm2d,
}

convolutions = {
    "Conv2d": nn.Conv2d,
    "Conv3d": nn.Conv3d,
    "ConvTranspose2d": nn.ConvTranspose2d,
    "ConvTranspose3d": nn.ConvTranspose3d,
}


def get_norm(name, out_channels, groups=32):
    if "groupnorm" in name:
        return nn.GroupNorm(groups, out_channels, affine=True)
    return normalizations[name](out_channels, affine=True)


def get_conv(in_channels, out_channels, kernel_size, stride, dim=3, bias=False):
    conv = convolutions[f"Conv{dim}d"]
    padding = get_padding(kernel_size, stride)
    return conv(in_channels, out_channels, kernel_size, stride, padding, bias=bias)


def get_transp_conv(in_channels, out_channels, kernel_size, stride, dim):
    conv = convolutions[f"ConvTranspose{dim}d"]
    padding = get_padding(kernel_size, stride)
    output_padding = get_output_padding(kernel_size, stride, padding)
    return conv(in_channels, out_channels, kernel_size, stride, padding, output_padding, bias=True)


def get_padding(kernel_size, stride):
    kernel_size_np = np.atleast_1d(kernel_size)
    stride_np = np.atleast_1d(stride)
    padding_np = (kernel_size_np - stride_np + 1) / 2
    padding = tuple(int(p) for p in padding_np)
    return padding if len(padding) > 1 else padding[0]


def get_output_padding(kernel_size, stride, padding):
    kernel_size_np = np.atleast_1d(kernel_size)
    stride_np = np.atleast_1d(stride)
    padding_np = np.atleast_1d(padding)
    out_padding_np = 2 * padding_np + stride_np - kernel_size_np
    out_padding = tuple(int(p) for p in out_padding_np)
    return out_padding if len(out_padding) > 1 else out_padding[0]


class SPADE(nn.Module):
    """
    SPADE (Spatially-Adaptive Normalization) module for 3D medical imaging.
    Uses InstanceNorm3D for batch size 1 compatibility.
    """
    def __init__(self, norm_nc, label_nc):
        super(SPADE, self).__init__()
        # Use InstanceNorm3D instead of BatchNorm3D for batch size 1
        self.param_free_norm = nn.InstanceNorm3d(norm_nc, affine=True)
        
        # MLP for processing anatomical labels
        nhidden = 128
        self.mlp_shared = nn.Sequential(
            nn.Conv3d(label_nc, nhidden, kernel_size=3, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(nhidden, nhidden, kernel_size=3, padding=1),
            nn.LeakyReLU(inplace=True),
        )
        self.mlp_gamma = nn.Conv3d(nhidden, norm_nc, kernel_size=3, padding=1)
        self.mlp_beta = nn.Conv3d(nhidden, norm_nc, kernel_size=3, padding=1)

    def forward(self, x, segmap):
        # Apply parameter-free normalization first
        normalized = self.param_free_norm(x)
        
        # Interpolate segmap to match input spatial dimensions
        # Convert segmap to float32 for interpolation
        segmap = segmap.float()
        segmap = F.interpolate(segmap, size=x.size()[2:], mode='nearest')
        
        # Process segmap through MLPs to get adaptive parameters
        actv = self.mlp_shared(segmap)
        gamma = self.mlp_gamma(actv)
        beta = self.mlp_beta(actv)
        # Apply adaptive normalization: out = normalized * (1 + gamma) + beta
        out = normalized * (1 + gamma) + beta
        return out


class InputBlock(nn.Module):
    def __init__(self, in_channels, out_channels, **kwargs):
        super(InputBlock, self).__init__()
        self.conv1 = get_conv(in_channels, out_channels, 3, 1)
        self.conv2 = get_conv(out_channels, out_channels, 3, 1)
        self.norm1 = get_norm(kwargs["norm"], out_channels)
        self.norm2=  get_norm(kwargs["norm"], out_channels)
        self.relu = nn.LeakyReLU(inplace=True,negative_slope=0.01)

    def forward(self, x):
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.relu(x)
        return x


class ConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, **kwargs):
        super(ConvLayer, self).__init__()
        self.conv = get_conv(in_channels, out_channels, kernel_size, stride)
        
        # Add SPADE integration
        self.use_spade = kwargs.get("use_spade", False)
        if self.use_spade:
            # SPADE will handle normalization
            self.spade = SPADE(out_channels, kwargs.get("label_nc", 11))
        else:
            # Use regular normalization for downsampling layers
            self.norm = get_norm(kwargs["norm"], out_channels)
        
        self.relu = nn.LeakyReLU(inplace=True, negative_slope=0.01)

    def forward(self, x, segmap=None):
        x = self.conv(x)
        
        # Apply SPADE if enabled, otherwise use regular normalization
        if self.use_spade and segmap is not None:
            x = self.spade(x, segmap)
        elif not self.use_spade:
            x = self.norm(x)
        
        x = self.relu(x)
        return x


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, **kwargs):
        super(ConvBlock, self).__init__()
        # Enable SPADE only when explicitly requested (for upsampling blocks)
        self.use_spade = kwargs.get("use_spade", False)
        if self.use_spade:
            kwargs["label_nc"] = 11  # 11 anatomical channels
            self.conv1 = ConvLayer(in_channels, out_channels, kernel_size, stride, **kwargs)
            self.conv2 = ConvLayer(out_channels, out_channels, kernel_size, 1, **kwargs)
        else:
            # Regular ConvLayers without SPADE for downsampling
            self.conv1 = ConvLayer(in_channels, out_channels, kernel_size, stride, **kwargs)
            self.conv2 = ConvLayer(out_channels, out_channels, kernel_size, 1, **kwargs)

    def forward(self, x, segmap=None):
        x = self.conv1(x, segmap)
        x = self.conv2(x, segmap)
        return x


class UpsampleBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, **kwargs):
        super(UpsampleBlock, self).__init__()
        self.transpose=get_transp_conv(in_channels,out_channels,3,2,3)
        # Enable SPADE in ConvBlock for upsampling
        kwargs["use_spade"] = True
        self.conv_block = ConvBlock(out_channels*2, out_channels, kernel_size, 1, **kwargs)

    def forward(self, x, x_skip, segmap=None):
        x = self.transpose(x)
        x = torch.cat((x, x_skip), dim=1)
        x = self.conv_block(x, segmap)
        return x


class OutputBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dim):
        super(OutputBlock, self).__init__()
        self.conv = get_conv(in_channels, out_channels, kernel_size=1, stride=1, dim=dim, bias=True)

    def forward(self, input_data):
        return self.conv(input_data)


class UNet3D(nn.Module):
    def __init__(
        self,
        kernels,
        strides,
        use_gaussian_smoothing: bool = True,  # New flag for optional Gaussian smoothing
    ):
        super(UNet3D, self).__init__()
        self.dim = 3
        self.n_class = 6
        self.deep_supervision = True
        self.norm = "instancenorm3d"
        self.filters = [64, 96, 128, 192, 256, 384, 512][: len(strides)]
        
        # SPADE configuration
        self.anatomical_labels = [0, 2, 3, 7, 8, 16, 24, 41, 42, 46, 47]
        self.num_anatomical_classes = len(self.anatomical_labels)
        
        # Optional Gaussian smoothing for anatomical channels
        self.use_gaussian_smoothing = use_gaussian_smoothing
        if self.use_gaussian_smoothing:
            # Create efficient 1D Gaussian kernel with sigma=5
            kernel_size = self._create_gaussian_kernel3d(sigma=5.0)
            print(f"   ✅ Efficient Gaussian kernel created: {kernel_size}x1x1 (separable)")

        down_block = ConvBlock
        # InputBlock now takes 5 channels (MRI sequences + brain mask)
        self.input_block = InputBlock(5, self.filters[0], norm=self.norm)
        self.downsamples = self.get_module_list(
            conv_block=down_block,
            in_channels=self.filters[:-1],
            out_channels=self.filters[1:],
            kernels=kernels[1:-1],
            strides=strides[1:-1],
        )
        self.bottleneck = self.get_conv_block(
            conv_block=down_block,
            in_channels=self.filters[-2],
            out_channels=self.filters[-1],
            kernel_size=kernels[-1],
            stride=strides[-1],
        )
        self.upsamples = self.get_module_list(
            conv_block=UpsampleBlock,
            in_channels=self.filters[1:][::-1],
            out_channels=self.filters[:-1][::-1],
            kernels=kernels[1:][::-1],
            strides=strides[1:][::-1],
        )
        self.output_block = self.get_output_block(decoder_level=0)
        self.deep_supervision_heads = self.get_deep_supervision_heads()
        self.apply(self.initialize_weights)

    def _create_gaussian_kernel3d(self, sigma: float = 5.0) -> None:
        """Create efficient 1D Gaussian kernel for separable 3D smoothing"""
        # For sigma=1.0, we need a moderate kernel size
        # Rule of thumb: kernel_size = 2 * int(3 * sigma) + 1
        kernel_size = 2 * int(3 * sigma) + 1  # This gives us 7 for sigma=1.0
        
        # Create 1D Gaussian kernel
        x = torch.arange(-(kernel_size // 2), kernel_size // 2 + 1, dtype=torch.float32)
        kernel = torch.exp(-(x ** 2) / (2 * sigma ** 2))
        kernel = kernel / kernel.sum()  # Normalize
        
        # Store as (1, 1, kernel_size) for easy expansion
        self.gaussian_1d = kernel.unsqueeze(0).unsqueeze(0)  # (1, 1, kernel_size)
        
        print(f"   ✅ Efficient Gaussian kernel created: {kernel_size}x1x1 (separable)")
        print(f"   📏 Kernel size: {kernel_size}, Sigma: {sigma}")

    def _apply_gaussian_smoothing(self, segmap: torch.Tensor, threshold: float = 0.01) -> torch.Tensor:
        """Apply efficient Gaussian smoothing using separable kernels with thresholding to remove ghost intensities"""
        if not self.use_gaussian_smoothing:
            return segmap
        
        # Get original shape
        B, C, H, W, D = segmap.shape
        
        # Apply 1D Gaussian smoothing sequentially in each dimension
        # This is much more efficient than full 3D convolution
        # CRITICAL: We must preserve the exact axis ordering (B, C, H, W, D)
        
        # Method 1: Use 3D convolution with 1D kernels in each dimension
        # This avoids any permuting and preserves spatial relationships
        
        # Get the 1D kernel and ensure it has the right shape
        kernel_1d = self.gaussian_1d.squeeze()  # Remove extra dimensions
        
        # Create 1D kernels for each dimension with correct channel dimensions
        # Use groups=C to process each channel independently
        kernel_h = kernel_1d.unsqueeze(0).unsqueeze(0).expand(C, 1, -1)  # (C, 1, kernel_size)
        kernel_w = kernel_1d.unsqueeze(0).unsqueeze(0).expand(C, 1, -1)  # (C, 1, kernel_size) 
        kernel_d = kernel_1d.unsqueeze(0).unsqueeze(0).expand(C, 1, -1)  # (C, 1, kernel_size)
        
        # Apply smoothing in each dimension using 3D conv with proper padding
        # This preserves the exact (B, C, H, W, D) ordering
        
        # Smooth in H dimension (kernel: C x 1 x kernel_size x 1 x 1)
        kernel_h_3d = kernel_h.unsqueeze(3).unsqueeze(4)  # (C, 1, kernel_size, 1, 1)
        smoothed_h = F.conv3d(segmap, kernel_h_3d.to(segmap.device), 
                              padding=(kernel_1d.size(-1) // 2, 0, 0), groups=C)
        
        # Smooth in W dimension (kernel: C x 1 x 1 x kernel_size x 1)
        kernel_w_3d = kernel_w.unsqueeze(2).unsqueeze(4)  # (C, 1, 1, kernel_size, 1)
        smoothed_w = F.conv3d(smoothed_h, kernel_w_3d.to(segmap.device), 
                              padding=(0, kernel_1d.size(-1) // 2, 0), groups=C)
        
        # Smooth in D dimension (kernel: C x 1 x 1 x 1 x kernel_size)
        kernel_d_3d = kernel_d.unsqueeze(2).unsqueeze(3)  # (C, 1, 1, 1, kernel_size)
        smoothed_d = F.conv3d(smoothed_w, kernel_d_3d.to(segmap.device), 
                              padding=(0, 0, kernel_1d.size(-1) // 2), groups=C)
        
        # Apply thresholding to remove ghost intensities
        # This eliminates unwanted small values that shouldn't be there
        
        

        return smoothed_d

    def forward(self, input_data):
        # Separate anatomical channel (Channel 5) from other channels
        # input_data shape: (B, 6, H, W, D)
        mri_and_mask = input_data[:, :5, :, :, :]  # Channels 0-4: MRI sequences + brain mask
        anatomical_channel = input_data[:, 5:6, :, :, :]  # Channel 5: Anatomical labels
        
        # Convert anatomical channel to one-hot encoding
        # anatomical_channel shape: (B, 1, H, W, D) with values in anatomical_labels
        # We need to map the values to indices 0-10 for one-hot encoding
        anatomical_indices = torch.zeros_like(anatomical_channel, dtype=torch.long)
        for i, label in enumerate(self.anatomical_labels):
            anatomical_indices[anatomical_channel == label] = i
        
        # Convert to one-hot encoding
        # anatomical_segmap shape: (B, 11, H, W, D)
        anatomical_segmap = one_hot(anatomical_indices, num_classes=self.num_anatomical_classes)
        
        # Apply Gaussian smoothing if enabled
        if self.use_gaussian_smoothing:
            anatomical_segmap = self._apply_gaussian_smoothing(anatomical_segmap)
        # Process MRI and mask through normal UNet flow
        out = self.input_block(mri_and_mask)  # Now 5 channels input
        encoder_outputs = [out]
        for downsample in self.downsamples:
            out = downsample(out, segmap=anatomical_segmap)  # Pass segmap for consistency
            encoder_outputs.append(out)
        out = self.bottleneck(out, segmap=anatomical_segmap)  # Pass segmap for consistency
        decoder_outputs = []
        for upsample, skip in zip(self.upsamples, reversed(encoder_outputs)):
            out = upsample(out, skip, segmap=anatomical_segmap)
            decoder_outputs.append(out)
        out = self.output_block(out)
        if self.training and self.deep_supervision:
            out = [out]
            for i, decoder_out in enumerate(decoder_outputs[-3:-1][::-1]):
                # Deep supervision heads don't use SPADE but pass segmap for consistency
                out.append(self.deep_supervision_heads[i](decoder_out))
        return out

    def get_conv_block(self, conv_block, in_channels, out_channels, kernel_size, stride, drop_block=False):
        return conv_block(
            dim=self.dim,
            stride=stride,
            norm=self.norm,
            kernel_size=kernel_size,
            in_channels=in_channels,
            out_channels=out_channels,
        )

    def get_output_block(self, decoder_level):
        return OutputBlock(in_channels=self.filters[decoder_level], out_channels=self.n_class, dim=self.dim)

    def get_deep_supervision_heads(self):
        return nn.ModuleList([self.get_output_block(1), self.get_output_block(2)])

    def get_module_list(self, in_channels, out_channels, kernels, strides, conv_block):
        layers = []
        for in_channel, out_channel, kernel, stride in zip(in_channels, out_channels, kernels, strides):
            conv_layer = self.get_conv_block(conv_block, in_channel, out_channel, kernel, stride)
            layers.append(conv_layer)
        return nn.ModuleList(layers)

    def initialize_weights(self, module):
        name = module.__class__.__name__.lower()
        if name in ["conv2d", "conv3d"]:
            nn.init.kaiming_normal_(module.weight)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.constant_(module.bias, 0)


