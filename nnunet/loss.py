# Copyright (c) 2021-2022, NVIDIA CORPORATION. All rights reserved.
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

import torch.nn as nn
from monai.losses import DiceCELoss, DiceFocalLoss, DiceLoss, FocalLoss


class Loss(nn.Module):
    def __init__(self, focal):
        super(Loss, self).__init__()
        if focal:
            self.loss_fn = DiceFocalLoss(
                include_background=False, softmax=True, to_onehot_y=True, batch=True, gamma=2.0
            )
        else:
            self.loss_fn = DiceCELoss(include_background=False, softmax=True, to_onehot_y=True, batch=True)

    def forward(self, y_pred, y_true):
        return self.loss_fn(y_pred, y_true)


class LossBraTS(nn.Module):
    def __init__(self, focal):
        super(LossBraTS, self).__init__()
        self.dice = DiceLoss(sigmoid=True, batch=True)
        self.ce = FocalLoss(gamma=2.0, to_onehot_y=False) if focal else nn.BCEWithLogitsLoss()

    def _loss(self, p, y):
        return self.dice(p, y) + self.ce(p, y.float())

    def forward(self, p, y):
        y_wt, y_tc, y_et,y_net,y_cc,y_ed = y > 0, ((y == 1) + (y == 2)+ (y == 3)) > 0, y == 1,y == 2, y == 3, y==4
        p_wt, p_tc, p_et, p_net,p_cc,p_ed = p[:, 0].unsqueeze(1), p[:, 1].unsqueeze(1), p[:, 2].unsqueeze(1),p[:, 3].unsqueeze(1), p[:, 4].unsqueeze(1), p[:, 5].unsqueeze(1)
        l_wt, l_tc, l_et,l_net,l_cc,l_ed = self._loss(p_wt, y_wt),self._loss(p_tc, y_tc), self._loss(p_et, y_et),self._loss(p_net, y_net), self._loss(p_cc, y_cc), self._loss(p_ed, y_ed)
        return l_wt+l_tc+l_et+l_net+l_cc+l_ed


class LossBAM_UQ(nn.Module):
    """
    Uncertainty-based loss function for BAM-UQ model
    Combines Dice loss, aleatoric uncertainty, and epistemic uncertainty
    """
    def __init__(self, focal=False, lambda_aleatoric=0.1, lambda_epistemic=0.1):
        super(LossBAM_UQ, self).__init__()
        self.dice = DiceLoss(sigmoid=True, batch=True)
        self.ce = FocalLoss(gamma=2.0, to_onehot_y=False) if focal else nn.BCEWithLogitsLoss()
        self.lambda_aleatoric = lambda_aleatoric
        self.lambda_epistemic = lambda_epistemic
        self.eps = 1e-8
    
    def _dice_loss(self, p, y):
        """Compute Dice loss for a single class"""
        return self.dice(p, y) + self.ce(p, y.float())
    
    def _aleatoric_loss(self, p_mean, p_var, y):
        """
        Aleatoric uncertainty loss: L_aleatoric = sum((y - p_mean)^2 / (2*sigma^2) + 0.5*log(sigma^2))
        Args:
            p_mean: Mean prediction (B, 6, H, W, D)
            p_var: Aleatoric variance (B, 6, H, W, D)
            y: Ground truth (B, 1, H, W, D)
        """
        # Convert y to one-hot for each class
        y_wt = (y > 0).float()
        y_tc = ((y == 1) + (y == 2) + (y == 3) > 0).float()
        y_et = (y == 1).float()
        y_net = (y == 2).float()
        y_cc = (y == 3).float()
        y_ed = (y == 4).float()
        
        y_classes = [y_wt, y_tc, y_et, y_net, y_cc, y_ed]
        
        total_loss = 0.0
        N = y.numel()
        
        for i, y_class in enumerate(y_classes):
            p_mean_class = torch.sigmoid(p_mean[:, i:i+1])
            p_var_class = p_var[:, i:i+1] + self.eps
            
            # Aleatoric loss: (y - p_mean)^2 / (2*sigma^2) + 0.5*log(sigma^2)
            diff_sq = (y_class - p_mean_class) ** 2
            loss = diff_sq / (2 * p_var_class) + 0.5 * torch.log(p_var_class)
            total_loss += loss.mean()
        
        return total_loss / 6.0  # Average over classes
    
    def _epistemic_loss(self, mc_predictions):
        """
        Epistemic uncertainty loss: L_epistemic = mean((p_i - p_mean)^2)
        Args:
            mc_predictions: Monte Carlo predictions (N, B, 6, H, W, D)
        """
        # Compute mean over MC samples
        p_mean = mc_predictions.mean(dim=0)  # (B, 6, H, W, D)
        
        # Compute variance: mean((p_i - p_mean)^2)
        variance = ((mc_predictions - p_mean.unsqueeze(0)) ** 2).mean(dim=0)
        
        # Return mean variance as loss
        return variance.mean()
    
    def forward(self, p_mean, y, p_var=None, mc_predictions=None):
        """
        Args:
            p_mean: Mean prediction (B, 6, H, W, D)
            y: Ground truth (B, 1, H, W, D)
            p_var: Aleatoric variance (B, 6, H, W, D) - optional
            mc_predictions: Monte Carlo predictions (N, B, 6, H, W, D) - optional
        Returns:
            total_loss: Combined loss
        """
        # Dice loss (standard BraTS loss)
        y_wt, y_tc, y_et, y_net, y_cc, y_ed = (
            y > 0, ((y == 1) + (y == 2) + (y == 3)) > 0, 
            y == 1, y == 2, y == 3, y == 4
        )
        p_wt = p_mean[:, 0].unsqueeze(1)
        p_tc = p_mean[:, 1].unsqueeze(1)
        p_et = p_mean[:, 2].unsqueeze(1)
        p_net = p_mean[:, 3].unsqueeze(1)
        p_cc = p_mean[:, 4].unsqueeze(1)
        p_ed = p_mean[:, 5].unsqueeze(1)
        
        l_dice = (
            self._dice_loss(p_wt, y_wt) + self._dice_loss(p_tc, y_tc) +
            self._dice_loss(p_et, y_et) + self._dice_loss(p_net, y_net) +
            self._dice_loss(p_cc, y_cc) + self._dice_loss(p_ed, y_ed)
        )
        
        total_loss = l_dice
        
        # Add aleatoric uncertainty loss if provided
        if p_var is not None:
            l_aleatoric = self._aleatoric_loss(p_mean, p_var, y)
            total_loss = total_loss + self.lambda_aleatoric * l_aleatoric
        
        # Add epistemic uncertainty loss if provided
        if mc_predictions is not None:
            l_epistemic = self._epistemic_loss(mc_predictions)
            total_loss = total_loss + self.lambda_epistemic * l_epistemic
        
        return total_loss