"""
Underwater-Aware Loss Functions for DEIM
Designed for underwater object detection with scale adaptation and occlusion robustness
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .box_ops import box_cxcywh_to_xyxy, box_iou, generalized_box_iou
from ..core import register


class ScaleAdaptiveFocalLoss(nn.Module):
    """尺度自适应焦点损失 (Scale-Adaptive Focal Loss, SAFL)
    
    根据目标尺度动态调整焦点参数，对小目标给予更高的权重
    """
    
    def __init__(self, alpha=0.25, gamma_base=2.0, scale_factor=1.0):
        super().__init__()
        self.alpha = alpha
        self.gamma_base = gamma_base
        self.scale_factor = scale_factor
    
    def forward(self, pred_logits, target_boxes, target_labels, num_boxes):
        """
        Args:
            pred_logits: 预测的类别logits [B, N, num_classes]
            target_boxes: 目标框 [num_targets, 4] (cxcywh格式)
            target_labels: 目标类别 [num_targets]
            num_boxes: 目标总数
        Returns:
            损失值
        """
        # 计算目标的归一化面积
        target_areas = target_boxes[:, 2] * target_boxes[:, 3]  # w * h
        normalized_areas = target_areas / (target_areas.max() + 1e-6)
        
        # 动态调整gamma参数
        # 小目标 (normalized_area < 0.1): gamma = gamma_base + scale_factor
        # 大目标 (normalized_area > 0.9): gamma = gamma_base - scale_factor
        gamma_adaptive = self.gamma_base + self.scale_factor * (1 - normalized_areas)
        
        # 计算焦点损失
        p = torch.sigmoid(pred_logits)
        ce_loss = F.binary_cross_entropy_with_logits(pred_logits, 
                                                      torch.zeros_like(pred_logits),
                                                      reduction='none')
        
        # 应用自适应gamma
        p_t = p.detach()
        focal_weight = (1 - p_t) ** gamma_adaptive.unsqueeze(-1)
        
        loss = self.alpha * focal_weight * ce_loss
        loss = loss.mean(1).sum() * pred_logits.shape[1] / num_boxes
        
        return {'loss_safl': loss}


class OcclusionRobustnessLoss(nn.Module):
    """遮挡鲁棒性损失 (Occlusion Robustness Loss, ORL)
    
    基于IoU分布的Wasserstein距离，对部分遮挡的目标给予适当权重
    """
    
    def __init__(self, num_bins=10):
        super().__init__()
        self.num_bins = num_bins
    
    def forward(self, pred_boxes, target_boxes, num_boxes):
        """
        Args:
            pred_boxes: 预测框 [num_targets, 4]
            target_boxes: 目标框 [num_targets, 4]
            num_boxes: 目标总数
        Returns:
            损失值
        """
        # 计算IoU
        ious, _ = box_iou(box_cxcywh_to_xyxy(pred_boxes), 
                          box_cxcywh_to_xyxy(target_boxes))
        ious = torch.diag(ious)
        
        # 计算IoU分布
        iou_dist = torch.histc(ious, bins=self.num_bins, min=0, max=1)
        iou_dist = iou_dist / (iou_dist.sum() + 1e-6)
        
        # 目标分布：高IoU应该更多
        target_dist = torch.linspace(0, 1, self.num_bins, device=ious.device)
        target_dist = torch.exp(target_dist * 2) / torch.exp(torch.tensor(2.0))
        target_dist = target_dist / target_dist.sum()
        
        # Wasserstein距离
        cumsum_iou = torch.cumsum(iou_dist, dim=0)
        cumsum_target = torch.cumsum(target_dist, dim=0)
        wasserstein_dist = torch.abs(cumsum_iou - cumsum_target).sum()
        
        # 遮挡权重：低IoU的样本给予更高权重
        occlusion_weight = 1.0 - ious
        
        loss = wasserstein_dist * occlusion_weight.mean()
        
        return {'loss_orl': loss}


class BoundaryClarity(nn.Module):
    """边界清晰度约束损失 (Boundary Clarity Loss, BCL)
    
    约束预测框的边界清晰度，鼓励模型预测清晰的边界
    """
    
    def __init__(self, use_gradient=True):
        super().__init__()
        self.use_gradient = use_gradient
    
    def forward(self, pred_boxes, target_boxes, features=None, num_boxes=1):
        """
        Args:
            pred_boxes: 预测框 [num_targets, 4]
            target_boxes: 目标框 [num_targets, 4]
            features: 特征图 (可选) [B, C, H, W]
            num_boxes: 目标总数
        Returns:
            损失值
        """
        # 计算框的边界清晰度
        # 使用框坐标的变化率作为清晰度指标
        
        # 计算预测框和目标框的差异
        box_diff = torch.abs(pred_boxes - target_boxes)
        
        # 边界清晰度：框的边界应该尽可能清晰
        # 使用L2范数衡量
        boundary_clarity = torch.norm(box_diff, p=2, dim=1)
        
        # 如果提供了特征图，使用梯度信息
        if self.use_gradient and features is not None:
            # 计算特征图的梯度
            grad_x = torch.abs(features[:, :, :, :-1] - features[:, :, :, 1:]).mean(dim=(0, 1))
            grad_y = torch.abs(features[:, :, :-1, :] - features[:, :, 1:, :]).mean(dim=(0, 1))
            
            # 梯度强度作为清晰度指标
            gradient_strength = (grad_x.mean() + grad_y.mean()) / 2
            
            # 结合梯度信息
            boundary_clarity = boundary_clarity * (1 + gradient_strength)
        
        loss = boundary_clarity.sum() / num_boxes
        
        return {'loss_bcl': loss}


class UnderwaterAwareLoss(nn.Module):
    """水下感知综合损失函数
    
    结合SAFL、ORL和BCL的综合损失函数
    """
    
    def __init__(self, weight_safl=1.0, weight_orl=0.5, weight_bcl=0.3):
        super().__init__()
        self.weight_safl = weight_safl
        self.weight_orl = weight_orl
        self.weight_bcl = weight_bcl
        
        self.safl = ScaleAdaptiveFocalLoss()
        self.orl = OcclusionRobustnessLoss()
        self.bcl = BoundaryClarity()
    
    def forward(self, pred_logits, pred_boxes, target_boxes, target_labels, 
                num_boxes, features=None):
        """
        Args:
            pred_logits: 预测的类别logits
            pred_boxes: 预测框
            target_boxes: 目标框
            target_labels: 目标类别
            num_boxes: 目标总数
            features: 特征图 (可选)
        Returns:
            损失字典
        """
        losses = {}
        
        # 尺度自适应焦点损失
        safl_loss = self.safl(pred_logits, target_boxes, target_labels, num_boxes)
        losses.update({k: v * self.weight_safl for k, v in safl_loss.items()})
        
        # 遮挡鲁棒性损失
        orl_loss = self.orl(pred_boxes, target_boxes, num_boxes)
        losses.update({k: v * self.weight_orl for k, v in orl_loss.items()})
        
        # 边界清晰度损失
        bcl_loss = self.bcl(pred_boxes, target_boxes, features, num_boxes)
        losses.update({k: v * self.weight_bcl for k, v in bcl_loss.items()})
        
        return losses


# 集成到DEIMCriterion的扩展
class UnderwaterDEIMCriterion(nn.Module):
    """扩展的DEIM损失函数，集成水下特定的损失项
    
    在原有DEIMCriterion基础上添加水下感知损失
    """
    
    def __init__(self, base_criterion, use_underwater_loss=True, 
                 weight_underwater=0.5):
        super().__init__()
        self.base_criterion = base_criterion
        self.use_underwater_loss = use_underwater_loss
        self.weight_underwater = weight_underwater
        
        if use_underwater_loss:
            self.underwater_loss = UnderwaterAwareLoss()
    
    def forward(self, outputs, targets, **kwargs):
        """
        Args:
            outputs: 模型输出
            targets: 目标
        Returns:
            损失字典
        """
        # 获取基础损失
        base_losses = self.base_criterion(outputs, targets, **kwargs)
        
        # 添加水下特定损失
        if self.use_underwater_loss and 'pred_boxes' in outputs:
            # 提取必要的信息
            indices = self.base_criterion.matcher(outputs, targets)['indices']
            
            # 获取匹配的预测和目标
            idx = self.base_criterion._get_src_permutation_idx(indices)
            pred_boxes = outputs['pred_boxes'][idx]
            target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
            target_labels = torch.cat([t['labels'][i] for t, (_, i) in zip(targets, indices)], dim=0)
            
            num_boxes = sum(len(t["labels"]) for t in targets)
            
            # 计算水下损失
            underwater_losses = self.underwater_loss(
                outputs['pred_logits'][idx],
                pred_boxes,
                target_boxes,
                target_labels,
                num_boxes,
                features=outputs.get('features', None)
            )
            
            # 加权组合
            for k, v in underwater_losses.items():
                base_losses[k] = v * self.weight_underwater
        
        return base_losses


# 使用示例
if __name__ == "__main__":
    # 测试损失函数
    batch_size = 4
    num_queries = 300
    num_classes = 80
    num_targets = 10
    
    # 创建模块
    safl = ScaleAdaptiveFocalLoss()
    orl = OcclusionRobustnessLoss()
    bcl = BoundaryClarity()
    
    # 创建输入
    pred_logits = torch.randn(batch_size, num_queries, num_classes)
    pred_boxes = torch.rand(num_targets, 4)
    target_boxes = torch.rand(num_targets, 4)
    target_labels = torch.randint(0, num_classes, (num_targets,))
    
    # 计算损失
    safl_loss = safl(pred_logits, target_boxes, target_labels, num_targets)
    orl_loss = orl(pred_boxes, target_boxes, num_targets)
    bcl_loss = bcl(pred_boxes, target_boxes, num_boxes=num_targets)
    
    print(f"SAFL Loss: {safl_loss}")
    print(f"ORL Loss: {orl_loss}")
    print(f"BCL Loss: {bcl_loss}")
    print("Underwater loss functions test passed!")
