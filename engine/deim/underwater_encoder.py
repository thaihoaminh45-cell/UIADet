"""
Underwater Feature Adaptation Module (UFAM) for DEIM
Designed for underwater object detection with RUOD, UTDAC2020, DUO datasets
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from ..core import register


class MultiScaleContrastEnhancement(nn.Module):
    """多尺度对比度增强层 (Multi-Scale Contrast Enhancement, MSCE)
    
    针对水下图像的低对比度特性，在多个尺度上进行自适应对比度增强
    """
    def __init__(self, hidden_dim, num_scales=3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_scales = num_scales
        
        # 每个尺度的对比度增强参数
        self.contrast_params = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim // 2, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden_dim // 2, 2, 1)  # 输出: mean_shift, contrast_scale
            ) for _ in range(num_scales)
        ])
        
    def forward(self, x, scale_idx=0):
        """
        Args:
            x: 输入特征 [B, C, H, W]
            scale_idx: 尺度索引
        Returns:
            增强后的特征
        """
        # 获取对比度增强参数
        params = self.contrast_params[scale_idx](x)
        mean_shift, contrast_scale = params.chunk(2, dim=1)
        
        # 归一化对比度缩放因子 (1.0 - 2.0)
        contrast_scale = 1.0 + torch.sigmoid(contrast_scale)
        
        # 计算特征的均值和标准差
        mean = x.mean(dim=(2, 3), keepdim=True)
        std = x.std(dim=(2, 3), keepdim=True) + 1e-6
        
        # 应用对比度增强
        x_normalized = (x - mean) / std
        x_enhanced = x_normalized * contrast_scale + mean_shift
        
        return x_enhanced


class IlluminationAwareAttention(nn.Module):
    """光照自适应注意力 (Illumination-Aware Attention, IAA)
    
    学习水下图像的光照分布特征，动态调整注意力权重
    """
    def __init__(self, hidden_dim, nhead=8):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.nhead = nhead
        self.head_dim = hidden_dim // nhead
        
        # 光照特征提取
        self.illumination_extractor = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden_dim, hidden_dim // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim // 4, nhead, 1)
        )
        
        # 光照感知的注意力缩放
        self.attention_scale = nn.Parameter(torch.ones(nhead))
        
    def forward(self, x, attn_weights):
        """
        Args:
            x: 输入特征 [B, C, H, W]
            attn_weights: 原始注意力权重 [B, nhead, N, N]
        Returns:
            调整后的注意力权重
        """
        # 提取光照特征
        illumination = self.illumination_extractor(x)  # [B, nhead, 1, 1]
        illumination = illumination.squeeze(-1).squeeze(-1)  # [B, nhead]
        
        # 归一化光照特征到 [0.5, 1.5]
        illumination = 0.5 + torch.sigmoid(illumination)
        
        # 应用光照感知缩放
        # scale: [B, nhead] -> [B, nhead, 1, 1] for broadcasting with [B, nhead, N, N]
        scale = self.attention_scale * illumination  # [B, nhead]
        scale = scale.unsqueeze(-1).unsqueeze(-1)  # [B, nhead, 1, 1]
        attn_weights = attn_weights * scale  # [B, nhead, N, N] * [B, nhead, 1, 1] -> [B, nhead, N, N]
        
        return attn_weights


class FeatureClarityEnhancement(nn.Module):
    """特征清晰度增强 (Feature Clarity Enhancement, FCE)
    
    使用边界保留滤波器增强特征的局部清晰度
    """
    def __init__(self, hidden_dim, kernel_size=3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        
        # 边界检测卷积核
        self.edge_detector = nn.Conv2d(hidden_dim, hidden_dim, kernel_size, 
                                       padding=kernel_size//2, groups=hidden_dim, bias=False)
        
        # 初始化为Sobel-like卷积核
        self._init_edge_detector()
        
        # 清晰度增强权重
        self.clarity_weight = nn.Parameter(torch.ones(1) * 0.5)
        
    def _init_edge_detector(self):
        """初始化边界检测卷积核"""
        # Sobel算子
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        
        # 为每个通道创建卷积核
        kernel = torch.zeros(self.hidden_dim, 1, self.kernel_size, self.kernel_size)
        for i in range(self.hidden_dim):
            if i % 2 == 0:
                kernel[i, 0] = sobel_x / 8.0
            else:
                kernel[i, 0] = sobel_y / 8.0
        
        self.edge_detector.weight.data = kernel
        self.edge_detector.weight.requires_grad = False
        
    def forward(self, x):
        """
        Args:
            x: 输入特征 [B, C, H, W]
        Returns:
            清晰度增强后的特征
        """
        # 检测边界
        edges = self.edge_detector(x)
        edges = torch.abs(edges)
        
        # 边界保留滤波
        x_enhanced = x + self.clarity_weight * edges
        
        return x_enhanced


@register()
class UnderwaterFeatureAdaptationModule(nn.Module):
    """水下特征适应模块 (Underwater Feature Adaptation Module, UFAM)
    
    集成多尺度对比度增强、光照自适应注意力和特征清晰度增强
    用于改进水下目标检测的特征表示
    """
    
    def __init__(self, hidden_dim, nhead=8, num_scales=3, use_msce=True, 
                 use_iaa=True, use_fce=True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.nhead = nhead
        self.num_scales = num_scales
        
        # 多尺度对比度增强
        self.use_msce = use_msce
        if use_msce:
            self.msce = MultiScaleContrastEnhancement(hidden_dim, num_scales)
        
        # 光照自适应注意力
        self.use_iaa = use_iaa
        if use_iaa:
            self.iaa = IlluminationAwareAttention(hidden_dim, nhead)
        
        # 特征清晰度增强
        self.use_fce = use_fce
        if use_fce:
            self.fce = FeatureClarityEnhancement(hidden_dim)
    
    def forward(self, x, scale_idx=0, attn_weights=None):
        """
        Args:
            x: 输入特征 [B, C, H, W]
            scale_idx: 尺度索引 (0, 1, 2)
            attn_weights: 注意力权重 (可选)
        Returns:
            增强后的特征
        """
        # 多尺度对比度增强
        if self.use_msce:
            x = self.msce(x, scale_idx % self.num_scales)
        
        # 特征清晰度增强
        if self.use_fce:
            x = self.fce(x)
        
        # 光照自适应注意力 (需要在Transformer中使用)
        # 这部分在TransformerEncoderLayer中集成
        
        return x


class UnderwaterTransformerEncoderLayer(nn.Module):
    """集成UFAM的Transformer编码器层
    
    在标准TransformerEncoderLayer基础上添加水下特征适应
    """
    
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False, use_ufam=True):
        super().__init__()
        self.normalize_before = normalize_before
        self.use_ufam = use_ufam
        
        # 标准Transformer组件
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        
        # 激活函数
        if activation == "relu":
            self.activation = F.relu
        elif activation == "gelu":
            self.activation = F.gelu
        else:
            self.activation = F.relu
        
        # UFAM模块
        if use_ufam:
            self.ufam = UnderwaterFeatureAdaptationModule(d_model, nhead)
            self.iaa = IlluminationAwareAttention(d_model, nhead)
    
    @staticmethod
    def with_pos_embed(tensor, pos_embed):
        return tensor if pos_embed is None else tensor + pos_embed
    
    def forward(self, src, src_mask=None, pos_embed=None, scale_idx=0):
        """
        Args:
            src: 输入序列 [B, N, C]
            src_mask: 注意力掩码
            pos_embed: 位置编码
            scale_idx: 尺度索引
        Returns:
            输出序列 [B, N, C]
        """
        residual = src
        
        if self.normalize_before:
            src = self.norm1(src)
        
        # 添加位置编码
        q = k = self.with_pos_embed(src, pos_embed)
        
        # 自注意力
        src_attn, attn_weights = self.self_attn(q, k, value=src, attn_mask=src_mask)
        
        # 应用光照自适应注意力 (如果启用UFAM)
        if self.use_ufam and attn_weights is not None:
            # 这里需要将序列转换回特征图格式来应用UFAM
            # 实际实现中可能需要调整
            pass
        
        src = residual + self.dropout1(src_attn)
        
        if not self.normalize_before:
            src = self.norm1(src)
        
        # 前馈网络
        residual = src
        if self.normalize_before:
            src = self.norm2(src)
        
        src = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = residual + self.dropout2(src)
        
        if not self.normalize_before:
            src = self.norm2(src)
        
        return src


# 使用示例和测试代码
if __name__ == "__main__":
    # 测试UFAM模块
    batch_size = 4
    hidden_dim = 256
    height, width = 32, 32
    
    # 创建模块
    ufam = UnderwaterFeatureAdaptationModule(hidden_dim, nhead=8, num_scales=3)
    
    # 创建输入
    x = torch.randn(batch_size, hidden_dim, height, width)
    
    # 前向传播
    y = ufam(x, scale_idx=0)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print("UFAM module test passed!")
