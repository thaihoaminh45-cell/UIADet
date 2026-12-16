"""
Underwater-Aware Backbone Enhancement
针对水下目标检测的骨干网络改进
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ..core import register


class ChannelAttention(nn.Module):
    """通道注意力机制 (Channel Attention Module, CAM)
    
    学习不同通道对水下特征的重要性
    """
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    """空间注意力机制 (Spatial Attention Module, SAM)
    
    关注水下图像中的关键空间区域
    """
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)


class CBAMBlock(nn.Module):
    """卷积块注意力模块 (Convolutional Block Attention Module, CBAM)
    
    结合通道和空间注意力，增强水下特征表示
    """
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(in_channels, reduction)
        self.sa = SpatialAttention(kernel_size)
    
    def forward(self, x):
        out = x * self.ca(x)
        out = out * self.sa(out)
        return out


class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积 (Depthwise Separable Convolution)
    
    减少计算量，提高特征提取效率
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size, 
            stride=stride, padding=padding, groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class UnderwaterBackboneEnhancer(nn.Module):
    """水下骨干网络增强器 (Underwater Backbone Enhancer, UBE)
    
    在现有骨干网络的基础上添加水下特定的增强模块
    """
    def __init__(self, in_channels_list, use_cbam=True, use_dsc=False):
        """
        Args:
            in_channels_list: 各层的输入通道数列表 [512, 1024, 2048]
            use_cbam: 是否使用CBAM注意力
            use_dsc: 是否使用深度可分离卷积
        """
        super().__init__()
        self.use_cbam = use_cbam
        self.use_dsc = use_dsc
        
        # 为每一层添加CBAM
        if use_cbam:
            self.cbam_blocks = nn.ModuleList([
                CBAMBlock(in_channels) for in_channels in in_channels_list
            ])
        
        # 为每一层添加深度可分离卷积
        if use_dsc:
            self.dsc_blocks = nn.ModuleList([
                DepthwiseSeparableConv(in_channels, in_channels)
                for in_channels in in_channels_list
            ])
    
    def forward(self, features):
        """
        Args:
            features: 骨干网络输出的特征列表
        Returns:
            增强后的特征列表
        """
        enhanced_features = []
        
        for i, feat in enumerate(features):
            # 应用CBAM注意力
            if self.use_cbam:
                feat = feat * self.cbam_blocks[i](feat)
            
            # 应用深度可分离卷积
            if self.use_dsc:
                feat = feat + self.dsc_blocks[i](feat)
            
            enhanced_features.append(feat)
        
        return enhanced_features


class MultiScaleFeatureFusion(nn.Module):
    """多尺度特征融合 (Multi-Scale Feature Fusion, MSFF)
    
    融合不同尺度的特征，增强多尺度目标检测能力
    """
    def __init__(self, in_channels_list):
        super().__init__()
        self.in_channels_list = in_channels_list
        
        # 特征融合卷积
        self.fusion_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, in_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True)
            )
            for in_channels in in_channels_list
        ])
        
        # 通道对齐卷积 (用于融合不同通道数的特征)
        self.channel_align_convs = nn.ModuleList()
        for i in range(len(in_channels_list) - 1):
            # 将前一层特征的通道数对齐到当前层
            self.channel_align_convs.append(
                nn.Conv2d(in_channels_list[i], in_channels_list[i+1], 1, bias=False)
            )
    
    def forward(self, features):
        """
        Args:
            features: 特征列表 [feat_8x, feat_16x, feat_32x]
        Returns:
            融合后的特征列表
        """
        fused_features = []
        
        for i, feat in enumerate(features):
            # 应用融合卷积
            fused_feat = self.fusion_convs[i](feat)
            
            # 与相邻尺度的特征进行融合
            if i > 0:
                # 上采样前一层的特征
                prev_feat = F.interpolate(
                    fused_features[i-1], 
                    size=fused_feat.shape[2:], 
                    mode='bilinear', 
                    align_corners=False
                )
                # 对齐通道数
                prev_feat = self.channel_align_convs[i-1](prev_feat)
                fused_feat = fused_feat + prev_feat * 0.5
            
            fused_features.append(fused_feat)
        
        return fused_features


class WaterQualityAdaptiveModule(nn.Module):
    """水质自适应模块 (Water Quality Adaptive Module, WQAM)
    
    根据水质条件自适应调整特征提取
    """
    def __init__(self, in_channels):
        super().__init__()
        
        # 水质评估网络
        self.quality_estimator = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 4, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 4, 3, 1),  # 输出: 清晰度, 对比度, 亮度
            nn.Sigmoid()
        )
        
        # 自适应特征调整
        self.adaptive_conv = nn.Conv2d(in_channels, in_channels, 1)
    
    def forward(self, x):
        """
        Args:
            x: 输入特征 [B, C, H, W]
        Returns:
            自适应调整后的特征
        """
        # 估计水质参数
        quality_params = self.quality_estimator(x)  # [B, 3, 1, 1]
        
        # 根据水质参数调整特征
        clarity, contrast, brightness = quality_params.chunk(3, dim=1)
        
        # 应用自适应调整
        x_adjusted = self.adaptive_conv(x)
        
        # 根据水质参数加权
        x_adjusted = x_adjusted * (1 + clarity) * (1 + contrast) * brightness
        
        return x + x_adjusted


@register()
class UnderwaterBackboneWrapper(nn.Module):
    """水下骨干网络包装器
    
    在现有骨干网络基础上添加水下特定的增强
    """
    def __init__(self, backbone, in_channels_list=[512, 1024, 2048], 
                 use_cbam=True, use_dsc=False, use_msff=True, use_wqam=False):
        """
        Args:
            backbone: 原始骨干网络
            in_channels_list: 各层的输入通道数
            use_cbam: 是否使用CBAM注意力
            use_dsc: 是否使用深度可分离卷积
            use_msff: 是否使用多尺度特征融合
            use_wqam: 是否使用水质自适应模块
        """
        super().__init__()
        self.backbone = backbone
        self.use_cbam = use_cbam
        self.use_dsc = use_dsc
        self.use_msff = use_msff
        self.use_wqam = use_wqam
        
        # 骨干网络增强器
        self.enhancer = UnderwaterBackboneEnhancer(
            in_channels_list, 
            use_cbam=use_cbam, 
            use_dsc=use_dsc
        )
        
        # 多尺度特征融合
        if use_msff:
            self.msff = MultiScaleFeatureFusion(in_channels_list)
        
        # 水质自适应模块
        if use_wqam:
            self.wqam_blocks = nn.ModuleList([
                WaterQualityAdaptiveModule(in_channels)
                for in_channels in in_channels_list
            ])
    
    def forward(self, x):
        """
        Args:
            x: 输入图像
        Returns:
            增强后的特征列表
        """
        # 获取骨干网络特征
        features = self.backbone(x)
        
        # 应用骨干网络增强
        features = self.enhancer(features)
        
        # 应用多尺度特征融合
        if self.use_msff:
            features = self.msff(features)
        
        # 应用水质自适应模块
        if self.use_wqam:
            features = [
                self.wqam_blocks[i](feat) 
                for i, feat in enumerate(features)
            ]
        
        return features


# 使用示例和测试代码
if __name__ == "__main__":
    # 测试CBAM
    cbam = CBAMBlock(256)
    x = torch.randn(4, 256, 32, 32)
    y = cbam(x)
    print(f"CBAM input shape: {x.shape}, output shape: {y.shape}")
    
    # 测试UBE
    ube = UnderwaterBackboneEnhancer([512, 1024, 2048], use_cbam=True, use_dsc=True)
    features = [
        torch.randn(4, 512, 64, 64),
        torch.randn(4, 1024, 32, 32),
        torch.randn(4, 2048, 16, 16)
    ]
    enhanced = ube(features)
    print(f"UBE enhanced features: {[f.shape for f in enhanced]}")
    
    # 测试MSFF
    msff = MultiScaleFeatureFusion([512, 1024, 2048])
    fused = msff(features)
    print(f"MSFF fused features: {[f.shape for f in fused]}")
    
    print("All tests passed!")
