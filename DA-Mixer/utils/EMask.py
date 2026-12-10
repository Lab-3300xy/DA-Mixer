import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, Union, List


def normalize_errors(
        errors: torch.Tensor,
        eps: float = 1e-8
) -> torch.Tensor:
    """
    标准化误差值到[0, 1]范围

    参数：
    - errors: 误差张量，形状为 (batch_size,)
    - eps: 防止除零的小数

    返回：
    - normalized_errors: 标准化后的误差
    """
    errors_min = errors.min()
    errors_max = errors.max()

    if errors_max - errors_min < eps:
        return torch.ones_like(errors) * 0.5

    normalized = (errors - errors_min) / (errors_max - errors_min + eps)
    return normalized


def compute_masking_weights(
        normalized_errors: torch.Tensor,
        mask_policy: str = "linear",
        reverse: bool = True
) -> torch.Tensor:
    """
    根据标准化误差计算掩码权重

    参数：
    - normalized_errors: 标准化后的误差，形状 (batch_size,)
    - mask_policy: 掩码策略，可选 'linear', 'exponential', 'logistic'
    - reverse: 是否反向，True表示误差小->权重大

    返回：
    - mask_weights: 掩码权重，形状 (batch_size,)
    """
    if reverse:
        # 误差越小，掩码权重越大
        weights = 1.0 - normalized_errors
    else:
        weights = normalized_errors

    # 应用不同的权重计算策略
    if mask_policy == "exponential":
        weights = torch.exp(2 * (weights - 0.5))  # 指数加权
    elif mask_policy == "logistic":
        weights = torch.sigmoid(4 * (weights - 0.5))  # logistic加权
    # linear策略直接使用原始权重

    return weights


def expand_to_attention_shape(
        mask_tensor: torch.Tensor,
        batch_size: int,
        num_heads: int,
        num_vars: int
) -> torch.Tensor:
    """
    将掩码张量扩展到注意力矩阵的形状

    参数：
    - mask_tensor: 输入张量，形状为 (batch_size,) 或 (batch_size, num_vars, num_vars)
    - batch_size: 批次大小
    - num_heads: 注意力头数
    - num_vars: 变量数

    返回：
    - expanded_mask: 扩展后的掩码，形状为 (batch_size, num_heads, num_vars, num_vars)
    """
    if mask_tensor.dim() == 1:
        # 输入形状为 (batch_size,)
        # 扩展到 (batch_size, num_heads, num_vars, num_vars)
        expanded = mask_tensor.view(batch_size, 1, 1, 1)
        expanded = expanded.expand(-1, num_heads, num_vars, num_vars)
    elif mask_tensor.dim() == 3:
        # 输入形状为 (batch_size, num_vars, num_vars)
        # 扩展到 (batch_size, num_heads, num_vars, num_vars)
        expanded = mask_tensor.unsqueeze(1)
        expanded = expanded.expand(-1, num_heads, -1, -1)
    else:
        raise ValueError(f"Unsupported tensor dimension: {mask_tensor.dim()}")

    return expanded


def apply_random_perturbation(
        mask: torch.Tensor,
        mask_weights: torch.Tensor,
        perturb_prob: float = 0.1,
        min_perturb: int = 1
) -> torch.Tensor:
    """
    应用随机扰动：随机将一些小误差样本的掩码移除

    参数：
    - mask: 当前掩码，形状 (batch_size, num_heads, num_vars, num_vars)
    - mask_weights: 掩码权重，形状 (batch_size,)
    - perturb_prob: 随机扰动的概率
    - min_perturb: 最小扰动样本数

    返回：
    - perturbed_mask: 添加扰动后的掩码
    """
    batch_size = mask.shape[0]

    # 基于权重排序，找到应该被掩码的样本（权重高的）
    sorted_indices = torch.argsort(mask_weights, descending=True)

    # 计算应该被掩码的样本数（基于掩码比例）
    mask_ratio = (mask > 0).float().mean().item()  # 估计掩码比例
    num_to_mask = int(batch_size * mask_ratio)

    if num_to_mask == 0:
        return mask

    # 选择前num_to_mask个作为高权重样本
    high_weight_indices = sorted_indices[:num_to_mask]

    # 随机选择一些高权重样本进行扰动
    num_to_perturb = max(min_perturb, int(len(high_weight_indices) * perturb_prob))
    if num_to_perturb > len(high_weight_indices):
        num_to_perturb = len(high_weight_indices)

    # 随机选择扰动样本
    perm = torch.randperm(len(high_weight_indices))
    perturb_indices = high_weight_indices[perm[:num_to_perturb]]

    # 创建扰动后的掩码
    perturbed_mask = mask.clone()

    # 对于被选中的样本，移除掩码（设置为0）
    for idx in perturb_indices:
        perturbed_mask[idx] = 0

    return perturbed_mask


def generate_hard_mask(
        errors: torch.Tensor,
        num_heads: int,
        num_vars: int,
        mask_ratio: float = 0.3,
        mask_policy: str = "linear",
        return_weights: bool = False
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """
    生成硬掩码：直接掩码掉误差小的样本

    参数：
    - errors: 预测误差，形状为 (batch_size,)
    - num_heads: 注意力头数
    - num_vars: 变量数
    - mask_ratio: 掩码比例（误差小的样本中要掩码的比例）
    - mask_policy: 掩码策略
    - return_weights: 是否返回掩码权重

    返回：
    - mask: 硬掩码矩阵，形状为 (batch_size, num_heads, num_vars, num_vars)
    - mask_weights: 如果return_weights为True，返回掩码权重
    """
    batch_size = errors.shape[0]

    # 标准化误差
    normalized_errors = normalize_errors(errors)

    # 计算掩码权重
    mask_weights = compute_masking_weights(normalized_errors, mask_policy)

    # 基于掩码权重和掩码比例选择要掩码的样本
    k = max(1, int(batch_size * mask_ratio))

    if batch_size <= k:
        # 如果样本数小于等于k，全部掩码
        hard_mask_values = torch.ones(batch_size, device=errors.device)
    else:
        # 选择权重最高的k个样本进行掩码
        _, indices = torch.topk(mask_weights, k)
        hard_mask_values = torch.zeros(batch_size, device=errors.device)
        hard_mask_values[indices] = 1.0

    # 扩展到注意力矩阵形状
    mask = expand_to_attention_shape(hard_mask_values, batch_size, num_heads, num_vars)

    if return_weights:
        return mask, mask_weights
    return mask


def generate_soft_mask(
        errors: torch.Tensor,
        num_heads: int,
        num_vars: int,
        temperature: float = 1.0,
        mask_policy: str = "linear",
        min_mask_strength: float = 0.0,
        max_mask_strength: float = 1.0,
        return_weights: bool = False
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """
    生成软掩码：根据误差值动态调整掩码强度

    参数：
    - errors: 预测误差，形状为 (batch_size,)
    - num_heads: 注意力头数
    - num_vars: 变量数
    - temperature: 温度参数，控制掩码强度的锐度
    - mask_policy: 掩码策略
    - min_mask_strength: 最小掩码强度
    - max_mask_strength: 最大掩码强度
    - return_weights: 是否返回掩码权重

    返回：
    - mask: 软掩码矩阵，形状为 (batch_size, num_heads, num_vars, num_vars)
    - mask_weights: 如果return_weights为True，返回掩码权重
    """
    batch_size = errors.shape[0]

    # 标准化误差
    normalized_errors = normalize_errors(errors)

    # 计算掩码权重
    mask_weights = compute_masking_weights(normalized_errors, mask_policy)

    # 应用温度参数调整掩码强度的锐度
    if temperature != 1.0:
        # 温度越高，掩码强度越平滑；温度越低，掩码强度越尖锐
        if temperature > 0:
            mask_weights = torch.pow(mask_weights, 1.0 / temperature)
        else:
            # 极端情况：温度接近0，变成硬掩码
            mask_weights = (mask_weights > 0.5).float()

    # 限制掩码强度范围
    mask_weights = torch.clamp(mask_weights, min_mask_strength, max_mask_strength)

    # 对每个样本，创建基于掩码权重的软掩码
    soft_mask_tensor = mask_weights.view(batch_size, 1, 1)
    soft_mask_tensor = soft_mask_tensor.expand(-1, num_vars, num_vars)

    # 扩展到注意力矩阵形状
    mask = expand_to_attention_shape(soft_mask_tensor, batch_size, num_heads, num_vars)

    if return_weights:
        return mask, mask_weights
    return mask


def generate_mixed_mask(
        errors: torch.Tensor,
        num_heads: int,
        num_vars: int,
        hard_mask_ratio: float = 0.3,
        soft_mask_ratio: float = 0.5,
        temperature: float = 1.0,
        mask_policy: str = "linear",
        use_random_perturb: bool = False,
        perturb_prob: float = 0.1,
        min_mask_strength: float = 0.1,
        return_weights: bool = False
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """
    生成混合掩码：先硬掩码，再进行软掩码调整

    参数：
    - errors: 预测误差，形状为 (batch_size,)
    - num_heads: 注意力头数
    - num_vars: 变量数
    - hard_mask_ratio: 硬掩码比例
    - soft_mask_ratio: 软掩码影响比例
    - temperature: 温度参数
    - mask_policy: 掩码策略
    - use_random_perturb: 是否使用随机扰动
    - perturb_prob: 随机扰动的概率
    - min_mask_strength: 最小掩码强度
    - return_weights: 是否返回掩码权重

    返回：
    - mask: 混合掩码矩阵，形状为 (batch_size, num_heads, num_vars, num_vars)
    - mask_weights: 如果return_weights为True，返回掩码权重
    """
    batch_size = errors.shape[0]

    # 标准化误差
    normalized_errors = normalize_errors(errors)

    # 计算掩码权重
    mask_weights = compute_masking_weights(normalized_errors, mask_policy)

    # 步骤1：应用硬掩码
    k_hard = max(1, int(batch_size * hard_mask_ratio))

    if batch_size <= k_hard:
        hard_mask_indices = torch.arange(batch_size, device=errors.device)
    else:
        # 选择权重最高的k_hard个样本进行硬掩码
        _, hard_mask_indices = torch.topk(mask_weights, k_hard)

    # 创建硬掩码标志
    hard_mask_flag = torch.zeros(batch_size, device=errors.device)
    hard_mask_flag[hard_mask_indices] = 1.0

    # 步骤2：基于硬掩码结果应用软掩码
    # 创建软掩码权重矩阵
    soft_mask_weights = mask_weights.clone()

    # 对硬掩码样本应用更强的掩码，对其他样本应用较弱的掩码
    base_strength = min_mask_strength + (1.0 - min_mask_strength) * soft_mask_ratio

    # 硬掩码样本：使用基础强度 + 额外权重
    hard_strength = base_strength + (1.0 - base_strength) * soft_mask_weights[hard_mask_indices]
    soft_mask_weights[hard_mask_indices] = hard_strength

    # 非硬掩码样本：使用最小强度 + 部分权重
    non_hard_mask = ~hard_mask_flag.bool()
    if non_hard_mask.any():
        non_hard_indices = torch.where(non_hard_mask)[0]
        non_hard_strength = min_mask_strength + soft_mask_ratio * soft_mask_weights[non_hard_indices]
        soft_mask_weights[non_hard_indices] = non_hard_strength

    # 应用温度参数
    if temperature != 1.0 and temperature > 0:
        soft_mask_weights = torch.pow(soft_mask_weights, 1.0 / temperature)

    # 创建混合掩码张量
    mixed_mask_tensor = soft_mask_weights.view(batch_size, 1, 1)
    mixed_mask_tensor = mixed_mask_tensor.expand(-1, num_vars, num_vars)

    # 扩展到注意力矩阵形状
    mask = expand_to_attention_shape(mixed_mask_tensor, batch_size, num_heads, num_vars)

    # 步骤3：应用随机扰动（可选）
    if use_random_perturb:
        mask = apply_random_perturbation(mask, mask_weights, perturb_prob)

    if return_weights:
        return mask, mask_weights
    return mask


def compute_prediction_errors(
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        error_type: str = "mse"
) -> torch.Tensor:
    """
    计算每个样本的预测误差

    参数：
    - y_pred: 模型预测结果，形状 (batch_size, num_vars, seq_len)
    - y_true: 真实标签，形状 (batch_size, num_vars, seq_len)
    - error_type: 误差类型，可选 'mse', 'mae', 'rmse'

    返回：
    - errors: 每个样本的误差，形状 (batch_size,)
    """
    batch_size = y_pred.shape[0]

    if error_type == "mse":
        # 均方误差
        errors = torch.mean((y_pred - y_true) ** 2, dim=(1, 2))
    elif error_type == "mae":
        # 平均绝对误差
        errors = torch.mean(torch.abs(y_pred - y_true), dim=(1, 2))
    elif error_type == "rmse":
        # 均方根误差
        mse = torch.mean((y_pred - y_true) ** 2, dim=(1, 2))
        errors = torch.sqrt(mse)
    else:
        raise ValueError(f"不支持的误差类型: {error_type}")

    # 将误差转换为每个样本一个值
    return errors.view(batch_size)

def generate_dynamic_mask(
        errors: torch.Tensor,
        num_heads: int,
        num_vars: int,
        strategy: str = "mixed",
        **kwargs
) -> torch.Tensor:
    """
    统一接口：根据指定策略生成动态掩码

    参数：
    - errors: 预测误差，形状为 (batch_size,)
    - num_heads: 注意力头数
    - num_vars: 变量数
    - strategy: 掩码策略，可选 'hard', 'soft', 'mixed'
    - **kwargs: 传递给具体掩码生成函数的额外参数

    返回：
    - mask: 掩码矩阵，形状为 (batch_size, num_heads, num_vars, num_vars)
    """
    if strategy == "hard":
        return generate_hard_mask(errors, num_heads, num_vars, **kwargs)
    elif strategy == "soft":
        return generate_soft_mask(errors, num_heads, num_vars, **kwargs)
    elif strategy == "mixed":
        return generate_mixed_mask(errors, num_heads, num_vars, **kwargs)
    else:
        raise ValueError(f"Unknown mask strategy: {strategy}. Choose from ['hard', 'soft', 'mixed']")


def apply_mask_to_attention(
        attention_scores: torch.Tensor,
        mask: torch.Tensor,
        mask_value: float = -1e9
) -> torch.Tensor:
    """
    将掩码应用到注意力分数上

    参数：
    - attention_scores: 注意力分数，形状为 (batch_size, num_heads, seq_len, seq_len)
    - mask: 掩码矩阵，形状为 (batch_size, num_heads, seq_len, seq_len)
    - mask_value: 掩码替换值

    返回：
    - masked_scores: 应用掩码后的注意力分数
    """
    # 确保掩码形状与注意力分数匹配
    assert attention_scores.shape == mask.shape, \
        f"Shape mismatch: attention_scores {attention_scores.shape}, mask {mask.shape}"

    # 应用掩码：mask为1的位置使用mask_value，为0的位置保留原值
    masked_scores = attention_scores.clone()

    # 对于软掩码，我们使用加权掩码
    if mask.dtype in [torch.float16, torch.float32, torch.float64]:
        # 软掩码：使用1-mask作为衰减因子（mask越大，衰减越多）
        masked_scores = masked_scores * (1 - mask)
        # 加上掩码值确保被完全掩码的位置为极小值
        masked_scores = masked_scores + mask * mask_value
    else:
        # 硬掩码：直接设置掩码位置为极小值
        masked_scores = masked_scores.masked_fill(mask.bool(), mask_value)

    return masked_scores


# # 使用示例函数
# def example_usage():
#     """使用示例"""
#     print("动态掩码生成器使用示例")
#     print("=" * 50)
#
#     # 设置参数
#     batch_size = 16
#     num_heads = 8
#     num_vars = 10
#
#     # 创建模拟误差（假设误差越小，预测越准，越应该被掩码）
#     torch.manual_seed(42)
#     errors = torch.randn(batch_size).abs()  # 误差为正
#     print(f"原始误差（前5个）: {errors[:5].tolist()}")
#
#     # 标准化误差
#     normalized_errors = normalize_errors(errors)
#     print(f"标准化误差（前5个）: {normalized_errors[:5].tolist()}")
#
#     # 示例1：生成硬掩码
#     print("\n1. 生成硬掩码（掩码比例30%）:")
#     hard_mask = generate_hard_mask(errors, num_heads, num_vars, mask_ratio=0.3)
#     print(f"硬掩码形状: {hard_mask.shape}")
#     print(f"硬掩码中掩码的比例: {hard_mask.mean().item():.3f}")
#
#     # 示例2：生成软掩码
#     print("\n2. 生成软掩码（温度=0.5）:")
#     soft_mask, soft_weights = generate_soft_mask(
#         errors, num_heads, num_vars, temperature=0.5, return_weights=True
#     )
#     print(f"软掩码形状: {soft_mask.shape}")
#     print(f"软掩码平均值: {soft_mask.mean().item():.3f}")
#     print(f"掩码权重（前5个）: {soft_weights[:5].tolist()}")
#
#     # 示例3：生成混合掩码（带随机扰动）
#     print("\n3. 生成混合掩码（带随机扰动）:")
#     mixed_mask = generate_mixed_mask(
#         errors, num_heads, num_vars,
#         hard_mask_ratio=0.3,
#         soft_mask_ratio=0.7,
#         use_random_perturb=True,
#         perturb_prob=0.2
#     )
#     print(f"混合掩码形状: {mixed_mask.shape}")
#     print(f"混合掩码平均值: {mixed_mask.mean().item():.3f}")
#
#     # 示例4：使用统一接口
#     print("\n4. 使用统一接口生成掩码:")
#     for strategy in ["hard", "soft", "mixed"]:
#         mask = generate_dynamic_mask(errors, num_heads, num_vars, strategy=strategy)
#         print(f"策略 '{strategy}' 的掩码平均值: {mask.mean().item():.3f}")
#
#     # 示例5：应用到注意力分数
#     print("\n5. 将掩码应用到注意力分数:")
#     attention_scores = torch.randn(batch_size, num_heads, num_vars, num_vars)
#     masked_scores = apply_mask_to_attention(attention_scores, soft_mask)
#     print(f"原始注意力分数范围: [{attention_scores.min().item():.3f}, {attention_scores.max().item():.3f}]")
#     print(f"掩码后注意力分数范围: [{masked_scores.min().item():.3f}, {masked_scores.max().item():.3f}]")
#
#     return hard_mask, soft_mask, mixed_mask
#
#
# # 验证函数
# def validate_masks():
#     """验证掩码生成器的正确性"""
#     print("验证掩码生成器...")
#     print("=" * 50)
#
#     batch_size = 8
#     num_heads = 4
#     num_vars = 6
#
#     # 创建测试误差
#     errors = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
#
#     # 测试1：验证硬掩码
#     print("\n测试1: 验证硬掩码")
#     hard_mask = generate_hard_mask(errors, num_heads, num_vars, mask_ratio=0.25)
#     assert hard_mask.shape == (batch_size, num_heads, num_vars, num_vars), \
#         f"硬掩码形状错误: {hard_mask.shape}"
#
#     # 检查掩码比例（误差最小的2个样本应该被掩码）
#     expected_masked = 2  # 8 * 0.25 = 2
#     actual_masked = (hard_mask.mean(dim=(1, 2, 3)) > 0).sum().item()
#     assert actual_masked == expected_masked, \
#         f"硬掩码数量错误: 期望{expected_masked}, 实际{actual_masked}"
#     print("✓ 硬掩码验证通过")
#
#     # 测试2：验证软掩码
#     print("\n测试2: 验证软掩码")
#     soft_mask = generate_soft_mask(errors, num_heads, num_vars)
#     assert soft_mask.shape == (batch_size, num_heads, num_vars, num_vars), \
#         f"软掩码形状错误: {soft_mask.shape}"
#
#     # 检查值范围
#     assert soft_mask.min() >= 0 and soft_mask.max() <= 1, \
#         f"软掩码值超出范围: [{soft_mask.min()}, {soft_mask.max()}]"
#     print("✓ 软掩码验证通过")
#
#     # 测试3：验证混合掩码
#     print("\n测试3: 验证混合掩码")
#     mixed_mask = generate_mixed_mask(errors, num_heads, num_vars)
#     assert mixed_mask.shape == (batch_size, num_heads, num_vars, num_vars), \
#         f"混合掩码形状错误: {mixed_mask.shape}"
#
#     # 检查值范围
#     assert mixed_mask.min() >= 0 and mixed_mask.max() <= 1, \
#         f"混合掩码值超出范围: [{mixed_mask.min()}, {mixed_mask.max()}]"
#     print("✓ 混合掩码验证通过")
#
#     # 测试4：验证统一接口
#     print("\n测试4: 验证统一接口")
#     strategies = ["hard", "soft", "mixed"]
#     for strategy in strategies:
#         mask = generate_dynamic_mask(errors, num_heads, num_vars, strategy=strategy)
#         assert mask.shape == (batch_size, num_heads, num_vars, num_vars), \
#             f"{strategy}策略掩码形状错误: {mask.shape}"
#     print("✓ 统一接口验证通过")
#
#     print("\n" + "=" * 50)
#     print("所有验证通过！")
#
#
# # 可视化函数（可选，需要matplotlib）
# def visualize_masks(errors: torch.Tensor, masks: List[torch.Tensor], strategy_names: List[str]):
#     """
#     可视化不同策略生成的掩码
#
#     参数：
#     - errors: 原始误差
#     - masks: 掩码列表
#     - strategy_names: 策略名称列表
#     """
#     try:
#         import matplotlib.pyplot as plt
#         import seaborn as sns
#
#         num_strategies = len(strategy_names)
#         fig, axes = plt.subplots(1, num_strategies + 1, figsize=(5 * (num_strategies + 1), 5))
#
#         # 绘制原始误差
#         axes[0].bar(range(len(errors)), errors.numpy())
#         axes[0].set_title("原始误差")
#         axes[0].set_xlabel("样本索引")
#         axes[0].set_ylabel("误差值")
#
#         # 绘制各种掩码
#         for i, (mask, name) in enumerate(zip(masks, strategy_names), 1):
#             # 计算每个样本的平均掩码强度
#             mask_strength = mask.mean(dim=(1, 2, 3)).numpy()
#
#             axes[i].bar(range(len(mask_strength)), mask_strength)
#             axes[i].set_title(f"{name}掩码强度")
#             axes[i].set_xlabel("样本索引")
#             axes[i].set_ylabel("掩码强度")
#             axes[i].set_ylim(0, 1.1)
#
#         plt.tight_layout()
#         plt.show()
#
#     except ImportError:
#         print("可视化需要matplotlib和seaborn库，请先安装")
#
#
# if __name__ == "__main__":
#     # 运行验证
#     validate_masks()
#
#     print("\n\n")
#
#     # 运行使用示例
#     hard_mask, soft_mask, mixed_mask = example_usage()
#
#     # 可选：可视化掩码
#     try:
#         # 创建测试数据
#         test_errors = torch.tensor([0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5])
#         test_masks = [
#             generate_hard_mask(test_errors, 4, 6, mask_ratio=0.25),
#             generate_soft_mask(test_errors, 4, 6, temperature=0.5),
#             generate_mixed_mask(test_errors, 4, 6)
#         ]
#         strategy_names = ["硬掩码", "软掩码", "混合掩码"]
#
#         visualize_masks(test_errors, test_masks, strategy_names)
#     except ImportError:
#         print("\n注意：要可视化掩码，请安装matplotlib和seaborn")