import torch
# import matplotlib.pyplot as plt
# import seaborn as sns
import torch.nn as nn
from bitsandbytes.nn import Linear4bit
# from bitsandbytes import quantize_4bit
from tqdm import tqdm
import re
import pickle
import numpy as np
import os
from config import *
import torch.nn.functional as F
from torch.cuda.amp import autocast
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

class ParameterPerturber:
    def __init__(self, model, device="cuda"):
        self.model = model
        self.device = device
        self.activation_store={}

    def find_layers(self, module, layers=(nn.Linear,), name=''):
        res = {}
        if isinstance(module, layers):
            res[name] = module
        if isinstance(module, nn.Module):
            for name1, child in module.named_children():
                res.update(self.find_layers(child, layers=layers, name=name + '.' + name1 if name else name1))
        return res

    def merge_lora_weights(self):
        """合并LoRA适配器到基础权重"""
        print("Merging LoRA weights into base model...")

        # 获取基础模型
        base_model = self._get_base_model()

        if not hasattr(base_model, 'named_modules'):
            print("Error: Base model does not support named_modules()")
            return

        merged_count = 0
        for name, module in base_model.named_modules():
            # 检查LoRA适配器是否存在
            if hasattr(module, 'lora_A') and hasattr(module, 'lora_B'):
                print(f"Merging LoRA for {name}")
                merged_count += 1

                # 获取基础权重
                base_weight = module.weight.data

                # 获取LoRA权重
                lora_A = module.lora_A.default.weight
                lora_B = module.lora_B.default.weight

                # 处理缩放因子 - 方法1：提取缩放值
                if hasattr(module, 'scaling'):
                    if isinstance(module.scaling, dict):
                        scaling_value = module.scaling.get('value', 1.0)
                    elif isinstance(module.scaling, (int, float)):
                        scaling_value = module.scaling
                    else:
                        scaling_value = 1.0
                # 方法2：使用标准LoRA公式计算
                elif hasattr(module, 'lora_alpha') and hasattr(module, 'r'):
                    scaling_value = module.lora_alpha / module.r
                else:
                    scaling_value = 1.0

                print(f"Using scaling value: {scaling_value} for layer {name}")

                # 计算LoRA增量
                delta_w = torch.matmul(lora_B, lora_A) * scaling_value

                # 合并权重
                if base_weight.is_quantized:
                    # 反量化->合并->重新量化
                    dequantized = base_weight.dequantize()
                    merged = dequantized + delta_w.to(dequantized.device)
                    module.weight.data = torch.quantize_per_tensor(
                        merged,
                        module.weight.q_scale(),
                        module.weight.q_zero_point(),
                        torch.qint8
                    )
                else:
                    module.weight.data = base_weight + delta_w.to(base_weight.device)

                # 移除LoRA适配器
                del module.lora_A
                del module.lora_B

        if merged_count == 0:
            print("Warning: No LoRA adapters found to merge")
        else:
            print(f"LoRA merging completed. Merged {merged_count} adapters.")

    def _get_base_model(self):
        """安全获取基础模型"""
        if hasattr(self, 'base_model'):
            return self.base_model

        # 尝试各种常见的封装模式
        model = self.model
        while True:
            if hasattr(model, 'model'):
                model = model.model
            elif hasattr(model, 'module'):
                model = model.module
            else:
                break

        self.base_model = model  # 缓存结果
        return model
# ================================================================================================================
    def register_activation_hooks(self, layers, activations):
        hooks = []

        def hook_fn(module, input, output):
            if isinstance(output, tuple):
                output = output[0]
            activations[module] = output.detach()  # 保存当前层的激活值

        # 处理每一层并注册钩子
        def process_layer(layer, layer_name):
            # 如果是 nn.Module 类型的层
            if isinstance(layer, nn.Module):
                if isinstance(layer, nn.ModuleList):  # 如果是 ModuleList，则遍历其中的每个子模块
                    print(f"Found ModuleList: {layer_name}, iterating through sub-modules.")
                    # 递归遍历 ModuleList 中的每个子模块
                    for sub_name, sub_layer in enumerate(layer):
                        sub_layer_name = f"{layer_name}[{sub_name}]"
                        # 确保每个子模块都是 nn.Module 类型并注册钩子
                        if isinstance(sub_layer, nn.Module):
                            #print(f"Registering hook for sub-layer: {sub_layer_name} (type: {type(sub_layer)})")
                            hook = sub_layer.register_forward_hook(hook_fn)
                            hooks.append(hook)
                        else:
                            print(f"Skipping non-Module sub-layer: {sub_layer_name} (type: {type(sub_layer)})")
                else:
                    # 普通 nn.Module 层
                    print(f"Registering hook for layer: {layer_name} (type: {type(layer)})")
                    hook = layer.register_forward_hook(hook_fn)  # 为非 ModuleList 层注册钩子
                    hooks.append(hook)
            else:
                #print(f"Warning: Found non-callable layer: {layer_name} (type: {type(layer)})")
                pass
        if isinstance(layers, dict):
            for layer_name, layer in layers.items():
                print(f"Inspecting layer: {layer_name} (type: {type(layer)})")
                process_layer(layer, layer_name)
        # 如果 layers 是列表，则逐一处理列表中的层
        elif isinstance(layers, (list, nn.ModuleList)):
            for i, layer in enumerate(layers):
                print(f"Inspecting layer: {i} (type: {type(layer)})")
                process_layer(layer, i)

        return hooks

    def prepare_calibration_input(self, model, dataloader):
        use_cache = model.config.use_cache
        model.config.use_cache = False

        layers = self.find_layers(model, layers=(nn.ModuleList, ))
        if hasattr(model, 'hf_device_map') and "model.embed_tokens" in model.hf_device_map:
            device = model.hf_device_map["model.embed_tokens"]
        else:
            device = self.device

        dtype = next(iter(model.parameters())).dtype
        batch_size = len(dataloader)
        max_position_embeddings = model.config.max_position_embeddings

        while True:
            try:
                inps = torch.zeros((16, 16, max_position_embeddings), dtype=dtype, device=device)
                break
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    torch.cuda.empty_cache()
                    if max_position_embeddings > 1:
                        max_position_embeddings = max_position_embeddings // 2
                        print(f"Reducing max_position_embeddings to {max_position_embeddings} to fit in memory.")
                    elif batch_size > 1:
                        batch_size = batch_size // 2
                        print(f"Reducing batch_size to {batch_size} to fit in memory.")
                    else:
                        raise RuntimeError("Unable to allocate memory for input tensors, even after reduction.")
                else:
                    raise e
        inps.requires_grad = False
        cache = {'i': 0}
        activations = {}

        hooks = self.register_activation_hooks(layers, activations)

        with torch.no_grad():
            for batch in dataloader:
                inputs = batch['input_ids'].to(device)
                _, seq_length = inputs.shape
                if cache['i'] < inps.size(0):
                    inps[cache['i'], :seq_length, :inputs.size(1)] = inputs
                    cache['i'] += 1
                slice_size = 4
                for start_idx in range(0, seq_length, slice_size):
                    end_idx = min(start_idx + slice_size, seq_length)
                    inp_slice = inputs[:, start_idx:end_idx]
                output = inp_slice
                for layer_name, layer in layers.items():
                    if isinstance(layer, nn.ModuleList):
                        for sub_layer_name, sub_layer in enumerate(layer):
                            if isinstance(output, tuple):
                                output = output[0]
                            if output.dim() == 2:
                                output = output.unsqueeze(-1)
                            if isinstance(sub_layer, nn.Module):
                                with autocast():
                                    output = sub_layer(output)
                            else:
                                print(f"Skipping non-callable sub-layer: {sub_layer_name}")
                    elif isinstance(layer, nn.Module):
                        print(f"Before layer {layer_name}, output shape: {output.shape}")
                        with autocast():
                            output = layer(output)
                    else:
                        print(f"Warning: Found non-callable layer: {layer_name} (type: {type(layer)})")

                torch.cuda.empty_cache()

        for hook in hooks:
            hook.remove()

        model.config.use_cache = use_cache

        return activations
# ----------------------------------------------------------------------------------------------------------
    #法1：全局剪枝：OutOfMemoryError
    #=================================================================
    def global_prune(self, dataloader, sparsity_ratio=1):
        # 准备激活数据
        activations = self.prepare_calibration_input(self.model, dataloader)
        #layers = self.find_layers(self.model, layers=(nn.Linear,))
        layers = self.find_layers(self.model.model.model.layers)

        all_metrics = []
        for name, layer in layers.items():
            subset = self.find_layers(layer)
            for sub_name, sub_layer in subset.items():
                W_metric = torch.abs(sub_layer.weight.data)
                torch.cuda.empty_cache()

                # 使用激活数据对权重重要性进行调整
                if name in activations:
                    activation_mean = torch.mean(activations[name], dim=0)
                    adjusted_metric = W_metric * activation_mean.view(-1, 1)  # 将激活均值应用于权重
                else:
                    adjusted_metric = W_metric

                all_metrics.append(adjusted_metric.view(-1))

        # 合并所有层的调整后的权重度量
        all_metrics = torch.cat(all_metrics)

        # 确定全局剪枝阈值
        threshold_index = int(all_metrics.numel() * sparsity_ratio)
        global_threshold = torch.topk(all_metrics, threshold_index, largest=False).values[-1]

        # 在每层上应用全局剪枝阈值
        for name, layer in layers.items():
            W_metric = torch.abs(layer.weight.data)

            # 使用激活数据调整权重度量
            if name in activations:
                activation_mean = torch.mean(activations[name], dim=0)
                W_metric *= activation_mean.view(-1, 1)

            # 应用全局剪枝阈值
            W_mask = W_metric >= global_threshold
            layer.weight.data[W_mask] = 0

        return self.model
#法2：分层剪枝：效果不好
    #=============================================================
    def prune_wanda(self, dataloader):
        use_cache = self.model.config.use_cache
        self.model.config.use_cache = False

        with torch.no_grad():
            # 获取激活数据
            activations = self.prepare_calibration_input(self.model, dataloader)

        sampling_ratio = 0.9

        layers = self.find_layers(self.model, layers=(nn.ModuleList,))
        for i, (name, layer) in enumerate(layers.items()):
            subset = self.find_layers(layer)
            for sub_name, sub_layer in subset.items():
                # 初始化权重指标
                W_metric = torch.abs(sub_layer.weight.data)

                # 遍历激活层，调整剪枝指标
                for act_name, act_layer in activations.items():
                    activation_mean = torch.mean(act_layer, dim=0).to(W_metric.device)

                    # 如果维度不匹配，进行修正（但不填充）
                    if activation_mean.shape[1] == W_metric.size(1):
                        W_metric[1] *= activation_mean[1]
                    else:
                        if activation_mean.shape[1] > W_metric.size(1):
                            padding_size = activation_mean.shape[1] - W_metric.size(1)
                            W_metric = F.pad(W_metric, (0, padding_size))
                        elif W_metric.size(1) > activation_mean.shape[1]:
                            padding_size = W_metric.size(1) - activation_mean.shape[1]
                            activation_mean = F.pad(activation_mean, (0, padding_size))
                        W_metric[1] *= activation_mean[1]


                num_elements = int(W_metric.numel() * sampling_ratio)
                random_indices = torch.randperm(W_metric.numel())[:num_elements]
                sampled_values = W_metric.view(-1)[random_indices]
                threshold = torch.topk(sampled_values, int(num_elements * args.sparsity_ratio), largest=False).values[-1]
                print(W_metric.shape)
                W_mask = (W_metric < threshold)
                if sub_layer.weight.data.shape != W_mask.shape:
                    print("============================")
                    min_shape = (
                        min(sub_layer.weight.data.shape[0], W_mask.shape[0]),
                        min(sub_layer.weight.data.shape[1], W_mask.shape[1]),
                    )
                    W_mask = W_mask[:min_shape[0], :min_shape[1]]
                    sub_layer.weight.data = sub_layer.weight.data[:min_shape[0], :min_shape[1]]
                sub_layer.weight.data[W_mask] = 0
                print(W_mask.shape)
        self.model.config.use_cache = use_cache
        torch.cuda.empty_cache()
        return self.model
#法3：重要度层全剪
    #===============================
    def prune_least_important_layers(self, dataloader, num_layers_to_prune=1):
        # 找到模型中的所有层
        layers = self.find_layers(self.model, layers=(nn.Linear,))

        # 计算每个层的权重范数
        layer_importances = {name: torch.norm(layer.weight.data, p=1).item() for name, layer in layers.items()}

        # 按照重要度升序排序并选择最不重要的层
        least_important_layers = sorted(layer_importances, key=layer_importances.get, reverse=True)[:num_layers_to_prune]

        # 将最不重要的层全部剪枝
        for name in least_important_layers:
            layers[name].weight.data.zero_()

        return self.model

    def prune_magnitude(self, model, prune_n=0, prune_m=0):
        layers = model.model.layers

        for i in range(len(layers)):
            layer = layers[i]
            subset = self.find_layers(layer)

            for name in subset:
                W = subset[name].weight.data
                W_metric = torch.abs(W)
                if prune_n != 0:
                    W_mask = (torch.zeros_like(W) == 1)
                    for ii in range(W_metric.shape[1]):
                        if ii % prune_m == 0:
                            tmp = W_metric[:, ii:(ii + prune_m)].float()
                            W_mask.scatter_(1, ii + torch.topk(tmp, prune_n, dim=1, largest=False)[1], True)
                else:
                    thresh = torch.sort(W_metric.flatten().cuda())[0][int(W.numel() * args.sparsity_ratio)].cpu()
                    W_mask = (W_metric <= thresh)

                W[W_mask] = 0

    def prune_wanda_sp(self, dataloader):
        use_cache = self.model.config.use_cache
        self.model.config.use_cache = False

        with torch.no_grad():
            activations = self.prepare_calibration_input(self.model, dataloader)
        layers = self.find_layers(self.model, layers=(nn.ModuleList,))

        for i, (name, layer) in enumerate(layers.items()):
            subset = self.find_layers(layer)
            for sub_name, sub_layer in subset.items():
                W_metric = torch.abs(sub_layer.weight.data)
                W_metric = W_metric.to(torch.float16)
                for act_name, act_layer in activations.items():
                    activation_mean = torch.mean(act_layer, dim=0).to(W_metric.device)

                    if activation_mean.shape[1] == W_metric.size(1):
                        W_metric[1] *= activation_mean[0]
                    elif activation_mean.shape[1] > W_metric.size(1):
                        activation_mean = activation_mean[:, :W_metric.size(1)]
                        W_metric[1] *= activation_mean[0]
                    elif W_metric.size(1) > activation_mean.shape[1]:
                        W_metric = W_metric[:, :activation_mean.shape[1]]
                        W_metric[1] *= activation_mean[0]

                pruning_index = int(W_metric.numel() * args.pruning_ratio)
                pruning_index = min(pruning_index, W_metric.numel() - 1)
                sorted_indices = torch.sort(W_metric.flatten(), descending=True)[0]
                thresh = sorted_indices[pruning_index]
                W_mask = (W_metric > thresh).to(sub_layer.weight.device)

                if sub_layer.weight.data.shape != W_mask.shape:
                    min_shape = (
                        min(sub_layer.weight.data.shape[0], W_mask.shape[0]),
                        min(sub_layer.weight.data.shape[1], W_mask.shape[1]),
                    )
                    W_mask = W_mask[:min_shape[0], :min_shape[1]]
                    sub_layer.weight.data = sub_layer.weight.data[:min_shape[0], :min_shape[1]]

                sub_layer.weight.data[W_mask] = 0

        self.model.config.use_cache = use_cache
        torch.cuda.empty_cache()
        return self.model

    def prune_wanda_sp_new(self, dataloader):
        use_cache = self.model.config.use_cache
        self.model.config.use_cache = False

        with torch.no_grad():
            activations = self.prepare_calibration_input(self.model, dataloader)
        layers = self.find_layers(self.model, layers=(nn.ModuleList,))

        for i, (name, layer) in enumerate(layers.items()):
            subset = self.find_layers(layer)
            for sub_name, sub_layer in subset.items():
                original_device = sub_layer.weight.data.device
                if sub_layer.weight.is_quantized:
                    # 获取量化参数
                    scale = sub_layer.weight.q_scale().item()
                    zero_point = sub_layer.weight.q_zero_point().item()
                    weight_dequantized = sub_layer.weight.dequantize()
                else:
                    # 如果不是量化权重，直接使用
                    scale = 1.0
                    zero_point = 0
                    weight_dequantized = sub_layer.weight.data.clone()
                original_shape = weight_dequantized.shape
                W_metric = torch.abs(weight_dequantized).to(torch.float16)
                if sub_name in activations:
                    act_layer = activations[sub_name]

                    if act_layer.dim() == 3:
                        act_layer = act_layer.view(-1, act_layer.size(-1))

                    # 计算每个特征的平均激活值 [hidden_size]
                    activation_mean = torch.mean(act_layer, dim=0).to(W_metric.device)

                    # 确保维度匹配
                    if activation_mean.size(0) != W_metric.size(1):
                        min_dim = min(activation_mean.size(0), W_metric.size(1))
                        activation_mean = activation_mean[:min_dim]
                        W_metric = W_metric[:, :min_dim]

                    # 正确的广播乘法
                    W_metric = W_metric * activation_mean.reshape(1, -1)

                    # 确保W_metric与原始权重形状一致
                if W_metric.shape != original_shape:
                    # 如果形状不匹配，重新创建与原始权重相同形状的W_metric
                    new_W_metric = torch.zeros(original_shape, device=W_metric.device, dtype=W_metric.dtype)

                    # 将计算的部分复制到新张量中
                    min_rows = min(original_shape[0], W_metric.shape[0])
                    min_cols = min(original_shape[1], W_metric.shape[1])
                    new_W_metric[:min_rows, :min_cols] = W_metric[:min_rows, :min_cols]

                    # 对于未覆盖的部分，使用原始权重的绝对值
                    if min_rows < original_shape[0]:
                        new_W_metric[min_rows:, :] = torch.abs(weight_dequantized[min_rows:, :])
                    if min_cols < original_shape[1]:
                        new_W_metric[:, min_cols:] = torch.abs(weight_dequantized[:, min_cols:])

                    W_metric = new_W_metric

                    # 计算阈值和掩码
                total_elements = W_metric.numel()
                pruning_num = int(total_elements * args.pruning_ratio)
                pruning_num = min(pruning_num, total_elements - 1)

                if pruning_num > 0:
                    # 找到阈值
                    flat_metric = W_metric.flatten()
                    sorted_vals, _ = torch.sort(flat_metric, descending=True)
                    thresh = sorted_vals[pruning_num]
                    W_mask = (W_metric > thresh)
                else:
                    W_mask = torch.ones_like(W_metric, dtype=torch.bool)

                weight_dequantized[W_mask] = 0

                # 重新量化处理
                if sub_layer.weight.is_quantized:
                    # 移回CPU进行量化
                    weight_dequantized_cpu = weight_dequantized.cpu()

                    # 重新量化
                    quantized_weight = torch.quantize_per_tensor(
                        weight_dequantized_cpu,
                        scale=scale,
                        zero_point=zero_point,
                        dtype=torch.qint8
                    )

                    # 移回原设备
                    sub_layer.weight.data = quantized_weight.to(original_device)
                else:
                    # 如果不是量化权重，直接赋值
                    sub_layer.weight.data = weight_dequantized.to(original_device)

        self.model.config.use_cache = use_cache
        torch.cuda.empty_cache()
        return self.model

    def prune_wanda_new(self, dataloader):
        # Step 1: 合并LoRA权重到基础模型
        self.merge_lora_weights()

        self.model.config.use_cache = False

        # Step 2: 获取校准数据（使用新的激活收集方法）
        with torch.no_grad():
            activations = self.prepare_calibration_input(self.model, dataloader)

        # Step 3: 使用新的层定位方法
        layers = self.find_layers()

        # 打印检测到的层用于调试
        print(f"Detected {len(layers)} layers for pruning:")
        for name in layers.keys():
            print(f" - {name}")

        # Step 4: 进行剪枝
        for i, (name, layer) in enumerate(layers.items()):
            print(f"\nPruning layer: {name}")

            # 获取权重
            if hasattr(layer, 'weight') and layer.weight is not None:
                if layer.weight.is_quantized:
                    scale = layer.weight.q_scale()
                    zero_point = layer.weight.q_zero_point()
                    weight_dequantized = layer.weight.dequantize()
                else:
                    weight_dequantized = layer.weight.data.clone()
            else:
                print(f"Skipping {name}: No weight parameter")
                continue

            # 检查激活是否可用
            if name not in activations:
                print(f"Skipping {name}: No activation data")
                continue

            act_layer = activations[name]
            original_device = weight_dequantized.device
            original_shape = weight_dequantized.shape

            # 处理3D激活 (batch, seq, features)
            if act_layer.dim() == 3:
                act_layer = act_layer.view(-1, act_layer.size(-1))

            # 维度验证和修复
            if act_layer.size(-1) != original_shape[1]:
                print(f"Dimension mismatch! Act: {act_layer.shape}, Weight: {original_shape}")
                if act_layer.size(-1) == original_shape[0]:  # 常见转置错误
                    print("Applying transpose fix")
                    act_layer = act_layer.t()
                else:
                    print(f"Cannot resolve mismatch for {name}, skipping")
                    continue
            else:
                print(f"Dimension match: Act={act_layer.shape}, Weight={original_shape}")

            # 正确的Wanda重要性计算
            with torch.no_grad():
                # 使用L2范数替代平均值
                activation_norm = torch.norm(act_layer, p=2, dim=0)
                W_abs = torch.abs(weight_dequantized)
                W_metric = W_abs * activation_norm.unsqueeze(0)

                # 分层自适应剪枝率
                layer_pruning_ratio = self.get_adaptive_ratio(name, self.args.pruning_ratio)
                print(f"Using adaptive pruning ratio: {layer_pruning_ratio:.2f} for layer {name}")

                # 结构化剪枝（按神经元/列）
                column_importance = torch.mean(W_metric, dim=0)
                sorted_vals, sorted_indices = torch.sort(column_importance, descending=True)
                thresh_idx = max(1, int(column_importance.numel() * layer_pruning_ratio))
                thresh = sorted_vals[thresh_idx]
                W_mask = (column_importance > thresh).unsqueeze(0)

                # 应用剪枝
                weight_pruned = weight_dequantized * W_mask.float().to(original_device)

            # 重新量化或更新权重
            if hasattr(layer.weight, 'is_quantized') and layer.weight.is_quantized:
                # 重新校准量化参数
                new_min = torch.min(weight_pruned)
                new_max = torch.max(weight_pruned)
                new_scale = (new_max - new_min) / 255
                new_zero_point = torch.clamp(torch.round(-new_min / new_scale), 0, 255).int()

                # 量化处理
                quantized_weight = torch.quantize_per_tensor(
                    weight_pruned.cpu(),
                    scale=new_scale.item(),
                    zero_point=new_zero_point.item(),
                    dtype=torch.qint8
                )
                layer.weight.data = quantized_weight.to(original_device)
                print(f"Re-quantized layer {name} with new scale={new_scale:.4f}")
            else:
                layer.weight.data = weight_pruned.to(original_device)
                print(f"Updated layer {name} weights")

            # 计算稀疏度
            sparsity = 1.0 - (W_mask.sum().item() / W_mask.numel())
            print(f"Layer {name} sparsity: {sparsity * 100:.2f}%")

        self.model.config.use_cache = True
        torch.cuda.empty_cache()
        print("Pruning completed successfully!")
        return self.model

    # 新增：分层自适应剪枝率
    def get_adaptive_ratio(self, layer_name, base_ratio):
        if "attention" in layer_name:
            return base_ratio * 0.7  # 减少注意力层剪枝强度
        elif "output" in layer_name:
            return base_ratio * 0.5  # 输出层更保守
        return base_ratio
#==================================================================================
#==================================================================================
    def parse_layer_name(self, module) -> str:
        """直接返回模块的完整路径名（如 'LlamaDecoderLayer_self_attn_q_proj'）"""
        if hasattr(module, 'name'):
            return module.name.replace('.', '_')  # 替换点号为下划线
        else:
            return module.__class__.__name__

    def sanitize_filename(self, name: str) -> str:
        """清理文件名并保留关键子模块名（如 'q_proj'）"""
        # 匹配目标子模块名（支持任意位置）
        submodule_match = re.search(r'(q_proj|k_proj|v_proj|gate_proj|up_proj|down_proj)', name)
        if submodule_match:
            key_part = submodule_match.group(1)
            # 提取包含子模块名的部分（如 'self_attn_q_proj'）
            parts = name.split('_')
            if key_part in parts:
                idx = parts.index(key_part)
                start_idx = max(0, idx - 2)  # 保留前两级父模块名
                key_section = '_'.join(parts[start_idx:idx + 1])
                return re.sub(r'[^\w\-]', '_', key_section)[:50]
        # 默认返回清理后的名称
        return re.sub(r'[^\w\-]', '_', name)[:50]

    def visualize_heatmaps(self, dataloader):
        activations = self.prepare_calibration_input(self.model, dataloader)
        save_dir = "./activation_maps"
        os.makedirs(save_dir, exist_ok=True)

        # 建立模块对象到路径名的映射
        module_path_map = {}
        for name, module in self.model.named_modules():
            module_path_map[module] = name

        layer_counter = {}

        for module, acts in activations.items():
            # 获取模块的完整路径名
            clean_name = module_path_map.get(module, "unknown_module")
            clean_name = clean_name.replace('.', '_')  # 替换点号为下划线

            # 提取关键子模块名（如 q_proj）
            safe_name = self.sanitize_filename(clean_name)

            # 处理重复名称
            if safe_name in layer_counter:
                layer_counter[safe_name] += 1
                safe_name = f"{safe_name}_{layer_counter[safe_name]}"
            else:
                layer_counter[safe_name] = 0

            # 保存激活值（同原代码）
            acts_np = acts.detach().cpu().numpy()
            sample_idx = 0
            acts_sample = acts_np[sample_idx]

            if acts_sample.ndim == 2:
                heatmap_data = acts_sample[:, :1024].reshape(-1)
                side_len = int(np.sqrt(len(heatmap_data)))
                heatmap_data = heatmap_data[:side_len ** 2].reshape(side_len, side_len)
                heatmap_data = (heatmap_data - np.min(heatmap_data)) / (
                        np.max(heatmap_data) - np.min(heatmap_data) + 1e-8)
                np.save(os.path.join(save_dir, f"{safe_name}.npy"), heatmap_data)