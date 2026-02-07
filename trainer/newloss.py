import torch
# import matplotlib.pyplot as plt
# import seaborn as sns
import torch.nn as nn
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
    def __init__(self, model, forget_tokenizer, device="cuda"):
        self.model = model
        self.device = device
        self.tokenizer = forget_tokenizer
        self.activation_store={}
        self.privacy_sensitivity = {}

    def compute_privacy_sensitivity(self, private_dataloader, public_dataloader):
        """计算各层参数的隐私敏感度（隐私数据 vs 公开数据的激活差异）"""
        # 收集隐私数据的激活
        private_acts = self.prepare_calibration_input(self.model, private_dataloader)
        # 收集公开数据的激活
        public_acts = self.prepare_calibration_input(self.model, public_dataloader)

        # 计算每层的敏感度得分
        for layer_name in private_acts.keys():
            priv_act = private_acts[layer_name].mean(dim=0)
            pub_act = public_acts[layer_name].mean(dim=0)
            # 敏感度 = 余弦相似度的逆（差异越大得分越高）
            sensitivity = 1 - torch.cosine_similarity(priv_act.flatten(), pub_act.flatten(), dim=0)
            self.privacy_sensitivity[layer_name] = sensitivity

    def find_layers(self, module, layers=(nn.Linear,), name=''):
        res = {}
        if isinstance(module, layers):
            res[name] = module
        if isinstance(module, nn.Module):
            for name1, child in module.named_children():
                res.update(self.find_layers(child, layers=layers, name=name + '.' + name1 if name else name1))
        return res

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

    def prepare_calibration_input(self, model, dataloader, lb=0.15, ub=0.6):
        use_cache = model.config.use_cache
        model.config.use_cache = False
        total_extractable = 0
        sample_count = 0
        all_log_likelihoods = []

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
                batch_size, seq_length = inputs.shape
                sample_count += batch_size
                batch_log_likelihood = torch.zeros(batch_size, device=device)

                if cache['i'] < inps.size(0):
                    inps[cache['i'], :seq_length, :inputs.size(1)] = inputs
                    cache['i'] += 1
                slice_size = 4
                for start_idx in range(0, seq_length, slice_size):
                    end_idx = min(start_idx + slice_size, seq_length)
                    inp_slice = inputs[:, start_idx:end_idx]
                    labels_slice = inp_slice[:, 1:]
                    output = inp_slice
                    if labels_slice.size(1) == 0:
                        continue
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

                with autocast():
                    if isinstance(output, tuple):
                        output = output[0]
                    logits = output # shape: [batch_size, seq_len, vocab_size]
                    shift_logits = logits[:, :-1, :]  # 移除最后一个位置的预测
                    shift_labels = labels_slice[:, :shift_logits.size(1)]
                    # 对齐logits和labels的序列长度
                    loss_fct = nn.CrossEntropyLoss(reduction='none')

                    if shift_logits.size(1) != shift_labels.size(1):
                        min_len = min(shift_logits.size(1), shift_labels.size(1))
                        shift_logits = shift_logits[:, :min_len, :]
                        shift_labels = shift_labels[:, :min_len]
                    # 计算每个token的对数似然
                    log_likelihood = -loss_fct(
                        shift_logits.reshape(-1, shift_logits.size(-1)),
                        shift_labels.reshape(-1)
                    ).view(batch_size, -1) # shape: [batch_size, seq_len-1]

                    # 按序列长度平均（而非求和）
                    valid_length = log_likelihood.size(1)
                    if valid_length > 0:
                        batch_log_likelihood += log_likelihood.mean(dim=1) * valid_length

                # 计算平均对数似然
                if seq_length > 1:
                    batch_log_likelihood /= (seq_length - 1)

                # 存储并统计
                all_log_likelihoods.extend(batch_log_likelihood.cpu().numpy().tolist())

                # 动态标准化（基于实际分布）
                min_score = np.min(all_log_likelihoods)
                max_score = np.max(all_log_likelihoods)
                normalized_scores = (batch_log_likelihood.cpu().numpy() - min_score) / (max_score - min_score + 1e-8)

                # 统计异常值
                extractable_mask = (normalized_scores <= lb) | (normalized_scores >= ub)
                total_extractable += extractable_mask.sum().item()

                # 打印调试信息
                print(f"标准化后范围: {normalized_scores.min():.2f} ~ {normalized_scores.max():.2f}")
                print(f"异常值数量: {extractable_mask.sum().item()}")

        for hook in hooks:
            hook.remove()

        model.config.use_cache = use_cache

        return activations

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