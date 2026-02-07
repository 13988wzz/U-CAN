import re
import torch
from collections import defaultdict


class ModuleHeatmapAnalyzer:
    def __init__(self, model, privacy_data, sample_ratio=0.05):
        self.model = model
        self.privacy_data = privacy_data
        self.sample_ratio = sample_ratio

    def _match_modules(self, patterns):
        """通配符匹配模块"""
        matched = []
        for name, _ in self.model.named_parameters():
            for pattern in patterns:
                if re.fullmatch(pattern.replace("*", ".*"), name):
                    matched.append(name)
                    break
        return matched

    def _extract_params(self, module_names):
        """提取指定模块参数"""
        params = []
        for name in module_names:
            param = self.model.get_parameter(name)
            params.append(param.flatten())
        return torch.cat(params)

    def compute_module_mi(self):
        """分模块计算MI热力图数据"""
        heatmaps = defaultdict(dict)

        for category, patterns in MODULE_CATEGORIES.items():
            modules = self._match_modules(patterns)
            if not modules:
                continue

            # 提取全部分类参数
            all_params = self._extract_params(modules)

            # 分层计算（针对层结构）
            if "layers" in patterns[0]:
                for layer_idx in range(32):  # 假设32层
                    layer_params = self._extract_params(
                        [name for name in modules if f"layers.{layer_idx}." in name]
                    )
                    sampled = layer_params[
                        torch.randperm(len(layer_params))[:int(len(layer_params) * self.sample_ratio)]
                    mi = self._compute_mi(sampled)
                    heatmaps[category][layer_idx] = mi
                    else:
                    sampled = all_params[torch.randperm(len(all_params))[:int(len(all_params) * self.sample_ratio)]
                    mi = self._compute_mi(sampled)
                    heatmaps[category] = mi

        return heatmaps

    def _compute_mi(self, params):
        """计算单组参数的MI上界"""
        with torch.no_grad():
            recon = self.mi_encoder(params.unsqueeze(0))
            loss = torch.nn.functional.mse_loss(recon, self.privacy_data)
            return -loss.item()