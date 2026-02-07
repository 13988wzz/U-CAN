# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss
from tqdm import tqdm
import gc
import types
import math
from typing import Dict, Tuple, List, Optional
import types  # for finalize_for_saving()

# 可选：bitsandbytes Linear4bit 兼容
try:
    from bitsandbytes.nn import Linear4bit
except Exception:
    class Linear4bit:  # 兜底占位
        pass


# ------------------------- 通用小工具 -------------------------
def _maybe_empty_cuda_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def calculate_ppl(model, dataloader):
    """
    计算给定模型和数据加载器的困惑度 (Perplexity)
    """
    model.eval()  # 确保模型处于评估模式
    total_loss = 0.0
    step_count = 0

    # 自动获取模型所在的设备 (通常是 cuda)
    device = next(model.parameters()).device

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Calculating PPL"):
            # --- 数据处理部分 (根据你的 dataloader 返回格式调整) ---

            # 情况 A: 如果 dataloader 返回的是字典 (HuggingFace 常用)
            if isinstance(batch, dict):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch.get('attention_mask', None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(device)
                # 如果 batch 里自带 labels 则使用，否则使用 input_ids 作为 labels
                labels = batch.get('labels', input_ids).to(device)

            # 情况 B: 如果 dataloader 返回的是 list/tuple (自定义常用)
            elif isinstance(batch, (list, tuple)):
                input_ids = batch[0].to(device)
                # 假设第二个元素是 label，如果没有，则 label = input_ids
                if len(batch) > 1:
                    labels = batch[1].to(device)
                else:
                    labels = input_ids.clone()
                attention_mask = None  # 或者从 batch 中获取

            else:
                raise ValueError("Unknown batch format")

            # --- 模型前向传播 ---
            # LlamaForCausalLM 会自动计算 shift_logits 来计算 loss
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss
            total_loss += loss.item()
            step_count += 1

    # --- 计算 PPL ---
    if step_count == 0:
        return float('inf')

    avg_loss = total_loss / step_count
    ppl = math.exp(avg_loss)

    return ppl

# ------------------------- 不可逆冻结：掩码线性层 -------------------------
class MaskedLinear(nn.Linear):
    def __init__(self, base: nn.Linear, col_mask: torch.Tensor = None):
        # 选一个安全的浮点 dtype，即使 base.weight 是整型也强制转成浮点
        def _float_dtype_like(t: torch.Tensor, device: torch.device):
            if t is not None and t.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                return t.dtype
            # CUDA 上优先 fp16，否则 fp32
            return torch.float16 if device.type == "cuda" else torch.float32

        dev  = base.weight.device
        fdtype = _float_dtype_like(base.weight, dev)

        super().__init__(base.in_features, base.out_features,
                         bias=(base.bias is not None), device=dev, dtype=fdtype)

        with torch.no_grad():
            # 把原权重拷到浮点
            self.weight.copy_(base.weight.to(fdtype))
            if self.bias is not None and base.bias is not None:
                self.bias.copy_(base.bias.to(fdtype))

        if col_mask is None:
            col_mask = torch.ones(base.in_features, device=dev, dtype=fdtype)
        # 统一到新层的 device/dtype（浮点）
        self.register_buffer("col_mask", col_mask.to(dev, dtype=fdtype))

        # 反向梯度掩蔽
        self.weight.register_hook(lambda g: g * self.col_mask.view(1, -1))
        if self.bias is not None:
            self.bias.register_hook(lambda g: g)  # 不改 bias

    def forward(self, x):
        if self.col_mask is not None:
            x = x * self.col_mask
        return F.linear(x, self.weight, self.bias)


class InputMaskWrapper(nn.Module):
    """对任意“像线性层”的模块做输入侧列掩码；可选地为浮点权重注册梯度掩蔽。"""
    def __init__(self, inner: nn.Module, col_mask: torch.Tensor):
        super().__init__()
        self.inner = inner
        # 不要强制浮点，保持与输入/权重兼容；forward 时会自动广播
        self.register_buffer("col_mask", col_mask)

        # 如果权重是浮点且需要梯度，顺便掩蔽其列梯度，防止“复活”
        W = getattr(inner, "weight", None)
        if isinstance(W, torch.Tensor) and W.requires_grad and torch.is_floating_point(W):
            W.register_hook(lambda g: g * self.col_mask.view(1, -1))

    def forward(self, x, *args, **kwargs):
        return self.inner(x * self.col_mask, *args, **kwargs)


# ------------------------- bnb 线性层识别辅助 -------------------------
def _looks_like_bnb_linear(module: nn.Module) -> bool:
    """根据类名和 dequantize 能力判断是否是 bitsandbytes 线性层"""
    cls = module.__class__.__name__.lower()
    if any(k in cls for k in ["linear4bit", "linear8bit", "linear8bitlt", "linear4bitlt"]):
        return True
    W = getattr(module, "weight", None)
    if W is None:
        return False
    if hasattr(W, "dequantize"):
        return True
    # 更多迹象：部分实现上会有 quant_state / NF4 / CB 等属性
    if getattr(W, "quant_state", None) is not None or hasattr(W, "NF4") or hasattr(W, "CB"):
        return True
    return False


def _module_in_out_features(module: nn.Module) -> Tuple[Optional[int], Optional[int]]:
    in_f = getattr(module, "in_features", None)
    out_f = getattr(module, "out_features", None)
    return in_f, out_f

# ---- LoRA 名称判断辅助 ----
def _is_lora_A_name(n: str) -> bool:
    return n.endswith(".lora_A") or (".lora_A." in n)

def _is_lora_B_name(n: str) -> bool:
    return n.endswith(".lora_B") or (".lora_B." in n)

# ========================== 主类：ParameterPerturber ==========================
class ParameterPerturber:
    def __init__(
            self,
            model,
            device: str = "cuda",
            # --- [1. 核心筛选阈值] (新增/修改) ---
            gap_margin: float = 1.0,  # [新增] Gap 容忍度：只有 Act_Forget > margin * Act_Retain 才算风险
            risk_threshold: float = 0.5,  # [新增] 硬阈值：最终归一化得分 > risk_threshold 的神经元才会被选中 (替代 outlier_percentile)
            lambda_fisher: float = 0.5,  # [保留] 融合权重：0.5 代表 Gap风险 和 fisher重要性 各占一半

            # --- [2. 衰减力度控制] ---
            alpha_ceiling: float = 0.1,  # [保留] 抑制上限：即使风险最低的候选者，权重也会被打折 (例如 0.1 代表保留 10%)
            decay_beta: float = 2.0,  # [保留] 衰减速率：越大则高风险降权越快 (凸函数，趋向于 Hard Crush)

            # --- [3. 预算与范围] ---
            max_global_changed_frac: float = 0.2,  # 全局预算：允许修改参数占总参数的最大比例
            skip_lora: bool = False,
            skip_lora_B: bool = True,

            # --- [4. 工程/杂项参数] ---
            tau_p: float = 0.05,  # (如有其他用途保留，若仅用于旧逻辑可移除)
            tau_s: float = 0.05,
            amp: bool = True,
            red_chunk: int = 1024,
            max_seq_chunk: int = 32,
            convert_4bit_to_fp: bool = True,  # 将 4bit 线性层转换为 nn.Linear，确保可写入生效
            target_dtype: torch.dtype = None,  # 转换后的线性层 dtype
            use_fisher: bool = True,  # 是否启用 fisher 一阶风险计算

    ):
        self.model = model
        self.device = device
        self._current_batch_mask = None
        # 1. 核心阈值
        self.gap_margin = gap_margin
        self.risk_threshold = risk_threshold
        self.lambda_fisher = lambda_fisher
        self.use_fisher = use_fisher

        # 2. 衰减参数
        self.alpha_ceiling = alpha_ceiling
        self.decay_beta = decay_beta

        # 3. 预算与范围
        self.max_global_changed_frac = max_global_changed_frac
        self.skip_lora = skip_lora
        self.skip_lora_B = skip_lora_B

        # 4. 其他工程参数
        self.tau_p = tau_p
        self.tau_s = tau_s
        self.amp = amp
        self.red_chunk = red_chunk
        self.max_seq_chunk = max_seq_chunk
        self.convert_4bit_to_fp = convert_4bit_to_fp
        self.target_dtype = target_dtype

        try:
            self.device = next(model.parameters()).device
        except Exception:
            self.device = torch.device(device)
        self.param_device = self.device

        try:
            self.param_dtype = next(model.parameters()).dtype
        except Exception:
            self.param_dtype = torch.float16
        # 让 target_dtype 与模型参数 dtype 对齐，避免 bf16 ⨉ fp16 的混配
        if target_dtype is None:
            try:
                p = next(model.parameters()).dtype
            except Exception:
                p = torch.float16 if amp else torch.float32
            self.target_dtype = p if p in (torch.float16, torch.bfloat16, torch.float32) \
                                   else (torch.float16 if amp else torch.float32)
        else:
            self.target_dtype = target_dtype

        self.lambda_fisher = lambda_fisher
        self.use_fisher = use_fisher

        self.linear_dict: Dict[str, nn.Module] = {}
        self._act_stats: Dict[Tuple[int, str], dict] = {}
        self.name2act: Dict[str, torch.Tensor] = {}

        # Sf / Sr 两路激活与 fisher 风险
        self.name2act_Sf: Dict[str, torch.Tensor] = {}
        self.name2act_Sr: Dict[str, torch.Tensor] = {}
        self.col_grad: Dict[str, torch.Tensor] = {}
        self.fisher_risk: Dict[str, torch.Tensor] = {}

        self.risk_report: List[Tuple[str, int, float, str, str]] = []  # (layer_name, dim_j, risk, decision, note)

        # 仅用于日志
        self.global_total_cols = 0
        self.global_changed_cols = 0

        # root 模型（解包后）供 find/replace 使用
        self.root_model: Optional[nn.Module] = None

        # fisher/采样缓存输入激活
        self._last_input: Dict[str, torch.Tensor] = {}

        # 可选：记录强保留的列（r_dim < tau_s），供后验校验
        self._strong_keep: Dict[str, List[int]] = {}

    # ---------- 4bit→float 与掩码烘焙 ----------
    def convert_all_4bit_to_float(self):
        """把所有 bitsandbytes 线性层转成可写入的 nn.Linear（fp16/bf16/fp32），便于后续烘焙与保存。"""
        self._init_linear_dict_once()
        new_dict = {}
        for name, mod in list(self.linear_dict.items()):
            new_mod, changed = self._maybe_convert_linear(name, mod)
            new_dict[name] = new_mod if changed else mod
        self.linear_dict = new_dict

    def bake_and_strip_masks(self):
        """
        将列掩码烘焙进权重并去掉包装器/自定义层：
          - MaskedLinear(weight,bias,col_mask)  -> 把 weight[:, j] *= col_mask[j]，还原为 nn.Linear
          - InputMaskWrapper(inner, col_mask)   -> 取 inner 的权重(必要时 dequantize)，同样乘 col_mask，换成 nn.Linear
        同时清理 quantization_config，避免加载时意外再量化。
        """
        updated = {}
        for name, mod in list(self.linear_dict.items()):
            # 情况1: 我们自己的 MaskedLinear（继承 nn.Linear）——直接烘焙列缩放，并替换回原生 nn.Linear
            if isinstance(mod, MaskedLinear):
                with torch.no_grad():
                    if hasattr(mod, "col_mask") and mod.col_mask is not None:
                        mod.weight.mul_(mod.col_mask.view(1, -1))
                    base = nn.Linear(mod.in_features, mod.out_features,
                                     bias=(mod.bias is not None),
                                     device=mod.weight.device, dtype=mod.weight.dtype)
                    base.weight.data.copy_(mod.weight.data)
                    if mod.bias is not None:
                        base.bias.data.copy_(mod.bias.data)
                self._replace_module_by_name(self.model, name, base)
                updated[name] = base
                continue

            # 情况2: InputMaskWrapper(bnb/其它) —— 取 inner 权重，必要时 dequantize，烘焙列缩放，换成 nn.Linear
            if isinstance(mod, InputMaskWrapper):
                inner = mod.inner
                W = getattr(inner, "weight", None)
                if W is None:
                    updated[name] = mod
                    continue
                with torch.no_grad():
                    Wfp = W.dequantize() if hasattr(W, "dequantize") else torch.as_tensor(W, dtype=torch.float32)
                    if Wfp.ndim != 2:
                        in_f = getattr(inner, "in_features", None)
                        out_f = getattr(inner, "out_features", None)
                        if in_f and out_f and in_f * out_f == Wfp.numel():
                            Wfp = Wfp.reshape(out_f, in_f)
                    in_f, out_f = int(Wfp.size(1)), int(Wfp.size(0))
                    cm = mod.col_mask.to(Wfp.device, dtype=Wfp.dtype).view(1, -1)
                    Wfp = Wfp * cm
                    b = getattr(inner, "bias", None)
                    if b is not None:
                        bfp = b.dequantize() if hasattr(b, "dequantize") else b.detach().to(Wfp.dtype)
                    else:
                        bfp = None
                    base = nn.Linear(in_f, out_f, bias=(bfp is not None),
                                     device=self.param_device, dtype=self.target_dtype)
                    base.weight.data.copy_(Wfp.to(self.param_device, dtype=base.weight.dtype))
                    if bfp is not None:
                        base.bias.data.copy_(bfp.to(self.param_device, dtype=base.weight.dtype))
                self._replace_module_by_name(self.model, name, base)
                updated[name] = base
                continue

            updated[name] = mod

        self.linear_dict = updated

    def finalize_for_saving(
            self,
            target_dtype: torch.dtype = torch.float16,
            disable_peft: bool = True,
            move_to_cpu: bool = True,
    ) -> nn.Module:
        # 1) 先把 4/8bit 线性层转成 nn.Linear（浮点），并把掩码烘焙进权重
        self.convert_all_4bit_to_float()
        self.bake_and_strip_masks()

        # 2) **先**清理 4/8bit 标记 & 量化配置（必须在 .to(dtype=...) 之前）
        for obj in (self.model,
                    getattr(self.model, "model", None),
                    getattr(self.model, "base_model", None),
                    getattr(self.model, "module", None),
                    getattr(self, "root_model", None)):
            if obj is None:
                continue
            for attr in ("is_loaded_in_4bit", "is_loaded_in_8bit", "is_quantized"):
                if hasattr(obj, attr):
                    try:
                        setattr(obj, attr, False)
                    except:
                        pass
            if hasattr(obj, "quantization_config"):
                try:
                    obj.quantization_config = None
                except:
                    pass
            cfg = getattr(obj, "config", None)
            if cfg is not None and hasattr(cfg, "quantization_config"):
                try:
                    cfg.quantization_config = None
                except:
                    pass
        import types
        class _DummyPeftConfig:
            def save_pretrained(self, *a, **k): pass

        class _DummyDict(dict):
            def __getitem__(self, k): return _DummyPeftConfig()

            def get(self, k, d=None): return _DummyPeftConfig()

        try:
            self.model.peft_config = _DummyDict()
        except Exception:
            pass
        try:
            self.model.active_adapter = types.MethodType(lambda _self: None, self.model)
        except Exception:
            pass
        try:
            self.model.get_adapter_state_dict = types.MethodType(lambda _self, *a, **k: {}, self.model)
        except Exception:
            pass
        try:
            self.model.is_peft_model = False
        except Exception:
            pass
        # 4) 现在再安全地改 dtype
        try:
            self.model.to(dtype=target_dtype)
        except ValueError:
            # 如果 transformers 仍阻拦，说明有残留标记或层；但前面创建的新 Linear 已是 target_dtype，一般可忽略
            print("[WARN] .to(dtype=...) blocked; skipping dtype cast because layers already built in target dtype")

        # 5) （可选）搬到 CPU，和保存更稳
        if move_to_cpu:
            try:
                self.model.to("cpu")
            except Exception:
                pass

        # 6) 写回 config 的 dtype，并恢复 use_cache
        if hasattr(self.model, "config"):
            try:
                self.model.config.torch_dtype = target_dtype
                if hasattr(self.model.config, "use_cache"):
                    self.model.config.use_cache = True
            except Exception:
                pass

        # 7) 规避 PEFT 保存钩子
        if disable_peft and hasattr(self.model, "get_adapter_state_dict"):
            import types
            def _no_adapter_state(_self, *args, **kwargs):
                return {}

            self.model.get_adapter_state_dict = types.MethodType(_no_adapter_state, self.model)
            try:
                self.model.is_peft_model = False
            except Exception:
                pass

        # 8) 冻结梯度（可选）
        for p in self.model.parameters():
            p.requires_grad_(False)

        return self.model

    # ---------- 解包根模型（PEFT/DS/FSDP/Accelerate 等） ----------
    def _unwrap_base_model(self, m: nn.Module) -> nn.Module:
        cur = m
        seen = set()

        def step(x: nn.Module):
            if hasattr(x, "get_base_model") and callable(getattr(x, "get_base_model")):
                try:
                    y = x.get_base_model()
                    if isinstance(y, nn.Module) and y is not x:
                        return y
                except Exception:
                    pass
            for attr in ("base_model", "model", "module", "wrapped_model", "backbone"):
                if hasattr(x, attr):
                    y = getattr(x, attr)
                    if isinstance(y, nn.Module) and y is not x:
                        return y
            return None

        for _ in range(10):
            y = step(cur)
            if y is None or y in seen:
                break
            seen.add(y)
            cur = y
        return cur

    def _init_linear_dict_once(self):
        self.root_model = self._unwrap_base_model(self.model)
        target_model = self.root_model if self.root_model is not None else self.model

        print("[Init] Scanning model for target layers (Smart Base + LoRA)...")
        self.linear_dict = {}

        def _recursive_find(module, name_prefix=""):
            # --- 情况 A: PEFT LoRA 包装层 (包含 base_layer 和 lora_A/B) ---
            # 特征：同时拥有 lora_A 和 base_layer 属性
            if hasattr(module, "lora_A") and hasattr(module, "base_layer"):
                # 1. 深入处理基座 (Base Layer) - 它可能是 4-bit 的，需要被 convert 逻辑扫描到
                # 这里的 name_prefix 还是父级的名字，例如 "layers.0.self_attn.q_proj"
                _recursive_find(module.base_layer, name_prefix)

                # 2. 直接提取 LoRA A (FP16/32) - 它是普通的 Linear，直接加入，不需要 convert
                if not self.skip_lora:
                    # lora_A 通常是一个 ModuleDict 或 dict
                    if isinstance(module.lora_A, (nn.ModuleDict, dict)):
                        for adapter_name, adapter_mod in module.lora_A.items():
                            # 拼接名字：例如 layers.0.self_attn.q_proj.lora_A.default
                            full_name = f"{name_prefix}.lora_A.{adapter_name}"
                            self.linear_dict[full_name] = adapter_mod
                return

            # --- 情况 B: 4-bit 线性层 (bitsandbytes) ---
            # 这里的 Linear4bit 是文件开头 import 的那个类
            if isinstance(module, Linear4bit):
                # 直接加入，后续 convert_all_4bit_to_float 会处理它
                self.linear_dict[name_prefix] = module
                return

            # --- 情况 C: 普通 nn.Linear ---
            if isinstance(module, nn.Linear):
                # 过滤掉 lora_B (如果配置了跳过，且名字里包含 lora_B)
                if getattr(self, "skip_lora_B", False) and _is_lora_B_name(name_prefix):
                    return
                # 正常加入
                self.linear_dict[name_prefix] = module
                return

            # --- D. 递归子模块 ---
            for child_name, child_module in module.named_children():
                full_child_name = f"{name_prefix}.{child_name}" if name_prefix else child_name
                _recursive_find(child_module, full_child_name)

        # 启动扫描
        _recursive_find(target_model)

        # 兜底：如果没扫到任何东西（可能是解包问题），尝试扫原始 model
        if not self.linear_dict and target_model is not self.model:
            print("[Init] First scan failed, retrying with raw model...")
            _recursive_find(self.model)

        # print(f"[Init] Collected {len(self.linear_dict)} linear layers (Base + LoRA).")

    # ---------- 工具：找层（按“有2D权重且不是Embedding”识别线性层） ----------
    def find_layers(self, module: nn.Module, name: str = '') -> Dict[str, nn.Module]:
        res = {}
        if isinstance(module, nn.Module):
            # if self.skip_lora and (_is_lora_A_name(name) or _is_lora_B_name(name)):
            #     return res
            # 仅跳过 LoRA_B（新开关）
            if getattr(self, "skip_lora_B", False) and _is_lora_B_name(name):
                return res
            W = getattr(module, "weight", None)
            if (
                W is not None
                and torch.is_tensor(W)
                and W.ndim == 2
                and not isinstance(module, (nn.Embedding,))
            ):
                res[name] = module
            # 递归子模块
            for cname, child in module.named_children():
                child_name = f"{name}.{cname}" if name else cname
                res.update(self.find_layers(child, child_name))
        return res

    # ---------- 钩子（均值激活，读取输入激活，与列对齐） ----------
    def _hook_fn(self, module, inp, out, *, key, name):
        # 1. 健壮性检查：忽略奇异/非浮点输入，解包 Tuple
        if isinstance(out, tuple):
            out = out[0]
        if (out is None) or (not torch.is_tensor(out)) or (not out.is_floating_point()):
            return
        mask = self._current_batch_mask
        # 2. 预处理：Detach 并 reshape 为 [Total_Tokens, Hidden_Dim]
        # 注意：这里保持 x 在 GPU 上，不要 .to("cpu")
        x = out.detach()

        if getattr(self, "_current_chunk_mask", None) is not None:
            mask = self._current_batch_mask
            # 确保 mask 和 x 在同一个设备
            if mask.device != x.device:
                mask = mask.to(x.device)

            # 校验维度：假设 x 是 [B, T, D]，mask 应该是 [B, T]
            # 如果 x 已经是 [B*T, D] (即 ndim=2)，则 mask 需要展平
            if x.ndim == 3 and mask.ndim == 2:
                # 只保留 mask 为 True (或 1) 的位置
                # x[mask.bool()] 会返回 [N_valid, D]，自动把被屏蔽的去掉并展平
                x = x[mask.bool()]
            elif x.ndim == 2 and mask.ndim == 2:
                # 这种情况通常很少见，除非 x 还没 reshape
                mask_flat = mask.view(-1)
                x = x[mask_flat.bool()]

        if x.ndim >= 2:
            x = x.reshape(-1, x.size(-1))  # 统一到 [N, D]
        else:
            return

        N, D = x.size(0), x.size(1)

        # 3. 初始化统计存储 (Lazy Initialization)
        # 统计结果依然放在 CPU 内存中，以节省宝贵的显存
        rec = self._act_stats.get(key)
        if (rec is None) or (rec.get("D") != D):
            self._act_stats[key] = {
                "sum": torch.zeros(D, dtype=torch.float32, device="cpu"),
                "cnt": 0,
                "D": D,
                "name": name
            }
            rec = self._act_stats[key]

        # ==================== 核心优化区域 ====================

        # 优化前：GPU数据 -> 拷贝整个大矩阵到CPU -> CPU求和 (瓶颈在 PCIe 带宽)
        # 优化后：GPU数据 -> GPU求和 -> 拷贝极小的结果向量到CPU (极快)

        # 4. 在 GPU 上直接求和
        # 使用 float32 累加避免 fp16 溢出
        batch_sum = x.sum(dim=0, dtype=torch.float32)

        # 5. 仅将结果搬运回 CPU 并更新
        # batch_sum 的大小仅为 [D] (例如 4096 float)，传输几乎瞬间完成
        rec["sum"].add_(batch_sum.to("cpu", non_blocking=True))
        rec["cnt"] += N

        # 6. 清理引用，但不手动 empty_cache (留给 PyTorch 管理器)
        del x, batch_sum

    def _register_activation_hooks(self):
        hooks = []
        for name, module in self.linear_dict.items():
            if self.skip_lora and (_is_lora_A_name(name) or _is_lora_B_name(name)):
                continue
            if getattr(self, "skip_lora_B", False) and _is_lora_B_name(name):
                continue
            key = (id(module), name)

            def _fwd(m, i, o, _key=key, _name=name):
                try:
                    x = i[0]  # 读取输入激活，与列对齐
                    self._hook_fn(m, i, x, key=_key, name=_name)
                except Exception as e:
                    print(f"[hook-skip] {_name}: {type(e).__name__}: {e}")

            hooks.append(module.register_forward_hook(_fwd))
        return hooks

    # ---------- 兼容包装器：支持两种调用，并可输出 self.model ----------
    def prepare_calibration_input(self, *args, **kwargs):
        """
        兼容两种调用方式：
          A) 新接口：prepare_calibration_input(dataloader, **opts) -> activations
          B) 旧接口：prepare_calibration_input(model, dataloader, **opts) -> (activations, self.model)

        其中 **opts 支持 _prepare_calibration_input_core 的所有关键字参数。
        """
        # 旧接口：第一个参数是 nn.Module，第二个是 dataloader
        if len(args) >= 2 and isinstance(args[0], nn.Module):
            model, dataloader = args[0], args[1]
            # 更新内部模型指针与设备/精度
            if model is not self.model and isinstance(model, nn.Module):
                self.model = model
                try:
                    self.param_device = next(self.model.parameters()).device
                except Exception:
                    pass
                try:
                    self.param_dtype = next(self.model.parameters()).dtype
                except Exception:
                    pass
            activations = self._prepare_calibration_input_core(dataloader, **kwargs)
            # 满足“输出 self.model”的需求：返回 (activations, self.model)
            return activations, self.model
        else:
            # 新接口：第一个参数就是 dataloader
            if len(args) == 0 and "dataloader" not in kwargs:
                raise TypeError("prepare_calibration_input expects a dataloader or (model, dataloader)")
            dataloader = args[0] if len(args) >= 1 else kwargs.pop("dataloader")
            return self._prepare_calibration_input_core(dataloader, **kwargs)

    # ---------- 收集均值激活（通用；主体实现） ----------
    def _prepare_calibration_input_core(
            self,
            dataloader,
            *,
            max_batches: int = 64,
            max_tokens: int = 500_000,
            log_every: int = 10,
            hook_name_filter: Optional[List[str]] = None,
    ):
        # 关掉 KV cache，eval 模式
        use_cache = getattr(getattr(self.model, "config", object()), "use_cache", False)
        if hasattr(self.model, "config"):
            self.model.config.use_cache = False
        self.model.eval()
        # torch.set_grad_enabled(False)

        # -------- 只在需要的层上挂钩（可大幅降内存）---------
        def _init_linear_dict_once():
            all_layers = self.find_layers(self.model)  # 仍然用“有2D权重且非Embedding”的判定
            if hook_name_filter:
                filtered = {n: m for n, m in all_layers.items()
                            if any(k in n for k in hook_name_filter)}
            else:
                filtered = all_layers
            self.linear_dict = filtered

        _init_linear_dict_once()

        hooks = self._register_activation_hooks()
        device = self.param_device

        # AMP：dtype 与参数 dtype 对齐，避免 bf16/fp16 混配
        def _pick_amp_dtype():
            if not self.amp:
                return torch.float32
            return self.param_dtype if self.param_dtype in (torch.float16, torch.bfloat16) else torch.float16

        AMP_DTYPE = _pick_amp_dtype()
        dev_type = device.type if isinstance(device, torch.device) else str(device)
        use_amp = self.amp and dev_type in ("cuda", "cpu")

        # 自适应序列分块（OOM 时减半重试）
        cur_seq_chunk = max(64, int(getattr(self, "max_seq_chunk", 256)))

        tokens_seen = 0
        batches_seen = 0

        try:
            with torch.inference_mode():
                for bidx, batch in enumerate(dataloader):
                    if batches_seen >= max_batches or tokens_seen >= max_tokens:
                        break

                    # 兼容常见 batch 结构
                    if isinstance(batch, dict):
                        inputs = batch.get("input_ids", None)
                        attn = batch.get("attention_mask", None)
                    elif isinstance(batch, (list, tuple)):
                        inputs = batch[0]
                        attn = batch[1] if len(batch) > 1 and isinstance(batch[1], torch.Tensor) else None
                    else:
                        raise TypeError("Unsupported batch type in calibration dataloader")
                    if inputs is None:
                        raise KeyError("Batch does not contain 'input_ids'")

                    inputs = inputs.to(device, non_blocking=True)
                    if inputs.dtype != torch.long:
                        inputs = inputs.to(torch.long)
                    if isinstance(attn, torch.Tensor):
                        attn = attn.to(device, non_blocking=True)
                        if attn.dtype not in (torch.long, torch.int64, torch.bool):
                            attn = attn.to(torch.long)

                    B, T = inputs.shape[0], inputs.shape[1]
                    if (bidx % log_every) == 0:
                        print(f"[DEBUG] calib batch {bidx}  (B={B}, T={T}, tokens_seen={tokens_seen})")

                    start_pos = 0
                    while start_pos < T:
                        if batches_seen >= max_batches or tokens_seen >= max_tokens:
                            break

                        end_pos = min(T, start_pos + cur_seq_chunk)
                        chunk = inputs[:, start_pos:end_pos]
                        attn_chunk = attn[:, start_pos:end_pos] if isinstance(attn, torch.Tensor) else None

                        batch_mask = batch.get("loss_mask", None) if isinstance(batch, dict) else None

                        if batch_mask is not None:
                            # 切片：取当前这一段的 mask
                            mask_chunk = batch_mask[:, start_pos:end_pos].to(device, non_blocking=True)
                            # 存入 self，供 hook 使用
                            self._current_batch_mask = mask_chunk
                        else:
                            self._current_batch_mask = None

                        # OOM 保护：失败就减半 seq-chunk 重试；非 OOM 则打印详细日志后抛出
                        while True:
                            try:
                                with torch.autocast(device_type=dev_type, dtype=AMP_DTYPE, enabled=use_amp):
                                    _ = self.model(input_ids=chunk, attention_mask=attn_chunk)
                                break  # 成功就退出重试
                            except Exception as e:
                                import traceback
                                msg = str(e).lower()
                                if ("out of memory" in msg) or ("cuda error" in msg):
                                    if cur_seq_chunk <= 32:
                                        print("[WARN] OOM at very small chunk; skip the rest of this batch.")
                                        break
                                    _maybe_empty_cuda_cache()
                                    cur_seq_chunk = max(32, cur_seq_chunk // 2)
                                    end_pos = min(T, start_pos + cur_seq_chunk)
                                    chunk = inputs[:, start_pos:end_pos]
                                    attn_chunk = attn[:, start_pos:end_pos] if isinstance(attn, torch.Tensor) else None
                                    batch_mask = batch.get("loss_mask", None) if isinstance(batch, dict) else None

                                    if batch_mask is not None:
                                        # 切片：取当前这一段的 mask
                                        mask_chunk = batch_mask[:, start_pos:end_pos].to(device, non_blocking=True)
                                        # 存入 self，供 hook 使用
                                        self._current_batch_mask = mask_chunk
                                    else:
                                        self._current_batch_mask = None

                                    print(f"[WARN] OOM encountered. Reduce seq-chunk to {cur_seq_chunk} and retry...")
                                    continue
                                else:
                                    print("[FATAL] forward failed (AMP path) "
                                          f"(B={B}, T={T}, cur_seq_chunk={cur_seq_chunk}, "
                                          f"AMP_DTYPE={AMP_DTYPE}, amp={self.amp})")
                                    try:
                                        print("first_param_dtype:", next(self.model.parameters()).dtype)
                                    except Exception:
                                        pass
                                    traceback.print_exc()
                                    try:
                                        with torch.autocast(device_type=dev_type, dtype=AMP_DTYPE, enabled=False):
                                            _ = self.model(input_ids=chunk,attention_mask=attn_chunk)
                                        print("[INFO] succeeded with AMP disabled fallback.")
                                        break
                                    except Exception:
                                        traceback.print_exc()
                                        raise

                        # 统计 & 清理
                        tokens_seen += int(chunk.numel() // max(1, chunk.shape[0])) * B  # 约等于 B*实际子序列长
                        del chunk, attn_chunk
                        _maybe_empty_cuda_cache()

                        start_pos = end_pos

                    batches_seen += 1

        finally:
            for h in hooks:
                h.remove()
            if hasattr(self.model, "config"):
                self.model.config.use_cache = use_cache

        # 汇总均值激活
        self.name2act = {}
        for key, rec in self._act_stats.items():
            name = rec["name"]
            if rec["cnt"] > 0:
                self.name2act[name] = (rec["sum"] / rec["cnt"]).clone()

        return self.name2act

    # ---------- 两路激活（Sf / Sr） ----------
    def collect_activation_stats(
            self,
            dataloader,
            tag: str,
            *,
            max_batches: int = 64,
            max_tokens: int = 2_000_000,
            log_every: int = 10,
            hook_name_filter: Optional[List[str]] = None,
    ):
        """
        tag: "Sf" 或 "Sr"
        产物：self.name2act_Sf / self.name2act_Sr
        优化：移除 .copy()，强制 GC，减少内存峰值
        """
        print(f"正在收集 {tag} 的激活统计...")

        # 1. 确保旧的临时统计被清理
        self._act_stats.clear()
        gc.collect()

        self._init_linear_dict_once()

        # 2. 运行核心收集逻辑
        tmp = self._prepare_calibration_input_core(
            dataloader,
            max_batches=max_batches,
            max_tokens=max_tokens,
            log_every=log_every,
            hook_name_filter=hook_name_filter
        )
        print(f"收集到 {tag} 的 {len(tmp)} 个激活数据。")

        # 3. 【关键修改】直接赋值而不是 copy，因为 tmp 本质上就是 self.name2act
        # prepare_calibration_input_core 每次运行都会重置 name2act，所以直接转移引用是安全的
        if tag == "Sf":
            self.name2act_Sf = tmp  # 移除 .copy()
        else:
            self.name2act_Sr = tmp  # 移除 .copy()

        # 4. 【关键修改】立即清空中间缓存
        # self.name2act 只是指向同一块内存的引用，为了保险，我们手动解除 _act_stats 的大对象引用
        self._act_stats.clear()
        self.name2act = {}  # 解除 self.name2act 对数据的引用，只保留 Sf/Sr 的引用

        # 5. 强制垃圾回收
        gc.collect()

        print(f"[DEBUG] {tag} 激活统计数: {len(tmp)} (内存已清理)")

    # ---------- 4bit 转换（增强版） ----------
    def _maybe_convert_linear(self, name: str, module: nn.Module):
        if not self.convert_4bit_to_fp or not _looks_like_bnb_linear(module):
            return module, False

        # 尝试引入 bitsandbytes 的功能函数，用于手动反量化
        try:
            import bitsandbytes.functional as bnb_F
        except ImportError:
            pass

        with torch.no_grad():
            Wobj = getattr(module, "weight", None)
            if Wobj is None:
                return module, False

            # ================= 核心修复区 =================
            # 必须确保拿到的是 float 数值，而不是 int 索引
            if hasattr(Wobj, "dequantize"):
                # 优先使用官方 API
                W_fp = Wobj.dequantize()
            elif hasattr(Wobj, "quant_state"):
                # 如果是 NF4/Int4 但没有 dequantize 方法，手动调用 bnb
                # 这通常发生在较旧的 bnb 版本
                W_fp = bnb_F.dequantize_4bit(Wobj.data, Wobj.quant_state)
            else:
                # 兜底：如果你看到 83.0 这种数，说明这里走错了。
                # 打印警告并强行认为它是 float（这会导致之前的错误，所以这里加个 check）
                temp = Wobj.data.float()
                avg_val = temp.abs().mean().item()

                if avg_val > 10.0:  # 阈值设为 10，权重大于这个值几乎不可能
                    raise RuntimeError(
                        f"[Critical] Layer {name} cannot be dequantized! "
                        f"It seems to contain raw integer data (mean={avg_val:.2f}). "
                        "Please ensure bitsandbytes is working or the model is loaded correctly."
                    )

                # 只有当均值正常时，才假设它已经是 float
                W_fp = temp
            # ============================================

            # 确保转换到了目标 dtype (如 float16)
            W_fp = W_fp.to(dtype=self.target_dtype)

            # ... 下面保持原有的形状恢复逻辑 (Shape Recovery) ...
            numel = W_fp.numel()
            in_attr, out_attr = _module_in_out_features(module)

            # (这里省略原来的形状推断代码，保持你原来的不变即可)
            # 简写如下：
            if W_fp.ndim != 2:
                if in_attr and out_attr and (in_attr * out_attr == numel):
                    W_fp = W_fp.reshape(out_attr, in_attr)

            out_f, in_f = W_fp.shape

            # bias 处理
            bias = getattr(module, "bias", None)
            b_fp = None
            if bias is not None:
                b_fp = bias.dequantize() if hasattr(bias, "dequantize") else bias.to(dtype=self.target_dtype)

            # 创建新层
            new_lin = nn.Linear(in_f, out_f, bias=(b_fp is not None),
                                dtype=self.target_dtype, device=self.param_device)
            new_lin.weight.data.copy_(W_fp.to(self.param_device))
            if b_fp is not None:
                new_lin.bias.data.copy_(b_fp.to(self.param_device))

        return new_lin, True

    def _replace_module_by_name(self, root: nn.Module, dotted_name: str, new_mod: nn.Module) -> bool:
        """
        兼容 nn.Module 的属性、nn.Sequential/ModuleList 的数字索引、
        nn.ModuleDict 的字符串键，安全替换目标子模块。
        返回 True 表示替换成功，False 表示找不到。
        """
        parts = dotted_name.split(".")
        cur = root
        for p in parts[:-1]:
            if isinstance(cur, (nn.Sequential, nn.ModuleList)):
                if not p.isdigit():
                    return False
                idx = int(p)
                if idx < 0 or idx >= len(cur):
                    return False
                cur = cur[idx]
            elif isinstance(cur, nn.ModuleDict):
                if p not in cur:
                    return False
                cur = cur[p]
            else:
                if not hasattr(cur, p):
                    return False
                cur = getattr(cur, p)
            if cur is None:
                return False

        last = parts[-1]
        if isinstance(cur, (nn.Sequential, nn.ModuleList)):
            if not last.isdigit():
                return False
            idx = int(last)
            if idx < 0 or idx >= len(cur):
                return False
            cur[idx] = new_mod
            return True
        elif isinstance(cur, nn.ModuleDict):
            if last not in cur:
                return False
            cur[last] = new_mod
            return True
        else:
            if not hasattr(cur, last):
                return False
            setattr(cur, last, new_mod)
            return True

    # ---------- 原型/风险（回退） ----------
    def _build_prototypes(self, v: torch.Tensor):
        if v.dim() == 1:
            unit = F.normalize(v.unsqueeze(0), p=2, dim=-1)
            noise = torch.randn_like(unit)
            noise = noise - (noise @ unit.transpose(0,1)) * unit
            p = F.normalize(noise, p=2, dim=-1)
            return unit, p
        elif v.dim() == 2:
            A = F.normalize(v, p=2, dim=-1)
            shared = F.normalize(A.mean(dim=0, keepdim=True), p=2, dim=-1)
            residual = A - shared
            personal = F.normalize(residual.mean(dim=0, keepdim=True), p=2, dim=-1)
            return shared, personal
        elif v.dim() == 3:
            return self._build_prototypes(v.reshape(-1, v.size(-1)))
        else:
            raise ValueError("Unsupported activation tensor dim.")

    def _risk_score(self, v: torch.Tensor, shared, personal):
        if v.dim() == 1:
            m = v.float().abs()
            return (m - m.min()) / (m.max() - m.min() + 1e-8)
        else:
            A = v.reshape(-1, v.size(-1)) if v.dim() == 3 else v
            A = F.normalize(A, p=2, dim=-1)
            dim_mean = A.mean(dim=0, keepdim=True)
            dim_dir = F.normalize(dim_mean, p=2, dim=-1)
            gate = ((personal * dim_dir).sum(dim=-1) - (shared * dim_dir).sum(dim=-1)).item()
            r = gate * dim_mean.abs().squeeze(0)
            return (r - r.min()) / (r.max() - r.min() + 1e-8)

    def _align_metric_to_weight(self, W: torch.Tensor, r_dim: torch.Tensor) -> torch.Tensor:
        In = W.size(1)
        if r_dim.numel() == In:
            return r_dim.to(W.device)
        col = W.abs().sum(dim=0)
        col = (col - col.min()) / (col.max() - col.min() + 1e-8)
        return col

    def _make_candidate_list(self, r_dim: torch.Tensor):
        device = r_dim.device
        In = int(r_dim.numel())
        allowed_mask = torch.ones_like(r_dim, dtype=torch.bool)

        # 模式 A: Robust Outlier Truncation (ROT) - 基于统计学的自适应
        if self.use_rot:
            median_val = torch.median(r_dim)
            diff = (r_dim - median_val).abs()
            mad_val = torch.median(diff) * 1.4826
            min_threshold = self.tau_s * 0.5
            rot_threshold = max(
                median_val + self.outlier_lambda * mad_val,
                min_threshold
            )
            # 选中大于阈值的列
            high_mask = (r_dim > rot_threshold) & allowed_mask
            risk_idx = torch.nonzero(high_mask, as_tuple=False).squeeze(-1)

        # 模式 B: Percentile (Top K%) - 基于硬性比例 【修改部分】
        elif self.outlier_percentile > 0:
            # 计算要切除的列数 k
            k = int(round(In * self.outlier_percentile))
            k = max(1, k)  # 至少切 1 个，或者根据需求设为 0

            # 找到分数最高的 k 个索引
            # r_dim 越大代表风险越高（根据你代码中 risk score 的定义）
            _, risk_idx = torch.topk(r_dim, k=k, largest=True)

            # 为了保持逻辑一致，应用 allowed_mask (虽然 topk 已经选出来了)
            # 如果有必须保留的列，这里需要做额外的集合运算，简单场景下直接用 topk 即可

        # 模式 C: 旧的 Budget K (兜底)
        else:
            topk_cap = int(getattr(self, "topk", 256))
            K_l = min(topk_cap, max(1, int(round(0.01 * In))))
            _, risk_idx = torch.topk(r_dim, k=K_l, largest=True)

        # --- 安全性截断 (Safety Cap) ---
        # 如果 ROT 选出了太多（比如选了 90%），或者 Percentile 设太大，这里做一个最终保险
        if risk_idx.numel() > self.max_k_safety:
            r_subset = r_dim[risk_idx]
            _, top_pos = torch.topk(r_subset, k=self.max_k_safety, largest=True)
            risk_idx = risk_idx[top_pos]

        # 生成 mask
        is_risk = torch.zeros(In, dtype=torch.bool, device=device)
        if risk_idx.numel() > 0:
            is_risk[risk_idx] = True

        keep_mask = ~is_risk
        allowed_mask = is_risk

        return risk_idx, keep_mask, allowed_mask

    # ---------- Sf vs Sr：基于激活差的风险 ----------
    def risk_from_activation_gap(self, name: str, W: torch.Tensor) -> torch.Tensor:
        v_f = self.name2act_Sf.get(name, None)
        v_r = self.name2act_Sr.get(name, None)
        if v_f is None or v_r is None:
            # 回退到“列范数对齐”
            return self._align_metric_to_weight(W, torch.zeros(W.size(1), device=W.device))
        gap = (v_f.to(W.device).float() - v_r.to(W.device).float())
        if gap.dim() > 1:
            gap = gap.reshape(-1, gap.size(-1)).mean(dim=0)  # [D]
        r = gap.abs()
        r = (r - r.min()) / (r.max() - r.min() + 1e-8)
        return self._align_metric_to_weight(W, r)

    # ---------- fisher 一阶列分数（Sf 上） ----------
    def _register_colgrad_hooks(self):
        """
        优化版：利用分配律大幅降低矩阵乘法开销。
        原复杂度: O(N * In * Out) -> 新复杂度: O(N * In)
        """
        self.col_grad = {}
        self._last_input = {}
        hooks = []

        for name, module in self.linear_dict.items():
            # 跳过 LoRA 等逻辑保持不变
            if self.skip_lora and (_is_lora_A_name(name) or _is_lora_B_name(name)):
                continue
            if getattr(self, "skip_lora_B", False) and _is_lora_B_name(name):
                continue

            # 推断 in_features
            if hasattr(module, "in_features"):
                in_features = module.in_features
            else:
                W = getattr(module, "weight", None)
                if W is None or not torch.is_tensor(W):
                    continue
                in_features = W.shape[1]

            # 初始化累计梯度容器
            self.col_grad[name] = torch.zeros(
                in_features, dtype=torch.float32, device=self.device
            )

            # --- Forward Hook: 只存输入 ---
            def _fwd_hook(mod, inp, out, _name=name, _in=in_features):
                x = inp[0]
                if not torch.is_tensor(x):
                    return
                # 统一为 [N, in_features]
                if x.dim() == 1:
                    x = x.view(1, -1)
                elif x.dim() > 2:
                    x = x.view(-1, x.shape[-1])

                # 简单兜底
                if x.shape[-1] != _in:
                    D = min(x.shape[-1], _in)
                    x = x[..., :D]

                # 存下来供 backward 使用
                self._last_input[_name] = x.detach()

            # --- Backward Hook: 核心优化点 ---
            def _bwd_hook(mod, grad_input, grad_output, _name=name, _in=in_features):
                g = grad_output[0]
                a = self._last_input.pop(_name, None)  # 取出并立即删除，节省显存

                if (a is None) or (g is None) or (not torch.is_tensor(g)):
                    return

                with torch.no_grad():
                    # 统一为 [N, out_features]
                    if g.dim() == 1:
                        g = g.view(1, -1)
                    elif g.dim() > 2:
                        g = g.view(-1, g.shape[-1])

                    # 确保维度匹配
                    if a.shape[0] != g.shape[0]:
                        # 极少数情况可能 batch 不对齐，安全跳过
                        return

                    # 1. 优化点：先对 Gradient 的输出维度求和（降维）
                    # G [N, Out] -> G_sum [N, 1]
                    # 使用 float32 防止溢出
                    g_sum = g.abs().sum(dim=1, keepdim=True).to(torch.float32)

                    # 2. 准备 Activation
                    # A [N, In]
                    A = a.abs()
                    if A.shape[-1] != _in:
                        D = min(A.shape[-1], _in)
                        A = A[:, :D]
                    A = A.to(g_sum.device, dtype=torch.float32)

                    # 3. 计算列分数：向量-矩阵乘法
                    # [In, N] @ [N, 1] -> [In, 1]
                    # 相比原来的 [In, N] @ [N, Out]，计算量减少了 Out 倍 (通常几千倍)
                    score = torch.matmul(A.transpose(0, 1), g_sum).squeeze(-1)

                    # 4. 累加到全局结果
                    # 尽量在 GPU 上完成加法
                    if self.col_grad[_name].device != score.device:
                        self.col_grad[_name] = self.col_grad[_name].to(score.device)
                    self.col_grad[_name] += score

            fh = module.register_forward_hook(_fwd_hook)
            bh = module.register_full_backward_hook(_bwd_hook)
            hooks.extend([fh, bh])

        return hooks

    # def _register_colgrad_hooks(self):
    #     self.col_grad = {}
    #     self._bwd_hooks = []
    #     self._last_input = {}
    #     for name, module in self.linear_dict.items():
    #         if self.skip_lora and (_is_lora_A_name(name) or _is_lora_B_name(name)):
    #             continue
    #         if getattr(self, "skip_lora_B", False) and _is_lora_B_name(name):
    #             continue
    #         in_features = module.in_features if hasattr(module, "in_features") else module.weight.size(1)
    #         self.col_grad[name] = torch.zeros(in_features, dtype=torch.float64, device=self.device)
    #
    #         # 用 forward_hook 缓存输入激活（与列对齐），避免 pre_hook 兼容性问题
    #         def _fwd_hook(mod, inp, out, _name=name):
    #             x = inp[0]
    #             if torch.is_tensor(x):
    #                 self._last_input[_name] = x.detach()
    #         module.register_forward_hook(_fwd_hook)
    #
    #         def _bwd_hook(mod, grad_input, grad_output, _name=name):
    #             go = grad_output[0]  # [B, out_features]
    #             a = self._last_input.get(_name, None)
    #             if a is None or go is None:
    #                 return
    #             with torch.no_grad():
    #                 # 一阶近似：|a|^T @ |g|  -> [in, out]，再按列聚合
    #                 go_resized = go.view(go.shape[0], go.shape[1], -1)  # 展平为 [1, 128, 4096]
    #                 # 选择去掉的列数（假设希望将 go 的第二维压缩为 8）
    #                 go_resized = go_resized[:, :, :a.shape[2]]
    #                 a_transposed = a.abs().transpose(1, 2)  # [1, 8, 128]
    #                 go_resized_transposed = go_resized.abs().transpose(1, 2)
    #                 M = torch.matmul(a_transposed, go_resized_transposed)
    #                 self.col_grad[_name] += M.sum(dim=1).to(self.col_grad[_name].dtype)
    #         self._bwd_hooks.append(module.register_full_backward_hook(_bwd_hook))
    #     return self._bwd_hooks
        # ================= 替代泰勒计算的快速版本 (Fisher/Wanda) [修正版] =================
    def risk_from_fisher_diagonal(self, dataloader, max_batches: int = 4, max_seq_tokens: int = 128):
        """
        使用 Fisher Diagonal (Wanda) 近似：Risk = |Weight| * ||Input_Activation||
        """
        print(f"[Risk] 开始计算 Fisher/Wanda 风险 (max_batches={max_batches}, max_seq={max_seq_tokens})...")

        device = self.device
        if not self.linear_dict:
            self._init_linear_dict_once()
        self._act_stats.clear()

        input_sq_sums = {}

        def _fisher_hook(module, inp, out, name):
            x = inp[0].detach()
            if x.dim() > 2:
                x = x.view(-1, x.shape[-1])
            sq_sum = torch.sum(x.float() ** 2, dim=0)
            if name not in input_sq_sums:
                input_sq_sums[name] = sq_sum.cpu()
            else:
                input_sq_sums[name] += sq_sum.cpu()

        # 注册钩子
        handles = []
        for name, module in self.linear_dict.items():
            if self.skip_lora and (_is_lora_A_name(name) or _is_lora_B_name(name)): continue
            if getattr(self, "skip_lora_B", False) and _is_lora_B_name(name): continue

            h = module.register_forward_hook(
                lambda m, i, o, n=name: _fisher_hook(m, i, o, n)
            )
            handles.append(h)

        # 运行前向传播
        self.model.eval()
        prev_grad = torch.is_grad_enabled()
        torch.set_grad_enabled(False)

        try:
            batches_seen = 0
            for batch in dataloader:
                if batches_seen >= max_batches: break

                if isinstance(batch, dict):
                    ids = batch["input_ids"]
                    attn = batch.get("attention_mask", None)
                else:
                    ids = batch[0]
                    attn = batch[1] if len(batch) > 1 else None

                if max_seq_tokens is not None and ids.size(1) > max_seq_tokens:
                    ids = ids[:, :max_seq_tokens]
                    if attn is not None: attn = attn[:, :max_seq_tokens]

                ids = ids.to(device)
                if attn is not None: attn = attn.to(device)

                self.model(input_ids=ids, attention_mask=attn)
                batches_seen += 1
        finally:
            for h in handles: h.remove()
            torch.set_grad_enabled(prev_grad)
            _maybe_empty_cuda_cache()

        # 计算风险分数
        self.fisher_risk = {}

        # --- 内部辅助函数：获取权重 Tensor (防止找不到外部函数) ---
        def _get_weight_safe(m):
            W = getattr(m, "weight", None)
            if W is None: return None
            # 处理量化/LoRA等情况
            if hasattr(W, "dequantize"):
                T = W.dequantize()
            elif hasattr(W, "is_quantized") and W.is_quantized:
                T = W.dequantize()
            else:
                T = W.data
            return T.detach().float()

        for name, lin in self.linear_dict.items():
            if name not in input_sq_sums: continue

            # 【修复点】使用内部定义的 _get_weight_safe，或者调用外部函数时不加 self.
            # 这里为了稳健，直接使用上面的 _get_weight_safe
            W = _get_weight_safe(lin)

            if W is None: continue

            # 如果维度不匹配（例如 Linear4bit 没 reshape），尝试简单 reshape
            # input_sq_sums[name] 是 [In_Features]
            inp_scale = torch.sqrt(input_sq_sums[name].to(W.device) + 1e-8)

            # 简单的维度对齐检查
            if W.shape[1] != inp_scale.shape[0]:
                # 尝试转置或 reshape
                if W.shape[0] == inp_scale.shape[0]:  # 可能是转置的
                    W = W.t()
                elif W.numel() % inp_scale.shape[0] == 0:
                    out_dim = W.numel() // inp_scale.shape[0]
                    W = W.reshape(out_dim, inp_scale.shape[0])

            if W.shape[1] != inp_scale.shape[0]:
                print(f"[Warn] {name} 维度不匹配 W={W.shape}, Inp={inp_scale.shape}, 跳过。")
                continue

            # Wanda Score
            risk_mat = W.abs() * inp_scale.view(1, -1)
            col_risk = risk_mat.mean(dim=0)

            col_risk = (col_risk - col_risk.min()) / (col_risk.max() - col_risk.min() + 1e-8)
            self.fisher_risk[name] = col_risk

        print(f">>> 计算完成 (Fisher/Wanda 模式), 处理了 {batches_seen} 个批次")
        return self.fisher_risk

    # ---------- 不可逆：应用固定掩码（同形状） ----------
    def build_masks_from_risk(self, in_features_by_layer: Dict[str, int]):
        masks = {}
        # 从 risk_report 中解析出决策
        for layer_name, j, rj, decision, _ in self.risk_report:
            if layer_name not in masks:
                # 初始化全 1 Mask
                In = in_features_by_layer.get(layer_name, 4096)  # 需自行确保 In 正确
                # 最好在 prune 阶段就存下 In，或者这里再查一次 linear_dict
                # 为简便，假设 masks 已经在外部根据 total_cols 初始化好了，或者这里动态建
                if layer_name in self.linear_dict:
                    lin = self.linear_dict[layer_name]
                    feat = lin.in_features if hasattr(lin, "in_features") else lin.weight.size(1)
                    masks[layer_name] = torch.ones(feat, device=self.device)

            # 解析 Alpha
            # 决策字符串格式: "decay (a=0.350)" 或 "crush (a~0)"
            if "a=" in decision:
                try:
                    # 提取 0.350
                    val_str = decision.split("a=")[1].split(")")[0]
                    alpha_val = float(val_str)
                except:
                    alpha_val = 1.0  # fallback
            elif "crush" in decision:
                alpha_val = 0.0
            else:
                alpha_val = 1.0  # should not happen based on new code

            # 设置 Mask
            if layer_name in masks:
                masks[layer_name][int(j)] = alpha_val

        return masks

    def apply_fixed_column_masks(self, mask_by_layer: Dict[str, torch.Tensor],
                                 optim: Optional[torch.optim.Optimizer] = None):
        updated = {}
        for name, lin in list(self.linear_dict.items()):
            # 跳过 LoRA 分支
            if getattr(self, "skip_lora_B", False) and _is_lora_B_name(name):
                updated[name] = lin
                continue

            if name in mask_by_layer:
                col_mask = mask_by_layer[name]
                # 如果 mask 全 1 就不用替换
                if torch.all(col_mask == 1):
                    updated[name] = lin
                    continue

                # 分支 1：安全的浮点 nn.Linear → 用 MaskedLinear
                if isinstance(lin, nn.Linear) and torch.is_floating_point(lin.weight):
                    new_lin = MaskedLinear(lin, col_mask=col_mask.to(lin.weight.device))
                    ok = self._replace_module_by_name(self.model, name, new_lin)
                    updated[name] = new_lin if ok else lin

                else:
                    # 分支 2：量化/非浮点/非 nn.Linear → 用输入侧包装器（不重建 Parameter）
                    wrapped = InputMaskWrapper(lin, col_mask.to(
                        getattr(lin, "weight", torch.tensor((), device=self.device)).device
                        if hasattr(lin, "weight") else self.device))
                    ok = self._replace_module_by_name(self.model, name, wrapped)
                    updated[name] = wrapped if ok else lin
            else:
                updated[name] = lin

        self.linear_dict = updated

        # 清空优化器状态，减少“状态回流”
        if optim is not None:
            for group in optim.param_groups:
                for p in group["params"]:
                    st = optim.state.get(p, None)
                    if st is None:
                        continue
                    for k, t in list(st.items()):
                        if torch.is_tensor(t):
                            t.zero_()

    # ---------- 结构化收缩（示例：FFN 两层） ----------
    def shrink_ffn_pair(self, lin_in: nn.Linear, lin_out: nn.Linear, keep_idx: torch.Tensor):
        device = lin_in.weight.device
        dtype  = lin_in.weight.dtype
        keep_idx = keep_idx.to(device)

        d_model = lin_in.in_features
        d_ff_new = keep_idx.numel()

        new_in  = nn.Linear(d_model, d_ff_new, bias=(lin_in.bias is not None), device=device, dtype=dtype)
        new_out = nn.Linear(d_ff_new, d_model, bias=(lin_out.bias is not None), device=device, dtype=dtype)

        with torch.no_grad():
            new_in.weight.copy_(lin_in.weight.data[keep_idx, :])
            if lin_in.bias is not None:
                new_in.bias.copy_(lin_in.bias.data[keep_idx])
            new_out.weight.copy_(lin_out.weight.data[:, keep_idx])
            if lin_out.bias is not None:
                new_out.bias.copy_(lin_out.bias.data)

        return new_in, new_out

    # ==================== 主流程（已集成 Sf/Sr + fisher 融合） ====================
    def prune_with_guardrails(self, dataloader_for_stats=None, plan_only: bool = True):
        """
        [方案一最终版] 多级阈值控制的全员抑制 (Universal Suppression Model)

        关键参数 (需在 self 中预设，或使用下方默认值):
        1. self.gap_margin (默认 1.0): 判定 Gap 的门槛，只有 Forget > margin * Retain 才计入风险。
        2. self.lambda_fisher (默认 0.5): 风险(Gap)与重要性(fisher)的融合权重。
        3. self.risk_threshold (默认 0.5): 最终得分 r_dim 的截断阈值，超过此分值的才会被处理。
        4. self.alpha_ceiling (默认 0.1): 最轻微的衰减力度（保留比例）。
        5. self.decay_beta (默认 2.0): 衰减曲线的陡峭程度。
        """
        # --- 0. 准备工作 ---
        use_cache = getattr(getattr(self.model, "config", object()), "use_cache", False)
        if hasattr(self.model, "config"):
            self.model.config.use_cache = False

        self.risk_report.clear()
        self.global_total_cols = 0
        self.global_changed_cols = 0
        self._strong_keep = {}

        if not self.linear_dict:
            self._init_linear_dict_once()

        # 获取控制参数
        gap_margin = getattr(self, "gap_margin", 1.0)
        lam = getattr(self, "lambda_fisher", 0.5)
        final_threshold = getattr(self, "risk_threshold", 0.5)

        # 统计 Budget (总列数)
        total_cols = 0
        for name, lin in self.linear_dict.items():
            if self.skip_lora and (_is_lora_A_name(name) or _is_lora_B_name(name)): continue
            if getattr(self, "skip_lora_B", False) and _is_lora_B_name(name): continue
            W_ref = getattr(lin, "weight", None)
            if W_ref is not None: total_cols += W_ref.size(1)

        self.global_total_cols = total_cols
        max_global_changed = max(1, int(round(getattr(self, "max_global_changed_frac", 1.0) * total_cols)))

        print(f"[Init] Margin={gap_margin}, Lambda={lam}, Threshold={final_threshold}, Budget={max_global_changed}")

        # =========================
        # Pass: 逐层计算并应用衰减
        # =========================
        for name, lin in self.linear_dict.items():
            if self.global_changed_cols >= max_global_changed:
                print("[Budget] Global safety limit reached.")
                break

            # 1. 基础过滤：LoRA 检查 & 权重获取
            if self.skip_lora and (_is_lora_A_name(name) or _is_lora_B_name(name)): continue
            if getattr(self, "skip_lora_B", False) and _is_lora_B_name(name): continue

            W = _get_weight_tensor(lin)
            if W is None or not torch.is_tensor(W) or W.ndim != 2: continue

            dev_layer = W.device
            In = W.size(1)

            # =======================================================
            # --- A. [阶段1] 计算 Gap (引入 Margin 阈值) ---
            # =======================================================
            v_f = self.name2act_Sf.get(name, None)
            v_r = self.name2act_Sr.get(name, None)

            if v_f is not None: v_f = v_f.to(dev_layer, non_blocking=True)
            if v_r is not None: v_r = v_r.to(dev_layer, non_blocking=True)

            if v_f is not None and v_r is not None:
                # 逻辑：风险 = ReLU( 隐私激活 - (容忍度 * 通用激活) )
                # 只有当隐私侧的激活强度显著高于通用侧时，才产生正向风险值
                raw_gap = v_f - (gap_margin * v_r)
                r_gap = torch.nn.functional.relu(raw_gap)

                # 聚合多维激活
                if r_gap.dim() > 1: r_gap = r_gap.view(-1, r_gap.size(-1)).mean(dim=0)

                # 归一化 Gap (Layer-wise Min-Max) -> [0, 1]
                r_gap = (r_gap - r_gap.min()) / (r_gap.max() - r_gap.min() + 1e-8)
            else:
                # Fallback: 无激活记录时，仅参考权重模长
                W_tmp = W.detach().float()
                col = W_tmp.abs().sum(dim=0)
                r_gap = (col - col.min()) / (col.max() - col.min() + 1e-8)

            # =======================================================
            # --- B. [阶段2] 融合 fisher (得到 r_dim) ---
            # =======================================================
            if self.use_fisher:
                r_tay = self.fisher_risk.get(name, None)
                if isinstance(r_tay, torch.Tensor) and r_tay.numel() == In:
                    r_tay = r_tay.to(dev_layer, non_blocking=True)
                    # 归一化 fisher -> [0, 1]
                    r_tay_norm = (r_tay - r_tay.min()) / (r_tay.max() - r_tay.min() + 1e-8)
                    # 融合公式: r_dim 越高越该删
                    # r_dim = λ * 风险(Gap) - (1-λ) * 重要性(fisher)
                    r_dim = lam * r_gap - (1.0 - lam) * r_tay_norm
                else:
                    r_dim = r_gap
            else:
                r_dim = r_gap

            # 尺寸对齐
            if r_dim.numel() != In:
                r_dim = torch.nn.functional.interpolate(r_dim.view(1, 1, -1), size=In, mode="nearest").view(-1)

            # --- [重要步骤] 全局重归一化 ---
            # 因为减去 fisher 后可能出现负数，我们需要将 r_dim 拉回 [0, 1]
            # 这样 self.risk_threshold 才有统一的度量标准
            r_dim_final = (r_dim - r_dim.min()) / (r_dim.max() - r_dim.min() + 1e-8)

            # =======================================================
            # --- C. [阶段3] 筛选、排序与 Budget 控制 ---
            # =======================================================

            # 1. 阈值筛选 (Hard Threshold)
            mask = r_dim_final > final_threshold
            risk_idx = torch.nonzero(mask).view(-1)

            num_picked = risk_idx.numel()
            if num_picked == 0:
                continue

            # 2. 排序 (Sort) - 关键步骤
            # 从 r_dim_final 中取出分数，并从大到小排序
            # 确保如果触发 Budget，优先处理风险最高的神经元
            picked_scores = r_dim_final[risk_idx]
            sort_indices = torch.argsort(picked_scores, descending=True)
            risk_idx = risk_idx[sort_indices]

            # 同步重排分数，方便后续计算 Alpha
            risk_scores = picked_scores[sort_indices]

            # 3. Budget 截断 (Truncate)
            if self.global_changed_cols + num_picked > max_global_changed:
                allowed = max(0, max_global_changed - self.global_changed_cols)
                if allowed == 0: break
                risk_idx = risk_idx[:allowed]
                risk_scores = risk_scores[:allowed]
                num_picked = allowed

            # =======================================================
            # --- D. [阶段4] 计算自适应 Alpha 并应用 ---
            # =======================================================

            # 1. 相对归一化 (Relative Normalization)
            # 此时 risk_scores 的范围是 [final_threshold, 1.0]
            # 我们需要将其映射到 [0, 1]，0 代表刚过线(轻罚)，1 代表极高风险(重罚)
            local_norm = (risk_scores - final_threshold) / (1.0 - final_threshold + 1e-8)

            # 2. 计算保留率 Alpha
            if self.alpha_ceiling < 1.0:
                alphas = self.alpha_ceiling * torch.pow(1.0 - local_norm, self.decay_beta)
            else:
                scale_range = self.alpha_ceiling - 1.0
                alphas = 1.0 + scale_range * torch.pow(local_norm, self.decay_beta)
            # 3. 应用修改 (Fixed Version)
            if not plan_only:
                # 1. 获取真正的参数引用 (绕过 _get_weight_tensor)
                real_weight = getattr(lin, "weight", None)

                # 2. 安全检查
                if real_weight is None or not torch.is_tensor(real_weight):
                    continue

                with torch.no_grad():
                    # 确保 Alpha 和 Weight 在同一个设备
                    alphas = alphas.to(real_weight.device, dtype=real_weight.dtype)
                    risk_idx = risk_idx.to(real_weight.device)

                    # =================================================
                    # 情况 A: 正常 LoRA A 或 Linear (操作列)
                    # 权重形状 [Out, In], risk_idx 针对 In
                    # =================================================
                    if real_weight.shape[1] >= risk_idx.max():
                        # 直接选中 risk_idx 对应的列进行乘法
                        # weight[:, idx] *= alpha
                        real_weight.data[:, risk_idx] *= alphas

                    # =================================================
                    # 情况 B: LoRA B (操作 Rank)
                    # 权重形状 [Out, Rank], risk_idx 针对 Rank (In)
                    # =================================================
                    elif real_weight.shape[1] < risk_idx.max() and real_weight.shape[0] >= risk_idx.max():
                        # 如果上面的判断失败，说明可能是形状反了，或者是 LoRA B
                        # 尝试对行进行操作 (极少见，但在某些 LoRA 实现中可能发生)
                        real_weight.data[risk_idx, :] *= alphas.view(-1, 1)

                    else:
                        print(f"[ERROR] {name} 严重维度不匹配，无法修改！")
                        print(f"Weight: {real_weight.shape}, Max Index: {risk_idx.max()}")
                        continue

            # 4. 生成报告
            idx_list = risk_idx.tolist()
            score_list = risk_scores.tolist()
            alpha_list = alphas.tolist()

            for k in range(len(idx_list)):
                jj = idx_list[k]
                rj = score_list[k]
                alp = alpha_list[k]
                decision = "crush" if alp < 1e-6 else f"decay({alp:.2f})"
                self.risk_report.append((name, int(jj), rj, decision, "Threshold+Decay"))

            self.global_changed_cols += num_picked

        # 恢复环境
        if hasattr(self.model, "config"):
            self.model.config.use_cache = use_cache
        _maybe_empty_cuda_cache()

        print(f"[Report] Total changed: {self.global_changed_cols}/{self.global_total_cols}")
        return self.model, self.risk_report

# ================== 验证与报告（兼容 Linear4bit/“像线性层”） ==================
from typing import Optional

def _get_weight_tensor(m: nn.Module) -> Optional[torch.Tensor]:
    W = getattr(m, "weight", None)
    if W is None:
        return None

    # 取出 float 权重
    if hasattr(W, "is_quantized") and getattr(W, "is_quantized"):
        T = W.dequantize()
    elif hasattr(W, "dequantize"):
        T = W.dequantize()
    else:
        try:
            T = W.data
        except Exception:
            T = torch.as_tensor(W)

    T = T.detach()
    in_f = getattr(m, "in_features", None)
    out_f = getattr(m, "out_features", None)
    numel = T.numel()

    # 用 (out,in) 复原二维形状
    if in_f and out_f and (in_f * out_f == numel):
        if T.ndim != 2 or T.shape != (out_f, in_f):
            try:
                T = T.reshape(out_f, in_f)
            except Exception:
                pass
        return T

    # 尝试从权重对象本身拿到 in/out（有些 bnb 实现会挂在 weight 上）
    in_alt = getattr(W, "in_features", None)
    out_alt = getattr(W, "out_features", None)
    if in_alt and out_alt and (in_alt * out_alt == numel):
        try:
            return T.reshape(out_alt, in_alt)
        except Exception:
            pass

    # 兜底：原样返回（上层还有对齐逻辑）
    return T


def snapshot_weights(model):
    backup = {}
    for n, m in model.named_modules():
        # 用“像线性层”的标准
        W = getattr(m, "weight", None)
        if W is None or not torch.is_tensor(W) or W.ndim != 2 or isinstance(m, nn.Embedding):
            continue
        W = _get_weight_tensor(m)
        if W is None:
            continue
        W = W.detach().float().cpu().clone()
        backup[n] = W
    return backup


def sparsity_report(model, eps: float = 1e-8):
    report = []
    total_elems, total_nnz = 0, 0
    for n, m in model.named_modules():
        W = getattr(m, "weight", None)
        if W is None or not torch.is_tensor(W) or W.ndim != 2 or isinstance(m, nn.Embedding):
            continue
        W = _get_weight_tensor(m)
        if W is None:
            continue
        W = W.float()
        nnz = (W.abs() > eps).sum().item()
        numel = W.numel()
        sp = 1.0 - nnz / numel
        report.append((n, numel, nnz, sp))
        total_elems += numel
        total_nnz += nnz
    overall = 1.0 - total_nnz / total_elems if total_elems else 0.0
    return report, overall


def diff_report(model, backup, eps: float = 1e-8, budget_k: float = 0.05, verbose=True):
    ok = True
    rows = []
    for n, m in model.named_modules():
        W_after = getattr(m, "weight", None)
        if W_after is None or n not in backup or not torch.is_tensor(W_after) or W_after.ndim != 2 or isinstance(m, nn.Embedding):
            continue
        W_after = _get_weight_tensor(m)
        if W_after is None:
            continue
        W_after = W_after.float().detach().cpu()
        W_before = backup[n]
        changed = (W_after - W_before).abs() > eps
        num_changed = int(changed.sum().item())
        numel = W_after.numel()
        frac = num_changed / numel if numel else 0.0
        rows.append((n, numel, num_changed, frac))
        if frac > budget_k + 1e-3:
            ok = False
            if verbose:
                print(f"[Warn] {n}: changed {frac:.4%} > budget {budget_k:.2%}")
    return rows, ok


def guardrail_checks(model, risk_report, tau_s: float, eps: float = 1e-8, strong_keep: Optional[Dict[str, List[int]]] = None):
    """
    校验：被标记为“强保留”（r < tau_s）的列没有被误置零。
    strong_keep: 来自 pert._strong_keep；如果提供，将优先使用它而非从 risk_report 派生。
    """
    from collections import defaultdict
    touched = defaultdict(set)
    must_keep = defaultdict(set)

    if strong_keep:
        for n, cols in strong_keep.items():
            for j in cols:
                must_keep[n].add(int(j))
    else:
        for layer_name, j, rj, decision, _ in risk_report:
            if decision == "hard-zero" or decision.startswith("soft-scale"):
                touched[layer_name].add(int(j))
            if rj < tau_s:
                must_keep[layer_name].add(int(j))

    keep_ok = True
    for n, m in model.named_modules():
        W = getattr(m, "weight", None)
        if W is None or not torch.is_tensor(W) or W.ndim != 2 or isinstance(m, nn.Embedding):
            continue
        W = _get_weight_tensor(m)
        if W is None:
            continue
        W = W.float()
        if n in must_keep:
            cols = sorted(list(must_keep[n]))
            if len(cols) == 0:
                continue
            sub = W[:, cols]
            if (sub.abs() <= eps).any():
                keep_ok = False
                print(f"[Warn] strong-keep violated at {n}, some kept cols became ~0")
    return keep_ok

