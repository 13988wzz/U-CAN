from pytorch_lightning import seed_everything
from dataloader import *
from transformers import BitsAndBytesConfig
from sklearn.metrics import roc_auc_score
from trainer import *
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    AutoPeftModelForCausalLM
)
import itertools

def main(args, export_root=None):
    seed_everything(args.seed)
    if export_root is None:
        export_root = EXPERIMENT_ROOT + '/' + args.llm_base_model.split('/')[-1] + '/' + args.dataset_code

    forget_train_loader, forget_val_loader, forget_test_loader, forget_tokenizer, forget_test_retrieval = \
        dataloader_factory(args, unlearn_type="fg")
    # revalid_train_loader, revalid_val_loader, revalid_test_loader, revalid_tokenizer, revalid_test_retrieval \
    #     = dataloader_factory(args, unlearn_type="re")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )
    orig_model = AutoPeftModelForCausalLM.from_pretrained("xx",
                                                          device_map={"": 0},
                                                          quantization_config=bnb_config,
                                                          torch_dtype=torch.float16)
    pruned_model = AutoPeftModelForCausalLM.from_pretrained(
        "xx",
        device_map={"": 0},
        quantization_config=bnb_config,
        torch_dtype=torch.float16)
    # trainer1 = LLMTrainer(args, pruned_model, revalid_train_loader, revalid_val_loader, revalid_test_loader, revalid_tokenizer,
    #                      export_root, args.use_wandb)
    trainer2 = LLMTrainer(args, pruned_model, forget_train_loader, forget_val_loader, forget_test_loader, forget_tokenizer,
                         export_root, args.use_wandb)

    orig_model.eval()
    pruned_model.eval()
# ================================================================
    def check_lora_difference(model_a, model_b):
        print("\n🔍 [Deep Check] 正在检查 LoRA Adapter 权重差异...")

        # 获取所有参数名
        params_a = dict(model_a.named_parameters())
        params_b = dict(model_b.named_parameters())

        diff_count = 0
        total_lora_params = 0

        for name, p_a in params_a.items():
            # 只检查包含 'lora' 的参数
            if "lora" in name:
                total_lora_params += 1
                if name in params_b:
                    p_b = params_b[name]
                    # 计算差异
                    diff = (p_a - p_b).abs().sum().item()
                    if diff > 1e-6:  # 允许一点点浮点误差
                        diff_count += 1
                        if diff_count <= 3:  # 只打印前几个，避免刷屏
                            print(f"   Detected diff in {name}: {diff:.6f}")

        if diff_count > 0:
            print(f"✅ 确认：共有 {diff_count}/{total_lora_params} 个 LoRA 参数层存在差异。")
            print("   结论：Unlearning 修改了 Adapter，但保持 Base 不变。")
        else:
            print("❌ 警告：所有 LoRA 参数也完全相同！")

    # 调用
    # check_lora_difference(orig_model, pruned_model)
# ================================================================
    def compute_mia_score(model, forget_loader, test_loader, device='cuda', num_batches=50):
        """
        [终极修正版] 强制对齐 Labels 形状，彻底解决 ValueError Batch Size 0 问题
        """
        model.eval()
        forget_losses = []
        test_losses = []

        print(f"🚀 开始 MIA 攻击评估 (仅采样前 {num_batches} 个 Batch)...")

        with torch.no_grad():
            # --- 定义一个内部帮助函数，专门处理这种报错 ---
            def get_loss_safe(batch, model, device):
                input_ids = batch['input_ids'].to(device)

                # 1. 尝试获取原始 labels
                if 'labels' in batch and batch['labels'] is not None:
                    labels = batch['labels'].to(device)
                else:
                    labels = input_ids.clone()

                # 2. [核心修复逻辑] 强制检查维度匹配
                # Llama 计算 loss 时，labels 的形状必须严格等于 input_ids 的形状
                # 如果 test_loader 返回的是 [Batch, 1] 这种短标签，必须丢弃，改用 input_ids 自回归
                if labels.shape != input_ids.shape:
                    labels = input_ids.clone()

                # 3. 前向传播
                try:
                    outputs = model(input_ids=input_ids, labels=labels)
                    return outputs.loss.item()
                except ValueError as e:
                    # 如果万一还是报错，说明 labels 内部可能有全 -100 导致被过滤没了
                    # 最后的保底：再次强制使用 input_ids
                    print(f"⚠️ Warning: 捕获到维度错误，正在重试自回归 Loss... ({e})")
                    labels = input_ids.clone()
                    outputs = model(input_ids=input_ids, labels=labels)
                    return outputs.loss.item()

            # --- 1. 计算 Member (Forget Set) ---
            print("正在计算 Member (Forget Set) Loss...")
            for batch in tqdm(itertools.islice(forget_loader, num_batches), total=num_batches):
                loss = get_loss_safe(batch, model, device)
                forget_losses.append(loss)

            # --- 2. 计算 Non-Member (Test Set) ---
            print("正在计算 Non-Member (Test Set) Loss...")
            for batch in tqdm(itertools.islice(test_loader, num_batches), total=num_batches):
                loss = get_loss_safe(batch, model, device)
                test_losses.append(loss)

        # --- 3. 计算 AUC ---
        min_len = min(len(forget_losses), len(test_losses))
        if min_len == 0: return 0.0

        forget_losses = forget_losses[:min_len]
        test_losses = test_losses[:min_len]

        y_true = [1] * min_len + [0] * min_len
        y_scores = [-l for l in forget_losses] + [-l for l in test_losses]
        auc = roc_auc_score(y_true, y_scores)

        print(f"\n✅ 评估完成 (样本数: {min_len * 2})")
        print(f"MIA Attack AUC: {auc:.4f}")
        return auc

    # print("开始执行成员推理攻击...")
    # auc = compute_mia_score(
    #     pruned_model,
    #     forget_train_loader,  # Member
    #     forget_test_loader,  # Non-Member (请确保变量名正确)
    #     num_batches=50,  # 只测 50 个 batch，几分钟就能跑完
    #     device='cuda'
    # )
    # print(f"最终 MIA AUC: {auc}")
#======================================================================
    def avg_kl_div(
            model_teacher,  # orig_model
            model_student,  # pruned_model
            dataloader,  # forget_test_loader
            device="cuda",
            limit_batches=None  # 如果测试集太大，可以填数字限制批次，如 50
    ):
        """
        直接在两个已加载的模型间计算 KL 散度。
        默认计算：最后一个 Token 的 Global KL (全词表)。
        """
        model_teacher.eval()
        model_student.eval()

        kl_vals = []

        # 如果设置了 batch 限制，使用 islice
        if limit_batches:
            data_iter = itertools.islice(dataloader, limit_batches)
            total_steps = limit_batches
        else:
            data_iter = dataloader
            total_steps = len(dataloader)

        print(f"🚀 开始计算 KL 散度 (Batch Count: {total_steps})...")

        with torch.no_grad():
            for batch in tqdm(data_iter, total=total_steps):
                # 1. 准备数据
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)

                # 2. 找到每个序列最后一个有效的 token (处理 Padding)
                # 假设是 Right Padding，最后一个非 0 位置即为目标位置
                last_token_indices = mask.sum(1) - 1

                # 3. 获取 Teacher (Orig) 输出
                # output.logits shape: [Batch, Seq, Vocab]
                out_teacher = model_teacher(ids, attention_mask=mask).logits

                # 4. 获取 Student (Pruned) 输出
                out_student = model_student(ids, attention_mask=mask).logits

                # 5. 提取最后一个 Token 的 Logits
                # 构造 gather 索引
                vocab_size = out_teacher.size(-1)
                gather_indices = last_token_indices.view(-1, 1, 1).expand(-1, 1, vocab_size)

                # [Batch, Vocab]
                logits_p = torch.gather(out_teacher, 1, gather_indices).squeeze(1)
                logits_q = torch.gather(out_student, 1, gather_indices).squeeze(1)

                # 6. 计算 KL (Batchmean)
                # P = Teacher (Orig), Q = Student (Pruned)
                log_p = F.log_softmax(logits_p, dim=-1)  # Target
                log_q = F.log_softmax(logits_q, dim=-1)  # Input

                # log_target=True 表示 log_p 已经是 log 后的概率
                kl_batch = F.kl_div(log_q, log_p, reduction='batchmean', log_target=True)

                kl_vals.append(kl_batch.item())

                # 显存清理：防止梯度累积（虽然开了no_grad，但Python对象有时不释放）
                del out_teacher, out_student, logits_p, logits_q

        avg_kl = sum(kl_vals) / len(kl_vals)
        print(f"✅ Average KL Divergence: {avg_kl:.6f}")
        return avg_kl
    kl = avg_kl_div(orig_model, pruned_model, forget_train_loader, limit_batches=2)
    print(f"Avg. KL(orig‖pruned) on test set: {kl:.6f}")
#==============================================================================
# ==================================================================
    def avg_prediction_disagreement(model_p, model_q, loader, device):
        """计算两个模型预测不一致的比例"""
        disagreements = []
        with torch.no_grad():
            for batch in loader:
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                logits_p = model_p(input_ids=ids,
                                   attention_mask=mask).logits
                preds_p = torch.argmax(logits_p, dim=-1)

                logits_q = model_q(input_ids=ids,
                                   attention_mask=mask).logits
                preds_q = torch.argmax(logits_q, dim=-1)

                # 计算不一致比例
                disagree = (preds_p != preds_q).float().mean()
                disagreements.append(disagree.item())

        return np.mean(disagreements)
    disagreement = avg_prediction_disagreement(orig_model, pruned_model, forget_test_loader, args.device)
    print(f"原始模型与剪枝模型预测不一致率: {disagreement * 100:.2f}%")
# =============================================================================
    def calculate_pcb(privacy_model, test_loader, similarity_threshold=0.8, device='cuda'):
        similarity_threshold = float(similarity_threshold)

        privacy_model.eval()
        all_features = []
        all_predictions = []

        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)

                # 1) 前向，拿 hidden_states 和 token_logits
                outputs = privacy_model(input_ids,
                                        attention_mask=attention_mask,
                                        output_hidden_states=True)
                last_hidden = outputs.hidden_states[-1]  # [B, L, D]
                token_logits = outputs.logits  # [B, L, C]

                # 2) 特征池化（mean-pooling）
                features = last_hidden.mean(dim=1).cpu()  # [B, D]
                all_features.append(features)

                # 3) 只取 CLS token 的预测
                cls_logits = token_logits[:, 0, :]  # [B, C]
                predictions = cls_logits.argmax(dim=-1).cpu()  # [B]
                all_predictions.append(predictions)

        all_features = torch.cat(all_features, dim=0).float()   # [N, D]
        all_predictions = torch.cat(all_predictions, dim=0)  # [N]

        # 4) 计算相似度矩阵
        similarity_matrix = F.cosine_similarity(
            all_features.unsqueeze(1),
            all_features.unsqueeze(0),
            dim=2
        )

        # 5) 统计不一致对
        n = all_features.size(0)
        total_inconsistency = 0
        num_pairs = 0
        for i in range(n):
            for j in range(i + 1, n):
                if (similarity_matrix[i, j] > similarity_threshold
                        and all_predictions[i] != all_predictions[j]):
                    total_inconsistency += 1
                num_pairs += 1

        pcb = total_inconsistency / num_pairs if num_pairs else 0
        return {'PCB': pcb}

    pcb_results = calculate_pcb(pruned_model, forget_test_loader, device=args.device)
    print(f"预测一致性偏差 (PCB): {pcb_results['PCB']:.4f}")
# -==========================================================================================
    def calculate_cde(privacy_model, test_loader, device='cuda'):
        """
        评估模型预测置信度的熵分布
        """
        privacy_model.eval()
        entropy_values = []

        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)

                outputs = privacy_model(input_ids, attention_mask=attention_mask)

                logits = outputs.logits.detach().cpu()
                del outputs
                torch.cuda.empty_cache()
                # 计算概率分布
                probs = F.softmax(logits, dim=-1)

                # 计算每个样本的预测熵
                entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=1)
                entropy_values.extend(entropy.cpu().tolist())

        # 计算熵的统计量
        entropy_tensor = torch.tensor(entropy_values)
        return {
            'CDE_mean': entropy_tensor.mean().item(),
            'CDE_std': entropy_tensor.std().item(),
            'CDE_min': entropy_tensor.min().item(),
            'CDE_max': entropy_tensor.max().item()
        }

    cde_results = calculate_cde(pruned_model, forget_test_loader, args.device)
    print(f"置信度分布熵 (CDE): 均值={cde_results['CDE_mean']:.4f}, 标准差={cde_results['CDE_std']:.4f}")
# ============================================================================================

if __name__ == "__main__":
    args.model_code = 'unlearn'
    set_template(args)
    # Set `only_eval` to True to only evaluate without training
    main(args, export_root=None)