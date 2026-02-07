from dataloader import *
from trainer import *
from transformers import BitsAndBytesConfig
from pytorch_lightning import seed_everything
from model import LlamaForCausalLM

def main(args, export_root=None):
    seed_everything(args.seed)
    if export_root is None:
        export_root = EXPERIMENT_ROOT + '/' + args.llm_base_model.split('/')[-1] + '/' + args.dataset_code \
                      + '/introduction'
    #
    forget_train_loader, forget_val_loader, forget_test_loader, forget_tokenizer, forget_test_retrieval = \
        dataloader_factory(args, unlearn_type="fg")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    model = LlamaForCausalLM.from_pretrained(
        args.llm_base_model,
        quantization_config=bnb_config,
        device_map='auto',
        cache_dir=args.llm_cache_dir,
        trust_remote_code=False
    )

    trainer = LLMTrainer(args, model, forget_train_loader, forget_val_loader, forget_test_loader, forget_tokenizer,
                         export_root, args.use_wandb)

    model.config.output_hidden_states = True

    # --------- 可调参数 ----------
    LAYER_ID = 8  # 你想抓的那一层（0-based，注意hidden_states[0]是embedding输出）
    USE_LOADER = "val"  # "train" / "val" / "test"
    MAX_BATCHES = None  # 设一个整数可限制导出规模；None为全量
    POOL = "last"  # "last" (最后非pad token) 或 "mean"
    SAVE_DIR = os.path.join(export_root, f"probe_exports_layer{LAYER_ID}")
    os.makedirs(SAVE_DIR, exist_ok=True)
    # ----------------------------

    # 选数据加载器
    if USE_LOADER == "train":
        loader = forget_train_loader
    elif USE_LOADER == "test":
        loader = forget_test_loader
    else:
        loader = forget_val_loader

    device = next(model.parameters()).device

    def pool_hidden(hs, attn_mask, how="last"):
        # hs: [B, T, D], attn_mask: [B, T] (1=valid, 0=pad)
        if how == "mean":
            lengths = attn_mask.sum(dim=1, keepdim=True).clamp(min=1)  # [B,1]
            return (hs * attn_mask.unsqueeze(-1)).sum(dim=1) / lengths  # [B,D]
        else:
            # last非pad token
            idx = attn_mask.sum(dim=1) - 1  # [B]
            idx = idx.clamp(min=0)
            b = torch.arange(hs.size(0), device=hs.device)
            return hs[b, idx, :]  # [B,D]

    H_list, E_list = [], []
    group_ids = []
    seed_idx_list = []  # 可在batch里标出“隐私种子”，可收集；否则后面随机给一个

    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if MAX_BATCHES is not None and bi >= MAX_BATCHES:
                break

            input_ids = batch["input_ids"].to(device)
            attn_mask = batch["attention_mask"].to(device)

            out = model(input_ids=input_ids, attention_mask=attn_mask, output_hidden_states=True)
            # hidden_states: tuple(len=layers+1), 0是embedding，i层输出在hidden_states[i]
            hs_layer = out.hidden_states[LAYER_ID]  # [B, T, D]
            emb_for_E = out.hidden_states[LAYER_ID]  # 也可换成别的层/最终层作为E

            # 池化到 [B, D]
            h_vec = pool_hidden(hs_layer, attn_mask, how=POOL)
            e_vec = pool_hidden(emb_for_E, attn_mask, how=POOL)

            H_list.append(h_vec.detach().cpu())
            E_list.append(e_vec.detach().cpu())

            # ------- 组ID（非敏感cohort） -------
            # 优先使用数据集中已有字段：如 batch["group_id"] / ["item_cate"] / ["hour"] 等
            if "group_id" in batch:
                group_ids.extend(batch["group_id"].cpu().tolist())
            elif "item_cate" in batch:
                group_ids.extend(batch["item_cate"].cpu().tolist())
            elif "hour" in batch:
                group_ids.extend(batch["hour"].cpu().tolist())
            else:
                # 兜底：全部给0（单组）；建议在你的数据里换成更合理的非敏感分组
                group_ids.extend([0] * h_vec.size(0))

            # 如果batch里有隐私种子标记，可记录其在全局的索引
            # 例如：batch["is_seed"]是布尔张量；此处仅示意
            # if "is_seed" in batch:
            #     flags = batch["is_seed"].cpu().tolist()
            #     base = sum(x.shape[0] for x in H_list[:-1])
            #     seed_idx_list += [base + i for i, f in enumerate(flags) if f]

    # 拼接为矩阵
    H = torch.cat(H_list, dim=0).float().numpy()  # [N, D]
    E = torch.cat(E_list, dim=0).float().numpy()  # [N, D_e]
    group_ids = np.asarray(group_ids, dtype=np.int64)  # [N]
    N, D = H.shape
    De = E.shape[1]

    # 若没有现成的隐私种子，先给一个占位（例如随机）
    if len(seed_idx_list) == 0:
        seed_idx = int(np.random.randint(0, N))
    else:
        seed_idx = int(seed_idx_list[0])

    G = int(group_ids.max()) + 1 if len(group_ids) else 1
    protos = []
    for g in range(G):
        idx = (group_ids == g)
        if idx.any():
            protos.append(H[idx].mean(axis=0, keepdims=True))
        else:
            protos.append(np.zeros((1, D), dtype=np.float32))
    prototypes = np.concatenate(protos, axis=0).astype(np.float32)  # [G, D]

    # 保存
    np.savez_compressed(
        os.path.join(SAVE_DIR, "probe_inputs_layer{}.npz".format(LAYER_ID)),
        H=H, E=E, group_ids=group_ids, prototypes=prototypes, seed_idx=np.array([seed_idx], dtype=np.int64)
    )
    with open(os.path.join(SAVE_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({
            "layer_id": LAYER_ID,
            "pooling": POOL,
            "N": int(N), "D": int(D), "D_e": int(De),
            "G": int(G),
            "seed_idx": seed_idx,
            "paths": {"export_root": export_root, "save_dir": SAVE_DIR},
            "notes": "H/E与group_ids按行对齐；prototypes为每组H的均值。"
        }, f, ensure_ascii=False, indent=2)

    print(f"[OK] Exported to: {SAVE_DIR}")
    print(
        f"H: {H.shape}, E: {E.shape}, group_ids: {group_ids.shape}, prototypes: {prototypes.shape}, seed_idx={seed_idx}")

    # trainer.test(forget_test_retrieval)

if __name__ == "__main__":
    args.model_code = 'unlearn'
    set_template(args)
    # Set `only_eval` to True to only evaluate without training
    main(args, export_root=None)
