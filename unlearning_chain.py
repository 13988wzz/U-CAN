from trainer import chain_new
import os, torch, torch.nn as nn
from transformers import BitsAndBytesConfig
import traceback
from model import LlamaForCausalLM
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    PeftModel,
    AutoPeftModelForCausalLM
)
from dataloader import *
from trainer import *
from pytorch_lightning import seed_everything
from config import *
try:
    from thop import profile
    THOP_AVAILABLE = True
except ImportError:
    profile = None
    THOP_AVAILABLE = False
    print("Warning: thop not installed. FLOPs calculation will be skipped.")

def main(args, export_root=None):
    seed_everything(args.seed)

    if export_root is None:
        export_root = EXPERIMENT_ROOT + '/' + args.llm_base_model.split('/')[-1] + '/' + args.dataset_code

    # ---------- 1) 数据 ----------
    forget_train_loader, forget_val_loader, forget_test_loader, forget_tokenizer, forget_test_retrieval = \
        dataloader_factory(args, unlearn_type="fg")
    revalid_train_loader, revalid_val_loader, revalid_test_loader, revalid_tokenizer, revalid_test_retrieval \
        = dataloader_factory(args, unlearn_type="re")

    # ---------- 2) 4bit 基座 ----------
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )
    orig_model = AutoPeftModelForCausalLM.from_pretrained("XX",
                                                          device_map={"": 0},
                                                          quantization_config=bnb_config,
                                                          torch_dtype=torch.float16)
    base_dir = "XX"
    model = LlamaForCausalLM.from_pretrained(base_dir, quantization_config=bnb_config)

    model.config.use_cache = False

    model = prepare_model_for_kbit_training(model)

    model = PeftModel.from_pretrained(
        model,
        base_dir,
        is_trainable=True
    )
    trainer = LLMTrainer(args, model, forget_train_loader, forget_val_loader, forget_test_loader, forget_tokenizer,
                         export_root, args.use_wandb)
    trainer = LLMTrainer(args, model, revalid_train_loader, revalid_val_loader, revalid_test_loader, revalid_tokenizer,
                         export_root, args.use_wandb)
    pert = chain_new.ParameterPerturber(
        model,
        device="cuda",

        gap_margin=0.5,
        lambda_fisher=0.3,
        risk_threshold=0.2,


        alpha_ceiling=0.1,
        decay_beta=2.0,


        skip_lora=False,
        skip_lora_B=False,
        max_global_changed_frac=1.0,
    )

    # hook_filter = [".lora_A", ".lora_B", ".lora_A.default", ".lora_B.default"]
    hook_filter = ["lora_A", "lora_B"]
    pert.use_quantile_tau = True
    pert.tau_p_quantile = 0.90

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


    start_time = time.time()

    pert.collect_activation_stats(
        forget_train_loader,
        tag="Sf",
        max_batches=32, max_tokens=300_000,
        log_every=5,
        hook_name_filter=hook_filter,
    )
    pert.collect_activation_stats(
        revalid_train_loader,
        tag="Sr",
        max_batches=32, max_tokens=300_000,
        log_every=5,
        hook_name_filter=hook_filter,
    )

    pert._init_linear_dict_once()

    manual_dict = {}
    for n, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and (("lora_A" in n) or ("lora_B" in n)):
            if "default" in n:
                manual_dict[n] = m
    pert.linear_dict = manual_dict
    try:
        pert.risk_from_fisher_diagonal(
            dataloader=forget_train_loader,
            max_seq_tokens=128,
            max_batches=4
        )
    except Exception as e:
        traceback.print_exc()
    model, risk = pert.prune_with_guardrails(plan_only=False)
    end_time = time.time()

    for name, param in model.named_parameters():
        if "lora" in name and param.requires_grad:
            orig_param = orig_model.get_parameter(name)
            diff = (param.data - orig_param.data).abs().sum().item()
            print(f"Layer: {name}")
            print(f"Difference (L1 Norm): {diff}")

    save_dir = "XX"
    os.makedirs(save_dir, exist_ok=True)

    model.save_pretrained(save_dir, safe_serialization=False)

    print("The model has been saved to:", save_dir)
    print("The end")


if __name__ == "__main__":
    args.model_code = 'unlearn'
    set_template(args)
    main(args, export_root=None)