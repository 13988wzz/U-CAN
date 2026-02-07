from trainer import ssd
from trainer import test
from trainer import newloss
from safetensors.torch import load_file as safe_load_file
from dataloader import *
from trainer import chain_new
from trainer import *
from transformers import BitsAndBytesConfig
from pytorch_lightning import seed_everything
from model import LlamaForCausalLM
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    AutoPeftModelForCausalLM
)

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
    model = LlamaForCausalLM.from_pretrained('XX',
                                            quantization_config=bnb_config, device_map="auto")


    model.config.use_cache = True

    trainer = LLMTrainer(args, model, forget_train_loader, forget_val_loader, forget_test_loader, forget_tokenizer,
                         export_root, args.use_wandb)
    # trainer = LLMTrainer(args, model, revalid_train_loader, revalid_val_loader, revalid_test_loader, revalid_tokenizer,
    #                      export_root, args.use_wandb)

    model.eval()
    print("the begin")
    # trainer.test(revalid_test_retrieval)
    print("=================================")
    trainer.test(forget_test_retrieval)

if __name__ == "__main__":
    args.model_code = 'unlearn'
    set_template(args)
    # Set `only_eval` to True to only evaluate without training
    main(args, export_root=None)
