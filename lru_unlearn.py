import os
import torch

os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import wandb
import argparse

from config import *
from model import *
from dataloader import *
from trainer import *

from pytorch_lightning import seed_everything

try:
    os.environ['WANDB_PROJECT'] = PROJECT_NAME
except:
    print('WANDB_PROJECT not available, please set it in config.py')


def main(args, export_root=None):
    seed_everything(args.seed)
    forget_train_loader, forget_val_loader, forget_test_loader = dataloader_factory(args, unlearn_type="fg")
    # revalid_train_loader, revalid_val_loader, revalid_test_loader = dataloader_factory(args, unlearn_type="re")
    model = LRURec(args)
    if export_root == None:
        export_root = EXPERIMENT_ROOT + '/' + args.model_code + '/' + args.dataset_code

    # trainer = LRUTrainer(args, model, revalid_train_loader, revalid_val_loader, revalid_test_loader, export_root,
    #                      args.use_wandb)
    trainer = LRUTrainer(args, model, forget_train_loader, forget_val_loader, forget_test_loader, export_root,
                         args.use_wandb)
    trainer.train()
    trainer.test()

    trainer.generate_candidates(os.path.join("xx", 'unlearn_retrieved.pkl'))


if __name__ == "__main__":
    args.model_code = 'unlru'
    set_template(args)
    main(args, export_root=None)

    # # searching best hyperparameters
    # for decay in [0, 0.01]:
    #     for dropout in [0, 0.1, 0.2, 0.3, 0.4, 0.5]:
    #         args.weight_decay = decay
    #         args.bert_dropout = dropout
    #         args.bert_attn_dropout = dropout
    #         export_root = EXPERIMENT_ROOT + '/' + args.model_code + '/' + args.dataset_code + '/' + str(decay) + '_' + str(dropout)
    #         main(args, export_root=export_root)