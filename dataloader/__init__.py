from datasets import dataset_factory

from .lru import *
from .llm import *
from .unlearn import *
from .utils import *
from .unlearn_lru import *
from torch.utils.data import IterableDataset
def dataloader_factory(args, unlearn_type):
    dataset = dataset_factory(args)
    if args.model_code == 'lru':
        dataloader = LRUDataloader(args, dataset, unlearn_type)
    elif args.model_code == 'llm':
        dataloader = LLMDataloader(args, dataset, unlearn_type)
    elif args.model_code == 'unlearn':
        dataloader = UnlearnDataloader(args, unlearn_type, dataset)
    elif args.model_code == 'unlru':
        dataloader = LRUDataloaderunlearn(args,  unlearn_type, dataset)

    train, val, test = dataloader.get_pytorch_dataloaders()
    if 'llm' in args.model_code:
        tokenizer = dataloader.tokenizer
        test_retrieval = dataloader.test_retrieval
        return train, val, test, tokenizer, test_retrieval
    elif 'unlearn' in args.model_code:
        tokenizer = dataloader.tokenizer
        test_retrieval = dataloader.test_retrieval
        return train, val, test, tokenizer, test_retrieval
    else:
        return train, val, test


def test_subset_dataloader_loader(args):
    dataset = dataset_factory(args)
    if args.model_code == 'lru':
        dataloader = LRUDataloader(args, dataset)
    elif args.model_code == 'llm':
        dataloader = LLMDataloader(args, dataset)

    return dataloader.get_pytorch_test_subset_dataloader()
