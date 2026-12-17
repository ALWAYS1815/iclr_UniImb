import json
import os
from pathlib import Path

import torch


def read_fixed_split(dataset, args):
    path = Path(os.environ["UNIIMB_SPLIT_FILE"])
    document = json.loads(path.read_text())
    if document["dataset"] != args.dataset or document["seed"] != args.seed or args.runs != 1:
        raise ValueError(f"Split {path} applies to one seed and dataset only")
    indices = [torch.tensor(document[key], dtype=torch.long)
               for key in ("train", "validation", "test")]
    if not torch.equal(torch.cat(indices).sort().values, torch.arange(len(dataset))):
        raise ValueError(f"Split {path} is not a disjoint partition of the dataset")
    for name, index in zip(("train", "validation", "test"), indices):
        counts = torch.bincount(args.y[index], minlength=args.n_class).tolist()
        if counts != document["class_counts"][name]:
            raise ValueError(f"Split {path} disagrees with the loaded graph labels in {name}")
    args.c_train_num = document["class_counts"]["train"]
    args.c_val_num = document["class_counts"]["validation"]
    return tuple(dataset[index] for index in indices)
