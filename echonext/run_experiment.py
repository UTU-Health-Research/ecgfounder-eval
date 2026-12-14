#!/usr/bin/env python

import torch
from finetune_echonext import run_train

RANDOM_POOL = [
    682518509, 907155041, 522203693, 401004104, 357998652,
    7470582, 250404686, 641533588, 681178597, 32798244,
    774109525, 813847916, 651365891, 289500095, 935187600,
    226997867, 258551585, 497974451, 731652058, 856658875,
    442290084, 627849838, 2286024, 283396159, 861097395
]

def get_seed(seed_id):
    if seed_id < 0 or seed_id >= len(RANDOM_POOL):
        return 42
    else:
        return RANDOM_POOL[seed_id]

if __name__ == "__main__":
    import argparse
    import sys
    import yaml

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", help="config file", type=str, required=True)
    parser.add_argument("--model-cp", help="model checkpoint to load", type=str, default="")
    parser.add_argument("--report-file", help="file with evaluation results", type=str, required=True)
    #parser.add_argument("--train", help="run training", action="store_true")
    #parser.add_argument("--eval", help="run evaluation", action="store_true")
    parser.add_argument("--experiment-id", help="experiment id (for random seed)",
            default=-1, type=int)
    parser.add_argument("--subsample-size", help="subsample of the training set",
            default=-1, type=int)
    parser.add_argument("--storage", help="add prefix to paths in config",
            default=".", type=str)
    args = parser.parse_args()

    try:
        with open(args.config) as f:
            config = yaml.safe_load(f)
    except:
        print("Config file error.")
        sys.exit(1)

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    print("device", device)
    print("using", args.storage, "as storage")
    print("model checkpoint path", args.model_cp)
    seed = get_seed(args.experiment_id)
    print("random seed", seed)

    run_train(config, args.storage, args.model_cp, args.subsample_size, args.report_file, device, seed)

