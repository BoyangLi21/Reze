"""Run Direct or REZE on one of the paper benchmarks."""

import argparse
import sys
from importlib import import_module
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


QWEN = ("qwen2vl", "qwen25vl", "qwen3vl")
MODELS = (*QWEN, "internvl25", "internvl3", "internvl35", "llava15")


def benchmark(dataset, model, mode):
    """Return the runner and its paper settings. Not every model was tested on every dataset."""
    if dataset == "qvh":
        output = ["--out", f"outputs/qvh_{model}_{mode}.jsonl"]
        if model in ("qwen25vl", "qwen3vl"):
            return "qwen_qvh", ["--model", model, "--mode", mode, *output]
        if model == "qwen2vl" and mode == "direct":
            return "qwen2_direct_qvh", output
        if model in ("qwen2vl", "internvl3"):
            return "internvl_qwen2_qvh", ["--model", model, "--mode", mode, *output]
    elif dataset == "anet" and model == "internvl3":
        return "internvl_activitynet", [
            "run", "--arm", mode, "--annotations", "eval/dataset/activitynet/annotations/anet_val2_test.json",
            "--videos", "eval/dataset/activitynet/videos", "--output", "outputs/anet-internvl3",
        ]
    elif dataset == "anet" and model == "qwen2vl" and mode == "direct":
        return "qwen2_direct", ["--dataset", "anet", "--fps", "2"]
    elif model in QWEN:
        return "qwen", ["--model", model, "--mode", mode, "--dataset", dataset]
    elif dataset == "charades":
        if model in ("internvl25", "internvl3"):
            return "internvl", ["--model", model, "--mode", mode, "--dataset", dataset]
        if model == "internvl35":
            return "internvl35", ["--mode", mode]
        if model == "llava15" and mode == "reze":
            return "llava15", []
    if model == "llava15" and mode == "direct":
        raise ValueError("LLaVA-1.5 is image-only; there is no Direct video baseline.")
    raise ValueError(f"No paper run for {model} / {dataset} / {mode}. See eval/README.md.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
        epilog="For example, add --seg_len 3 --clip_fps 2 to a Qwen REZE run. "
               "Use --runner-help to see the options for the selected benchmark.")
    parser.add_argument("--dataset", choices=("charades", "anet", "qvh"), required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--mode", choices=("reze", "direct"), default="reze")
    parser.add_argument("--runner-help", action="store_true", help="show this model's benchmark options")
    args, extra = parser.parse_known_args(argv)
    try:
        module, settings = benchmark(args.dataset, args.model, args.mode)
    except ValueError as err:
        parser.error(str(err))
    import_module(f"eval.model.{module}").main(["--help"] if args.runner_help else settings + extra)


if __name__ == "__main__":
    main()
