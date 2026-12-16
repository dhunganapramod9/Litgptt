"""Compare greedy, batch-one decode on a shared local HF and LitGPT checkpoint."""

import argparse
import json
import statistics
import time
from contextlib import nullcontext

import torch
import transformers
from litgpt import LLM
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria


def cached_decode(model, prompt, count, start):
    """Overwrite the prompt region and expose only the valid cache prefix."""
    length = prompt.size(1)
    positions = torch.arange(length + count, device=prompt.device)
    output = prompt.new_empty((1, count))
    logits = model(prompt, input_pos=positions[:length], input_pos_maxp1=length)
    output[:, 0] = logits[:, -1].argmax(-1)
    start()
    for i in range(1, count):
        pos = length + i - 1
        logits = model(
            output[:, i - 1 : i],
            input_pos=positions[pos : pos + 1],
            input_pos_maxp1=pos + 1,
        )
        output[:, i] = logits[:, -1].argmax(-1)
    return output


class FirstToken(StoppingCriteria):
    """Mark the first generated token without transferring each token to CPU."""

    def __init__(self, start):
        self.start = start

    def __call__(self, input_ids, scores, **kwargs):
        if self.start is not None:
            self.start()
            self.start = None
        return False


@torch.inference_mode()
def benchmark(args):
    cuda = args.device == "cuda"
    dtype = torch.float16 if cuda else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    prompt = tokenizer(args.prompt, return_tensors="pt").input_ids.to(args.device)
    hf = (
        AutoModelForCausalLM.from_pretrained(args.checkpoint, dtype=dtype)
        .to(args.device)
        .eval()
    )
    llm = LLM.load(args.checkpoint, distribute=None)
    capacity = prompt.size(1) + args.tokens
    if not prompt.size(1) or capacity > llm.config.block_size:
        raise ValueError(
            "Provide a nonempty prompt and output that fit the context window."
        )
    llm.distribute(
        accelerator=args.device,
        devices=1,
        precision="16-true" if cuda else "32-true",
        quantize="bnb.int8" if cuda and args.int8 else None,
        fixed_kv_cache_size=capacity,
    )
    model = llm.model.module
    if args.int8 and not cuda:
        torch.ao.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8, inplace=True
        )

    def baseline(start):
        return hf.generate(
            prompt,
            attention_mask=torch.ones_like(prompt),
            use_cache=True,
            max_new_tokens=args.tokens,
            do_sample=False,
            num_beams=1,
            eos_token_id=None,
            pad_token_id=0,
            stopping_criteria=[FirstToken(start)],
        )[:, prompt.size(1) :]

    def candidate(start):
        return cached_decode(model, prompt, args.tokens, start)

    def now():
        if cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    def measure(run):
        starts = []
        output = run(lambda: starts.append(now()))
        elapsed = now() - starts[0]
        if output.shape != (1, args.tokens):
            raise RuntimeError("Generation ended early")
        return output, (args.tokens - 1) / elapsed

    reference, _ = measure(baseline)
    actual, _ = measure(candidate)
    rates = {"hf": [], "litgpt": []}
    runs = [("hf", baseline), ("litgpt", candidate)]
    for _ in range(args.repeats):
        for name, run in runs:
            _, rate = measure(run)
            rates[name].append(rate)
        runs.reverse()

    if args.trace or args.nvtx:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if cuda:
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with (
            torch.profiler.profile(activities=activities)
            if args.trace
            else nullcontext() as profile
        ):
            for name, run in runs:
                with (
                    torch.cuda.nvtx.range(name)
                    if args.nvtx
                    else torch.profiler.record_function(name)
                ):
                    measure(run)
        if args.trace:
            profile.export_chrome_trace(args.trace)

    medians = {key: statistics.median(values) for key, values in rates.items()}
    print(
        json.dumps(
            {
                **vars(args),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "gpu": torch.cuda.get_device_name() if cuda else None,
                "threads": torch.get_num_threads(),
                "prompt_tokens": prompt.size(1),
                "timed_tokens": args.tokens - 1,
                "matching_tokens": (actual == reference).sum().item(),
                "tokens_per_second": rates,
                "median_tokens_per_second": medians,
                "speedup": medians["litgpt"] / medians["hf"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--prompt", default="Explain why the sky appears blue.")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    parser.add_argument("--int8", action="store_true")
    parser.add_argument(
        "--trace", help="Write a separate PyTorch Profiler Chrome trace"
    )
    parser.add_argument(
        "--nvtx", action="store_true", help="Label an extra run for Nsight Systems"
    )
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.tokens < 2 or args.repeats < 1 or (args.nvtx and args.device != "cuda"):
        parser.error("Need at least two tokens, one repeat, and CUDA for NVTX.")
    benchmark(args)
