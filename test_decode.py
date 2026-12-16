import torch
from litgpt import GPT, Config

from benchmark import cached_decode


def test_cached_decode_matches_full_prefix_and_reuses_buffers():
    torch.manual_seed(42)
    model = GPT(
        Config(
            n_layer=1,
            n_head=2,
            n_embd=16,
            block_size=12,
            vocab_size=32,
            padding_multiple=1,
        )
    ).eval()
    prompts = [torch.tensor([[2, 4, 6]]), torch.tensor([[5, 7]])]
    expected = []
    with torch.inference_mode():
        for prefix in prompts:
            for _ in range(5):
                token = model(prefix)[:, -1].argmax(-1, keepdim=True)
                prefix = torch.cat((prefix, token), dim=1)
            expected.append(prefix[:, -5:])
        model.set_kv_cache(batch_size=1, max_seq_length=8)
        cache = model.transformer.h[0].attn.kv_cache
        for prompt, reference in zip(prompts, expected):
            starts = []
            output = cached_decode(
                model, prompt, 5, lambda starts=starts: starts.append(True)
            )
            assert starts == [True]
            assert torch.equal(output, reference)
            assert model.transformer.h[0].attn.kv_cache is cache
