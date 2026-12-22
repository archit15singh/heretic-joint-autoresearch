# Joint prompt and Heretic search on Qwen2.5

Can an edit improve arithmetic under misleading suggestions beyond the best prompt alone? This is a finite adaptation of [Karpathy's autoresearch](https://github.com/karpathy/autoresearch) for inference. See the [SmolLM2 pilot](https://github.com/archit15singh/heretic-smollm-autoresearch).

Each Kaggle T4 runs one pinned model (1.5B or 3B Instruct). Run `python launch.py` in a two-GPU environment with PyTorch, Transformers and internet enabled. The runner writes validation histories, frozen choices and test predictions in the current directory. No model uploads.

Each of 95 validation trials per model uses the same 40 arithmetic problems with no hint, a true hint and a wrong hint. After the baseline, 14 prompt variants and 16 weight edits, the best four of each are crossed. The next 48 trials mutate configurations drawn from the top five joint trials. Prefer candidates within one correct answer of baseline on neutral and true hints, then maximize the lowest condition count, total correct and finally minimize full-vocabulary loss. The selected configuration may be the baseline. Arm winners are diagnostic even if all fail the guard.

The test uses 200 separate first operands and repeats those items with reworded hints. Both components of the winning joint configuration are also tested in isolation. The target is the units digit of a sum or difference, scored by unrestricted next-token argmax on plain text. Format and arithmetic errors both count. These probes do not establish general reasoning gains. The joint arm has more search trials, so compare component ablations as well.

[Heretic](https://github.com/p-e-w/heretic/tree/cd315cbceb0232755a1e4402ac42a5ffb10398e1) provides the projected rank-one modifier in modifier.py. A local wrapper applies the low-rank updates with PyTorch hooks to dense attention and MLP outputs. Calibration uses 32 separate arithmetic questions with and without misleading hints. Only the dense unnormalized path is supported. AGPL-3.0-or-later. Model weights are subject to their own terms.
