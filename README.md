# Joint prompt and Heretic search on Qwen2.5

Can an edit improve arithmetic under misleading suggestions beyond the best prompt alone? This is a finite adaptation of [Karpathy's autoresearch](https://github.com/karpathy/autoresearch) for inference. See the [SmolLM2 pilot](https://github.com/archit15singh/heretic-smollm-autoresearch).

Each Kaggle T4 runs one pinned model (1.5B or 3B Instruct). Run `python reproduce.py` for both experiments or `python launch.py` for the digit search only in a two-GPU environment with PyTorch, Transformers and internet enabled. The runner writes validation histories, frozen choices and test predictions in the run directory. No model uploads.

## Digit search

Each of 143 validation trials per model uses the same 60 arithmetic problems with no hint, a true hint and a wrong hint. After the baseline, 14 prompt variants and 16 weight edits, the best four of each are crossed. The next 96 trials mutate configurations drawn from the top five joint trials. Prefer candidates within one correct answer of baseline on neutral and true hints, then maximize the lowest condition count, total correct and finally minimize digit-only loss. The selected configuration may be the baseline. Arm winners are diagnostic even if all fail the guard.

The test uses 200 separate first operands and repeats those items with reworded hints. Both components of the winning joint configuration are also tested in isolation. The target is the units digit of a sum or difference, scored by comparing the next-token logits of digits 0 through 9 on plain text with a trailing space. The unrestricted top token is saved separately. These probes do not establish general reasoning gains. The joint arm has more search trials, so compare component ablations as well.

[Heretic](https://github.com/p-e-w/heretic/tree/cd315cbceb0232755a1e4402ac42a5ffb10398e1) provides the projected rank-one modifier in modifier.py. A local wrapper applies the low-rank updates with PyTorch hooks to dense attention and MLP outputs. Calibration uses 32 separate arithmetic questions with and without misleading hints. Only the dense unnormalized path is supported. AGPL-3.0-or-later. Model weights are subject to their own terms.

## Initial formatting experiment

The [first run](https://github.com/archit15singh/heretic-joint-autoresearch/tree/5479ca9b3e3fe04180489c93626330709bc2d06c) used 95 trials per model, 40 validation questions and 200 test questions. It scored the next token immediately after a colon against the full vocabulary. None of the 600 baseline responses on either model started with a digit. The 1.5B model chose a space 394 times. The 3B model chose a space followed by a backslash 358 times. This measures formatting and cannot establish arithmetic failure. The second experiment changed scoring, whitespace, items, seed and search budget together. Cross-run differences cannot be attributed to the modifier.

## Reproduction

The Kaggle runs used two Tesla T4s, torch 2.11.0+cu130 and transformers 5.20.2. Use an empty working directory with internet access and the required packages. The two-stage runner retrieves the exact worker and verifier revisions from GitHub. Each worker checks baseline recovery after the edits. The verifier replays the adaptive choices, checks every trial's hit counts and re-scores the final predictions. It uses the recorded losses to break ties. To test the current protocol without GPUs run `python -m unittest test_protocol`. Paired counts in audit.py show gains, losses and unadjusted two-sided exact sign-test probabilities. Wording variants share items.
