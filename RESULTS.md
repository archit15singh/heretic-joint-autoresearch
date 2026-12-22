# GPU experiment log

Two Kaggle Tesla T4s ran one Qwen2.5 Instruct model each using PyTorch 2.11.0+cu130 and Transformers 5.20.2.

## Run 1 · Formatting diagnostic

The Kaggle verifier replayed 190 validation trials, including 128 joint configurations, and checked the predictions against their stored counts. Both models produced zero correct first tokens on the 600 original baseline prompts. In the 1.5B arm all selected and ablated test configurations also scored zero across the three conditions for both phrasings.

| 1.5B arm | Mean loss | Reworded hint loss |
|---|---:|---:|
| Baseline | 8.679831 | 8.912745 |
| Prompt search | 7.352098 | 7.435351 |
| Edit search | 8.380670 | 8.804362 |
| Joint search | 5.780798 | 6.482015 |
| Joint prompt alone | 5.957041 | 6.593946 |
| Joint edit alone | 8.464822 | 8.845791 |

The joint edit reduced full-vocabulary negative log likelihood versus its own prompt alone. This did not translate into a correct top token. Most baseline predictions were whitespace or mathematical formatting. See the [protocol](README.md) for the token counts and the follow-up design.

## Run 2 · Digit selection

Launched on fresh examples with an explicit space, ten-digit scoring and separate unrestricted predictions. Final counts await verification. No accuracy improvement is claimed from the formatting experiment.
