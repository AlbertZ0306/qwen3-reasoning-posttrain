# Reasoning suite summary

> `avg@n` is the mean correctness over n samples per prompt; it is not greedy pass@1.

Completeness gate: **PARTIAL / FAIL**

| Dataset | SFT-20k | GRPO-100 | PPO-100 | DAPO-100 |
|---|---:|---:|---:|---:|
| math500 | 53.50% | 69.00% | 67.07% | 57.88% |
| aime24 | 1.67% | 9.17% | 7.08% | 4.58% |
| aime25 | 3.75% | 11.25% | 10.00% | 3.33% |
| amc23 | 33.59% | 41.25% | 40.62% | 33.12% |
| beyondaime | 0.68% | 2.08% | 0.84% | 0.88% |
| hmmt25 | 0.00% | 2.50% | 2.50% | 0.42% |
| brumo25 | 2.50% | 3.33% | 5.83% | 6.67% |
| minervamath | — | 30.94% | — | 24.91% |
| mmlupro_stem | — | — | — | 38.29% |
| scibench | — | — | — | 26.01% |
| olympiadbench | — | — | — | 12.50% |

## Absolute gain over SFT-20k

| Dataset | GRPO | PPO | DAPO |
|---|---:|---:|---:|
| math500 | +15.50 pp | +13.57 pp | +4.37 pp |
| aime24 | +7.50 pp | +5.42 pp | +2.92 pp |
| aime25 | +7.50 pp | +6.25 pp | -0.42 pp |
| amc23 | +7.66 pp | +7.03 pp | -0.47 pp |
| beyondaime | +1.41 pp | +0.17 pp | +0.20 pp |
| hmmt25 | +2.50 pp | +2.50 pp | +0.42 pp |
| brumo25 | +0.83 pp | +3.33 pp | +4.17 pp |
