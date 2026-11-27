# Reasoning suite summary

> `avg@n` is the mean correctness over n samples per prompt; it is not greedy pass@1.

Completeness gate: **PASS**

| Dataset | SFT-20k | GRPO-100 | PPO-100 | DAPO-100 |
|---|---:|---:|---:|---:|
| math500 | 53.50% | 69.00% | 67.07% | 57.88% |
| aime24 | 1.67% | 9.17% | 7.08% | 4.58% |
| aime25 | 3.75% | 11.25% | 10.00% | 3.33% |
| amc23 | 29.69% | 40.94% | 40.00% | 33.12% |
| beyondaime | 0.88% | 1.88% | 1.00% | 0.88% |
| hmmt25 | 0.00% | 1.25% | 2.08% | 0.42% |
| brumo25 | 7.50% | 9.17% | 10.00% | 6.67% |
| minervamath | 21.97% | 28.03% | 27.02% | 24.63% |
| mmlupro_stem | 35.00% | 45.00% | 47.14% | 39.43% |
| scibench | 21.68% | 34.83% | 30.64% | 26.16% |
| olympiadbench | 21.07% | 34.16% | 30.53% | 23.44% |

## Absolute gain over SFT-20k

| Dataset | GRPO | PPO | DAPO |
|---|---:|---:|---:|
| math500 | +15.50 pp | +13.57 pp | +4.37 pp |
| aime24 | +7.50 pp | +5.42 pp | +2.92 pp |
| aime25 | +7.50 pp | +6.25 pp | -0.42 pp |
| amc23 | +11.25 pp | +10.31 pp | +3.44 pp |
| beyondaime | +1.00 pp | +0.12 pp | +0.00 pp |
| hmmt25 | +1.25 pp | +2.08 pp | +0.42 pp |
| brumo25 | +1.67 pp | +2.50 pp | -0.83 pp |
| minervamath | +6.07 pp | +5.06 pp | +2.67 pp |
| mmlupro_stem | +10.00 pp | +12.14 pp | +4.43 pp |
| scibench | +13.15 pp | +8.96 pp | +4.48 pp |
| olympiadbench | +13.09 pp | +9.46 pp | +2.37 pp |
