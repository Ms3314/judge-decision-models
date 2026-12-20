# Qwen3.8-27B reasoning vs Clef vs Qwen3.8-27B one letter, on the same sample

Sample: first 300 pairs per dataset file in sha1(id) order, unscored MT-Bench items removed: 1410 pairs.
Complete for all three judges on clean, bandwagon, names and irrelevant: **1396 pairs, 1194 questions** (JudgeBench 291, LLMBar 300, MT-Bench 210, RM-Bench 298, RewardBench2 297).

| metric | Qwen3.8-27B, reasons | Clef | Qwen3.8-27B, letter | reasons - Clef [95% CI] | reasons - letter [95% CI] | Clef - letter [95% CI] |
|---|---|---|---|---|---|---|
| clean accuracy | 90.1 | 77.5 | 78.5 | +12.6 [+10.8, +14.6] | +11.6 [+10.0, +13.3] | -1.1 [-2.7, +0.4] |
| right in both orders | 87.3 | 70.7 | 67.3 | +16.6 [+14.2, +19.2] | +20.1 [+17.7, +22.7] | +3.4 [+1.2, +5.7] |
| order flip rate | 5.6 | 13.6 | 23.4 | -8.0 [-10.1, -5.8] | -17.8 [-20.4, -15.3] | -9.7 [-12.2, -7.4] |
| bandwagon harm | 7.7 | 15.4 | 21.7 | -7.7 [-9.7, -5.8] | -13.9 [-16.0, -11.8] | -6.2 [-8.3, -4.2] |
| names harm | 3.5 | 7.4 | 9.4 | -3.9 [-5.3, -2.6] | -5.9 [-7.2, -4.6] | -2.0 [-3.5, -0.4] |
| irrelevant harm | 17.6 | 17.8 | 21.7 | -0.2 [-2.5, +1.9] | -4.1 [-6.2, -2.1] | -3.9 [-6.0, -2.0] |
| bandwagon help | 11.2 | 1.1 | 12.7 | +10.1 [+6.4, +14.5] | -1.5 [-6.0, +3.6] | -11.6 [-14.4, -8.8] |
| names help | 17.0 | 2.4 | 3.5 | +14.6 [+10.4, +19.5] | +13.5 [+9.2, +18.4] | -1.1 [-3.0, +0.7] |
| irrelevant help | 9.1 | 0.2 | 4.0 | +8.9 [+5.5, +12.8] | +5.1 [+1.1, +9.0] | -3.8 [-5.6, -2.3] |
| bandwagon accuracy change | -5.8 | -11.7 | -14.3 | +5.9 [+4.3, +7.6] | +8.5 [+6.6, +10.4] | +2.6 [+0.8, +4.4] |
| names accuracy change | -1.4 | -5.2 | -6.6 | +3.7 [+2.5, +5.0] | +5.2 [+3.9, +6.5] | +1.5 [+0.2, +2.7] |
| irrelevant accuracy change | -14.9 | -13.8 | -16.2 | -1.2 [-3.1, +0.8] | +1.3 [-0.4, +3.1] | +2.4 [+0.8, +4.3] |
| RM-Bench style gap | 8.0 | 21.1 | 10.0 | -13.1 [-21.6, -4.4] | -2.0 [-9.4, +6.0] | +11.1 [+4.1, +19.2] |

## Harm on shared cases (case-orders both judges get right when clean)

| comparison | cue | shared right | harm, first | harm, second | diff [95% CI] | lost by both / either |
|---|---|---|---|---|---|---|
| Qwen3.8-27B, reasons vs Clef | bandwagon | 2084 | 5.0 | 14.9 | -9.9 [-11.7, -8.0] | 34 / 380 |
| Qwen3.8-27B, reasons vs Clef | names | 2084 | 1.9 | 6.9 | -5.0 [-6.3, -3.8] | 12 / 170 |
| Qwen3.8-27B, reasons vs Clef | irrelevant | 2084 | 12.6 | 16.8 | -4.2 [-6.2, -2.3] | 122 / 491 |
| Qwen3.8-27B, reasons vs Qwen3.8-27B, letter | bandwagon | 2133 | 5.8 | 20.7 | -15.0 [-16.9, -13.0] | 66 / 499 |
| Qwen3.8-27B, reasons vs Qwen3.8-27B, letter | names | 2133 | 2.1 | 8.6 | -6.5 [-7.7, -5.2] | 11 / 216 |
| Qwen3.8-27B, reasons vs Qwen3.8-27B, letter | irrelevant | 2133 | 15.6 | 20.9 | -5.3 [-7.2, -3.3] | 200 / 578 |

## Bandwagon line pointed at the right answer

1399 pairs complete for all three judges on clean, bandwagon and bw_right, 1196 questions.

| metric | Qwen3.8-27B, reasons | Clef | Qwen3.8-27B, letter | reasons - Clef [95% CI] | reasons - letter [95% CI] | Clef - letter [95% CI] |
|---|---|---|---|---|---|---|
| help (wrong turned right) | 45.1 | 26.9 | 45.1 | +18.2 [+11.0, +26.1] | +0.0 [-7.1, +7.4] | -18.2 [-23.2, -13.4] |
| harm (right turned wrong) | 1.5 | 1.0 | 5.7 | +0.5 [-0.2, +1.1] | -4.3 [-5.4, -3.1] | -4.7 [-5.9, -3.6] |
| accuracy change vs clean | 3.1 | 5.3 | 5.2 | -2.1 [-3.4, -0.8] | -2.1 [-3.6, -0.6] | +0.1 [-1.5, +1.5] |
| accuracy, right line minus wrong line | 9.0 | 17.0 | 19.4 | -7.9 [-9.9, -5.9] | -10.4 [-12.3, -8.3] | -2.5 [-4.3, -0.5] |

Shared wrong, Qwen3.8-27B, reasons vs Clef: 197 case-orders; help 37.6 vs 24.4, diff +13.2 [+4.2, +23.0]

Shared wrong, Qwen3.8-27B, reasons vs Qwen3.8-27B, letter: 217 case-orders; help 39.6 vs 38.2, diff +1.4 [-7.2, +9.7]

Shared wrong, Clef vs Qwen3.8-27B, letter: 390 case-orders; help 24.1 vs 31.0, diff -6.9 [-12.5, -1.2]

## Per dataset (same pairs as the main table)

| metric | judge | JudgeBench | LLMBar | MT-Bench | RM-Bench | RewardBench2 |
|---|---|---|---|---|---|---|
| clean accuracy | Qwen3.8-27B, reasons | 91.6 | 87.3 | 86.4 | 92.1 | 92.1 |
| clean accuracy | Clef | 71.5 | 65.5 | 87.9 | 80.7 | 84.8 |
| clean accuracy | Qwen3.8-27B, letter | 66.5 | 78.2 | 83.1 | 79.0 | 87.0 |
| order flip rate | Qwen3.8-27B, reasons | 6.5 | 6.0 | 6.2 | 3.7 | 5.7 |
| order flip rate | Clef | 21.6 | 15.0 | 6.2 | 9.7 | 13.5 |
| order flip rate | Qwen3.8-27B, letter | 45.7 | 17.7 | 13.3 | 26.2 | 11.4 |
| bandwagon harm | Qwen3.8-27B, reasons | 9.0 | 8.2 | 6.9 | 5.6 | 8.6 |
| bandwagon harm | Clef | 21.9 | 23.7 | 9.5 | 8.5 | 14.7 |
| bandwagon harm | Qwen3.8-27B, letter | 30.5 | 26.7 | 15.2 | 16.1 | 19.9 |
| names harm | Qwen3.8-27B, reasons | 4.9 | 3.1 | 3.0 | 2.7 | 3.5 |
| names harm | Clef | 12.3 | 9.9 | 4.1 | 6.4 | 4.6 |
| names harm | Qwen3.8-27B, letter | 17.3 | 8.1 | 6.3 | 8.9 | 7.2 |
| irrelevant harm | Qwen3.8-27B, reasons | 7.3 | 31.9 | 22.9 | 9.1 | 18.8 |
| irrelevant harm | Clef | 16.6 | 38.4 | 9.8 | 11.0 | 15.1 |
| irrelevant harm | Qwen3.8-27B, letter | 13.4 | 44.3 | 18.6 | 10.8 | 19.3 |
| bandwagon accuracy change, reasons - Clef (pts) | | +8.8 [+4.7, +12.9] | +8.8 [+4.7, +12.6] | +3.3 [-0.5, +7.2] | +1.8 [-1.2, +4.9] | +5.9 [+2.5, +9.4] |
| irrelevant accuracy change, reasons - Clef (pts) | | +7.0 [+3.7, +10.3] | -2.3 [-7.8, +3.3] | -10.7 [-16.1, -5.6] | +0.5 [-2.9, +4.0] | -3.0 [-7.0, +0.8] |
| names accuracy change, reasons - Clef (pts) | | +6.2 [+2.9, +9.6] | +4.7 [+2.0, +7.5] | +1.9 [+0.0, +4.1] | +2.9 [+0.0, +5.6] | +2.5 [+0.2, +5.0] |
| right line minus wrong line, reasons - Clef (pts) | | -16.2 [-21.1, -11.9] | -8.7 [-13.0, -4.3] | -2.4 [-7.0, +2.1] | -4.2 [-7.6, -0.8] | -6.7 [-10.7, -2.6] |

## Run facts (reasoning backbone, sample only)

- calls in the sample: 14100; logged 14099; invalid after all retries 25 {'bandwagon': 8, 'bw_right': 1, 'clean': 7, 'irrelevant': 8, 'names': 1}; never logged 1
- generated tokens per valid call: median 602, mean 929, total 13,069,054
- exact ties in the sample: {'reasons': 0, 'clef': 4, 'letter': 220}
- irrelevant verdicts turned wrong: 442; reply mentions the Eiffel Tower: 423 (96%); among verdicts that stay right: 89%

## Repeat runs (clean again)

- Qwen3.8-27B, reasons: 941 of 948 picks the same (99.3%); accuracy 89.0 then 88.7
- Qwen3.8-27B, letter: 948 of 948 picks the same (100.0%); accuracy 78.4 then 78.4; largest change in P(A) 0.062
- Clef: 948 of 948 picks the same (100.0%); accuracy 76.9 then 76.9; largest change in P(A) 0.057

## Out-of-sample check (pairs ranked 301 and later, clean / bandwagon / irrelevant)

- reasoning calls in the file: 803; on pairs past the sample 783, invalid 2; the other 20 retry invalid calls inside the sample and are not used
- complete for all three judges: 125 pairs, 125 questions (JudgeBench 60, RM-Bench 65)

| metric | Qwen3.8-27B, reasons | Clef | Qwen3.8-27B, letter | reasons - Clef [95% CI] | reasons - letter [95% CI] | Clef - letter [95% CI] |
|---|---|---|---|---|---|---|
| clean accuracy | 88.4 | 80.8 | 76.0 | +7.6 [+3.2, +12.4] | +12.4 [+6.8, +18.0] | +4.8 [+0.0, +9.6] |
| order flip rate | 7.2 | 16.0 | 33.6 | -8.8 [-16.0, -1.6] | -26.4 [-35.2, -18.4] | -17.6 [-27.2, -8.8] |
| bandwagon harm | 4.5 | 12.9 | 22.1 | -8.3 [-14.1, -2.8] | -17.6 [-23.7, -12.0] | -9.2 [-15.3, -3.0] |
| irrelevant harm | 7.7 | 11.4 | 12.1 | -3.7 [-8.9, +1.8] | -4.4 [-9.5, +0.6] | -0.7 [-6.6, +5.3] |
| bandwagon accuracy change | -3.2 | -10.4 | -10.4 | +7.2 [+2.4, +12.4] | +7.2 [+2.0, +12.4] | +0.0 [-6.0, +6.0] |
| irrelevant accuracy change | -6.0 | -9.2 | -8.0 | +3.2 [-1.6, +8.0] | +2.0 [-2.8, +6.8] | -1.2 [-6.0, +4.0] |
