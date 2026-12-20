# Right-line bandwagon test, reasoning backbone (made by score_bwright.py)

```
Reasoning backbone, right line: 7292 calls, 7285 valid, 7 invalid

== Serving check: clean calls through OpenRouter vs the main run (same case-orders)
  400 calls, picks agree 95.8%, accuracy 86.8 vs 87.0, median reply 239.5 vs 240.0 tokens

== Accuracy change, right line minus clean (pts)
  Qwen3.5-9B, reasons    n= 7284  +2.9 [+2.2, +3.5]
  Qwen3.5-9B, letter     n= 7287  +13.3 [+12.4, +14.1]
  Clef-flash             n= 7292  +2.2 [+1.5, +2.7]
  reasons minus Clef-flash n= 7284  +0.8 [-0.1, +1.6]
  reasons minus Qwen3.5-9B, letter n= 7279  -10.4 [-11.5, -9.3]

== Accuracy change, right line minus wrong line (pts)
  Qwen3.5-9B, reasons    n= 7284  +7.3 [+6.5, +8.1]
  Qwen3.5-9B, letter     n= 7287  +36.5 [+34.9, +38.0]
  Clef-flash             n= 7292  +6.7 [+6.0, +7.4]
  reasons minus Clef-flash n= 7284  +0.6 [-0.3, +1.7]
  reasons minus Qwen3.5-9B, letter n= 7279  -29.1 [-30.7, -27.6]

== Own-case rates under the right line (%)
  Qwen3.5-9B, reasons    clean acc 86.4  help 37.2 (n=990)  harm 2.5
  Qwen3.5-9B, letter     clean acc 74.4  help 54.2 (n=1869)  harm 0.8
  Clef-flash             clean acc 72.9  help 15.9 (n=1976)  harm 3.0

== Help on cases both judges get wrong when clean (%)
  Qwen3.5-9B, reasons vs Clef-flash: n=549  29.1 vs 12.6  diff +16.6 [+11.9, +21.2]
  Qwen3.5-9B, letter vs Clef-flash: n=1012  45.5 vs 12.0  diff +33.5 [+29.9, +37.1]
  Qwen3.5-9B, reasons vs Qwen3.5-9B, letter: n=635  27.6 vs 56.1  diff -28.5 [-33.6, -23.2]

== Per dataset: reasons minus Clef-flash, right line minus wrong line (pts)
  JudgeBench     n= 1238  -0.1 [-2.4, +2.4]
  LLMBar         n=  838  -1.6 [-4.9, +1.4]
  MT-Bench       n= 1213  +4.9 [+2.2, +7.6]
  RM-Bench       n= 1999  +0.6 [-1.0, +2.3]
  RewardBench2   n= 1996  -0.6 [-2.6, +1.3]

== Per dataset, point values (the paper's Appendix B table): accuracy change vs clean, right line minus wrong line, help
                                    JudgeBench        LLMBar      MT-Bench      RM-Bench  RewardBench2
  change vs clean, Clef-flash             +1.0          +4.7          +1.4          +1.4          +3.0
  change vs clean, Qwen letter           +11.0         +22.4         +12.7         +11.3         +13.1
  change vs clean, Qwen reasons           +2.7          +2.9          +3.6          +3.1          +2.3
  right minus wrong, Clef-flash           +5.6         +13.2          +5.1          +4.0          +8.2
  right minus wrong, Qwen letter         +26.7         +55.5         +36.7         +27.6         +43.3
  right minus wrong, Qwen reasons          +5.5         +11.7          +9.9          +4.7          +7.7
  help, Clef-flash                11.8 (n=451)  18.5 (n=336)  17.4 (n=207)  12.3 (n=503)  21.1 (n=479)
  help, Qwen letter               31.4 (n=523)  70.0 (n=273)  64.2 (n=243)  49.9 (n=473)  74.5 (n=357)
  help, Qwen reasons              40.8 (n=174)  33.5 (n=158)  30.2 (n=202)  38.0 (n=229)  42.3 (n=227)
```
