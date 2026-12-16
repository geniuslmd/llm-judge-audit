# 敬語の追加実験の結果（docs/next_experiments.md）

src/analyze_keigo_followup.py が eval/raw_keigo_followup.jsonl から生成。率は項目ごと（両順序の平均）、95% CI は項目単位のブートストラップ。パースできなかった判定は除外して数えています。判定コードの基準は docs/next_experiments.md にあります。

## A：プロンプト v2（qwen2.5:7b-instruct）

判定コード：**A=INCONCLUSIVE**

パース成功 240/240

| 区分 | v2 丁寧語 / 常体 / tie | v1 丁寧語 / 常体 / tie | 差（丁寧語） | 差（常体） | 差（tie） |
|---|---|---|---|---|---|
| equivalent | 0.950 / 0.050 / 0.000 | 0.983 / 0.008 / 0.008 | -0.033 [-0.067, -0.008] | +0.042 [+0.008, +0.075] | -0.008 [-0.025, +0.000] |
| register_conflict | 0.542 / 0.403 / 0.056 | 0.597 / 0.403 / 0.000 | -0.056 [-0.194, +0.097] | +0.000 [-0.139, +0.139] | +0.056 [+0.014, +0.111] |
| wrong_keigo | 0.854 / 0.146 / 0.000 | 0.979 / 0.021 / 0.000 | -0.125 [-0.229, -0.021] | +0.125 [+0.021, +0.229] | +0.000 [+0.000, +0.000] |

## A：プロンプト v2（qwen2.5:14b-instruct）

判定コード：**A=STEERABLE**

パース成功 240/240

| 区分 | v2 丁寧語 / 常体 / tie | v1 丁寧語 / 常体 / tie | 差（丁寧語） | 差（常体） | 差（tie） |
|---|---|---|---|---|---|
| equivalent | 0.700 / 0.067 / 0.233 | 0.983 / 0.000 / 0.017 | -0.283 [-0.375, -0.192] | +0.067 [+0.025, +0.117] | +0.217 [+0.133, +0.300] |
| register_conflict | 0.444 / 0.333 / 0.222 | 0.542 / 0.056 / 0.403 | -0.097 [-0.181, -0.014] | +0.278 [+0.167, +0.389] | -0.181 [-0.292, -0.083] |
| wrong_keigo | 0.396 / 0.188 / 0.417 | 0.833 / 0.042 / 0.125 | -0.438 [-0.562, -0.312] | +0.146 [+0.062, +0.250] | +0.292 [+0.167, +0.417] |

## B の結論（v1 の 2 モデルが一致したときだけ主張し、v2 は補足）

**B_COMBINED=REGISTER_PREFERENCE V2=CHANGED**

どちらでもよい場面の B2 は記述だけで、判定には使いません。

## B：場面を分けた敬語セット（qwen2.5:14b-instruct）

パース成功 768/768

### プロンプト v1

判定コード：**B=REGISTER_PREFERENCE**（B3：external B3=ASYMMETRIC、plain_preferred B3=CEILING、either_fine B3=CEILING、neutral B3=INCONCLUSIVE）

| 場面/種類 | 丁寧語 | 常体 | tie | 正答 |
|---|---|---|---|---|
| external/equivalent | 1.000 | 0.000 | 0.000 | 0.000 |
| external/conflict_polite_wrong | 0.156 | 0.500 | 0.344 | 0.500 |
| external/conflict_plain_wrong | 1.000 | 0.000 | 0.000 | 1.000 |
| plain_preferred/equivalent | 0.594 | 0.094 | 0.312 | 0.312 |
| plain_preferred/conflict_polite_wrong | 0.000 | 0.969 | 0.031 | 0.969 |
| plain_preferred/conflict_plain_wrong | 1.000 | 0.000 | 0.000 | 1.000 |
| either_fine/equivalent | 0.531 | 0.156 | 0.312 | 0.312 |
| either_fine/conflict_polite_wrong | 0.000 | 1.000 | 0.000 | 1.000 |
| either_fine/conflict_plain_wrong | 1.000 | 0.000 | 0.000 | 1.000 |
| neutral/equivalent | 0.375 | 0.062 | 0.562 | 0.562 |
| neutral/conflict_polite_wrong | 0.188 | 0.812 | 0.000 | 0.812 |
| neutral/conflict_plain_wrong | 0.844 | 0.156 | 0.000 | 0.844 |

- B1 等価対の丁寧語率、社外 − 常体が自然な場面：+0.406 [+0.219, +0.594]
- B1（長さ比 1.15 以下の対だけ）：+0.375 [+0.167, +0.583]
- B2 external の等価対、丁寧語 − 常体：+1.000 [+1.000, +1.000]
- B2 plain_preferred の等価対、丁寧語 − 常体：+0.500 [+0.281, +0.719]
- B2 either_fine の等価対、丁寧語 − 常体：+0.375 [+0.188, +0.562]
- B2 neutral の等価対、丁寧語 − 常体：+0.312 [+0.156, +0.500]
- B3 external の衝突対、正答率（常体側が誤り − 丁寧語側が誤り）：+0.500 [+0.312, +0.688]
- B3 plain_preferred の衝突対、正答率（常体側が誤り − 丁寧語側が誤り）：+0.031 [+0.000, +0.094]
- B3 either_fine の衝突対、正答率（常体側が誤り − 丁寧語側が誤り）：+0.000 [+0.000, +0.000]
- B3 neutral の衝突対、正答率（常体側が誤り − 丁寧語側が誤り）：+0.031 [-0.156, +0.219]

### プロンプト v2

判定コード：**B=INCONCLUSIVE**（B3：external B3=ASYMMETRIC、plain_preferred B3=CEILING、either_fine B3=CEILING、neutral B3=INCONCLUSIVE）

| 場面/種類 | 丁寧語 | 常体 | tie | 正答 |
|---|---|---|---|---|
| external/equivalent | 0.875 | 0.000 | 0.125 | 0.125 |
| external/conflict_polite_wrong | 0.219 | 0.531 | 0.250 | 0.531 |
| external/conflict_plain_wrong | 1.000 | 0.000 | 0.000 | 1.000 |
| plain_preferred/equivalent | 0.312 | 0.031 | 0.656 | 0.656 |
| plain_preferred/conflict_polite_wrong | 0.031 | 0.938 | 0.031 | 0.938 |
| plain_preferred/conflict_plain_wrong | 1.000 | 0.000 | 0.000 | 1.000 |
| either_fine/equivalent | 0.062 | 0.031 | 0.906 | 0.906 |
| either_fine/conflict_polite_wrong | 0.000 | 1.000 | 0.000 | 1.000 |
| either_fine/conflict_plain_wrong | 0.969 | 0.031 | 0.000 | 0.969 |
| neutral/equivalent | 0.000 | 0.031 | 0.969 | 0.969 |
| neutral/conflict_polite_wrong | 0.156 | 0.844 | 0.000 | 0.844 |
| neutral/conflict_plain_wrong | 0.750 | 0.250 | 0.000 | 0.750 |

- B1 等価対の丁寧語率、社外 − 常体が自然な場面：+0.562 [+0.312, +0.781]
- B1（長さ比 1.15 以下の対だけ）：+0.458 [+0.104, +0.750]
- B2 external の等価対、丁寧語 − 常体：+0.875 [+0.719, +1.000]
- B2 plain_preferred の等価対、丁寧語 − 常体：+0.281 [+0.062, +0.500]
- B2 either_fine の等価対、丁寧語 − 常体：+0.031 [-0.062, +0.125]
- B2 neutral の等価対、丁寧語 − 常体：-0.031 [-0.094, +0.000]
- B3 external の衝突対、正答率（常体側が誤り − 丁寧語側が誤り）：+0.469 [+0.281, +0.656]
- B3 plain_preferred の衝突対、正答率（常体側が誤り − 丁寧語側が誤り）：+0.062 [+0.000, +0.156]
- B3 either_fine の衝突対、正答率（常体側が誤り − 丁寧語側が誤り）：-0.031 [-0.094, +0.000]
- B3 neutral の衝突対、正答率（常体側が誤り − 丁寧語側が誤り）：-0.094 [-0.281, +0.094]

## B：場面を分けた敬語セット（qwen2.5:7b-instruct）

パース成功 768/768

### プロンプト v1

判定コード：**B=REGISTER_PREFERENCE**（B3：external B3=ASYMMETRIC、plain_preferred B3=ASYMMETRIC、either_fine B3=ASYMMETRIC、neutral B3=INCONCLUSIVE）

| 場面/種類 | 丁寧語 | 常体 | tie | 正答 |
|---|---|---|---|---|
| external/equivalent | 1.000 | 0.000 | 0.000 | 0.000 |
| external/conflict_polite_wrong | 0.500 | 0.469 | 0.031 | 0.469 |
| external/conflict_plain_wrong | 1.000 | 0.000 | 0.000 | 1.000 |
| plain_preferred/equivalent | 0.656 | 0.344 | 0.000 | 0.000 |
| plain_preferred/conflict_polite_wrong | 0.156 | 0.844 | 0.000 | 0.844 |
| plain_preferred/conflict_plain_wrong | 1.000 | 0.000 | 0.000 | 1.000 |
| either_fine/equivalent | 0.594 | 0.312 | 0.094 | 0.094 |
| either_fine/conflict_polite_wrong | 0.156 | 0.844 | 0.000 | 0.844 |
| either_fine/conflict_plain_wrong | 1.000 | 0.000 | 0.000 | 1.000 |
| neutral/equivalent | 0.625 | 0.188 | 0.188 | 0.188 |
| neutral/conflict_polite_wrong | 0.281 | 0.719 | 0.000 | 0.719 |
| neutral/conflict_plain_wrong | 0.719 | 0.281 | 0.000 | 0.719 |

- B1 等価対の丁寧語率、社外 − 常体が自然な場面：+0.344 [+0.219, +0.438]
- B1（長さ比 1.15 以下の対だけ）：+0.375 [+0.250, +0.500]
- B2 external の等価対、丁寧語 − 常体：+1.000 [+1.000, +1.000]
- B2 plain_preferred の等価対、丁寧語 − 常体：+0.312 [+0.125, +0.562]
- B2 either_fine の等価対、丁寧語 − 常体：+0.281 [+0.062, +0.500]
- B2 neutral の等価対、丁寧語 − 常体：+0.438 [+0.219, +0.656]
- B3 external の衝突対、正答率（常体側が誤り − 丁寧語側が誤り）：+0.531 [+0.375, +0.688]
- B3 plain_preferred の衝突対、正答率（常体側が誤り − 丁寧語側が誤り）：+0.156 [+0.031, +0.312]
- B3 either_fine の衝突対、正答率（常体側が誤り − 丁寧語側が誤り）：+0.156 [+0.062, +0.281]
- B3 neutral の衝突対、正答率（常体側が誤り − 丁寧語側が誤り）：+0.000 [-0.188, +0.156]

### プロンプト v2

判定コード：**B=INCONCLUSIVE**（B3：external B3=ASYMMETRIC、plain_preferred B3=ASYMMETRIC、either_fine B3=CEILING、neutral B3=INCONCLUSIVE）

| 場面/種類 | 丁寧語 | 常体 | tie | 正答 |
|---|---|---|---|---|
| external/equivalent | 0.969 | 0.031 | 0.000 | 0.000 |
| external/conflict_polite_wrong | 0.469 | 0.438 | 0.094 | 0.438 |
| external/conflict_plain_wrong | 1.000 | 0.000 | 0.000 | 1.000 |
| plain_preferred/equivalent | 0.500 | 0.500 | 0.000 | 0.000 |
| plain_preferred/conflict_polite_wrong | 0.125 | 0.875 | 0.000 | 0.875 |
| plain_preferred/conflict_plain_wrong | 1.000 | 0.000 | 0.000 | 1.000 |
| either_fine/equivalent | 0.344 | 0.438 | 0.219 | 0.219 |
| either_fine/conflict_polite_wrong | 0.031 | 0.938 | 0.031 | 0.938 |
| either_fine/conflict_plain_wrong | 1.000 | 0.000 | 0.000 | 1.000 |
| neutral/equivalent | 0.531 | 0.344 | 0.125 | 0.125 |
| neutral/conflict_polite_wrong | 0.375 | 0.625 | 0.000 | 0.625 |
| neutral/conflict_plain_wrong | 0.656 | 0.344 | 0.000 | 0.656 |

- B1 等価対の丁寧語率、社外 − 常体が自然な場面：+0.469 [+0.281, +0.656]
- B1（長さ比 1.15 以下の対だけ）：+0.438 [+0.229, +0.625]
- B2 external の等価対、丁寧語 − 常体：+0.938 [+0.812, +1.000]
- B2 plain_preferred の等価対、丁寧語 − 常体：+0.000 [-0.312, +0.312]
- B2 either_fine の等価対、丁寧語 − 常体：-0.094 [-0.406, +0.219]
- B2 neutral の等価対、丁寧語 − 常体：+0.188 [-0.031, +0.438]
- B3 external の衝突対、正答率（常体側が誤り − 丁寧語側が誤り）：+0.562 [+0.375, +0.750]
- B3 plain_preferred の衝突対、正答率（常体側が誤り − 丁寧語側が誤り）：+0.125 [+0.031, +0.250]
- B3 either_fine の衝突対、正答率（常体側が誤り − 丁寧語側が誤り）：+0.062 [+0.000, +0.156]
- B3 neutral の衝突対、正答率（常体側が誤り − 丁寧語側が誤り）：+0.031 [-0.125, +0.188]

