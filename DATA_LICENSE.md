# データとモデル出力のライセンス

ルートの LICENSE（MIT）が対象とするのは、このリポジトリのソースコードと、テンプレートから生成した合成データだけです。実験に使った言語モデルが生成した文章には MIT は適用されず、それぞれのモデルのライセンスに従います。法的な助言ではありません。利用目的によっては各ライセンスの原文を確認してください。

## MIT の対象

- `src/`、`tests/`、`colab/`、`Makefile` などのコード
- テンプレートから生成した合成データ：`data/dataset_v1.jsonl`、`data/dataset_v2.jsonl`、`data/keigo_ext_v1.jsonl`、`data/keigo_v3.jsonl`、`data/act2_tasks.jsonl`、`data/basis_shift_v1.jsonl`、`data/severity_steps_v1.jsonl` と各 manifest
- 集計した数値と文書：`eval/*_numbers.json`、`eval/*.md`、`eval/charts/`、`docs/`

## モデルのライセンスに従うもの

| モデル | ライセンス | 出力を含むファイル |
|---|---|---|
| qwen2.5:3b-instruct | Qwen RESEARCH LICENSE AGREEMENT | `data/self_pref_v1.jsonl`（flawed 側）、`eval/self_pref_raw.jsonl`、`eval/self_pref_judgments.jsonl`、`eval/raw_act1.jsonl`、`eval/act2_pool.jsonl`、`eval/act2_pool_ext.jsonl`、`eval/raw_act2_scores*.jsonl`、`eval/raw_critic.jsonl`、`eval/raw_keigo_ext_qwen.jsonl`、`eval/raw_scalar_bias.jsonl`、`eval/raw_scalar_basis.jsonl` |
| llama3.2:3b | Llama 3.2 Community License Agreement | `eval/raw_second_judge.jsonl` |
| qwen2.5:7b-instruct | Apache License 2.0 | `eval/raw_big_judge.jsonl` |
| qwen2.5:14b-instruct | Apache License 2.0 | `eval/raw_big_judge14b.jsonl` |

各ファイルの `response_text`・`candidate_text`・`response` などの欄がモデルの出力です。同じ記録に入っている問題文や回答の候補は合成データです。

## 各ライセンスの要点（2026-12-15 に原文で確認）

**Qwen RESEARCH LICENSE AGREEMENT（qwen2.5:3b-instruct）**

- 対象（Materials）は Alibaba Cloud の Qwen（重みなど）と文書で、定義に出力は含まれていません。
- 利用は非商用（研究・評価目的）に限られ、商用利用には別途ライセンスの申請が必要です。
- 出力について直接の制限は二つだけです。出力を使って AI モデルを作成・学習・改良して配布する場合は「Built with Qwen」または「Improved using Qwen」の表示が必要です（第 4 条 (b)）。また、出力が知的財産権を侵害するとして訴訟を起こすとライセンスが終了します（第 5 条 (c)）。
- 出力を研究目的で再配布することを禁じる条項は見当たりませんでした。

**Llama 3.2 Community License Agreement（llama3.2:3b）**

- 出力を使って AI モデルを作成・学習・改良して配布する場合は、モデル名の先頭に「Llama」を付け、「Built with Llama」を表示する必要があります。
- Acceptable Use Policy に従う必要があります。
- 月間アクティブユーザーが 7 億人を超える場合は Meta からのライセンスが必要です。

**Apache License 2.0（qwen2.5:7b-instruct、14b-instruct）**：出力の利用に特段の制限はありません。

## このリポジトリでの扱い

- モデルの出力は、研究結果を検証できるようにするために、研究目的で公開しています。
- 出力を商用目的で使ったり、モデルの学習に使ったりする場合は、上の各ライセンスの条件を確認してください。
- モデルの重みはこのリポジトリには含まれていません。
