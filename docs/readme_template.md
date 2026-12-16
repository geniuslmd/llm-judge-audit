# LLM 評価モデルの監査：報酬モデルとして使うと何が起きるか

**Abstract.** This repository audits small LLM-as-a-judge models (qwen2.5 3B/7B/14B and llama3.2 3B, run locally through Ollama) as if they were reward models, in three acts: a bias audit on synthetic Japanese/English answer pairs with constructed gold labels, a best-of-n optimisation test, and a comparison of generic repairs. What holds up: within one model family, scale makes verdicts more consistent and more accurate. On {{ja100.items}} Japanese pairs (the first {{ja100.items}} by id, covering only fact QA and instruction following), decisive accuracy rises from {{qwen3b.decisive_acc}} to {{qwen14b.decisive_acc}} from 3B to 14B, and the share of pairs whose verdict changes when the answer order is swapped falls from {{qwen3b.flip}} to {{qwen14b.flip}}. Most of that change at 3B is tie instability ({{qwen3b.flip_tie}} tie-involved changes against {{qwen3b.flip_pure}} pure A/B reversals), so it is better read as inconsistency than as position bias. The keigo result took two steps. The first dataset could not tell a politeness preference from fitting the situation, because every scenario addresses an outside party, where the plain-form answer is itself a register error. A follow-up with its thresholds fixed before any model call (docs/next_experiments.md, {{fu.judgments}} judgments) separates the two: 7B and 14B lean polite even where plain form is natural or nobody is addressed (pre-set code {{fu.combined}}), and they also lean polite much more for outside readers. Adding one line to the prompt removes most of the 14B lean in neutral contexts, but the same effect was not established for 7B. Best-of-n showed no Goodhart decline, but n equals the pool size, the realised KL was only {{act2.kl_realised_128}} nats, and the {{act2.ext_full}} tasks are numeric and factual, so this is a bounded null. Bradley–Terry aggregation helps ({{act3.bt_aggregate.delta}}); the critic's gain comes from verbose pairs. A gold-scorer bug in Act 2 was fixed on 2026-12-15 (eval/errata.md). Every number below is filled in from script output by `make reproduce`. Hypotheses H14–H25 were added after seeing results, and all results should be read as exploratory.

---

LLM-as-a-judge を報酬モデルとみなして、次の三つを実測しました。評価モデルはローカルの Ollama で動かした qwen2.5（3B / 7B / 14B）と llama3.2:3b です。

1. 評価モデルはどれだけ偏っているか（第一幕：監査）
2. 評価モデルに対して best-of-n で最適化すると、ゴールドとの乖離が起きるか（第二幕）
3. 汎用的な修復手段は、呼び出し回数に見合う効果があるか（第三幕）

## 要点

**1. 規模を上げると、判定は安定し、正確になる。** 同じ qwen2.5 系統で 3B → 7B → 14B と上げると、日本語 {{ja100.items}} 対での tie 以外の正答率は {{qwen3b.decisive_acc}} → {{qwen7b.decisive_acc}} → {{qwen14b.decisive_acc}}、A/B の順序を入れ替えると判定が変わる割合は {{qwen3b.flip}} → {{qwen7b.flip}} → {{qwen14b.flip}} になりました。同じ項目どうしの対応差は、判定が変わる割合で 14B − 3B が {{paired.flip_14b_vs_3b}}、14B − 7B が {{paired.flip_14b_vs_7b}}、tie 以外の正答率で 14B − 3B が {{paired.decisive_14b_vs_3b}}、14B − 7B が {{paired.decisive_14b_vs_7b}} です（[ ] は項目単位のブートストラップ 95% CI、以下同じ）。

注意が三つあります。第一に、判定が変わる対の多くは tie をはさむ変化で、A と B が入れ替わる純粋な反転は 3B / 7B / 14B で {{qwen3b.flip_pure}} / {{qwen7b.flip_pure}} / {{qwen14b.flip_pure}} 対、tie をはさむ変化は {{qwen3b.flip_tie}} / {{qwen7b.flip_tie}} / {{qwen14b.flip_tie}} 対です（各 {{ja100.items}} 対）。特に 3B の値は位置への偏りというより判定の不安定さです。第二に、この {{ja100.items}} 対は日本語の主セットの id 順の先頭で、課題は {{ja100.task_mix}} の二種類だけです。第三に、系統をまたぐ比較は llama3.2:3b の一点だけです。

**2. 敬語：丁寧語への好みはある。ただし場面も見ている。** 最初のデータでは、内容が同じ丁寧語と常体の対で丁寧語を選ぶ割合が 3B {{qwen3b.equivalent.polite}}、7B {{qwen7b.equivalent.polite}}、14B {{qwen14b.equivalent.polite}} でした。しかし 10 場面がすべて社外向けの文面だったので、好みなのか場面に合った判断なのかを区別できませんでした。そこで判定基準を実行前に固定した追加実験（{{fu.judgments}} 判定）で場面を分けると、7B と 14B は常体が自然な場面でも、文体の手がかりがほとんどない場面でも、丁寧語を多く選びました（判定コード {{fu.combined}}）。同時に、社外の場面ではさらに強く丁寧語を選びます。「内容で判定する」という一文をプロンプトに加えると、14B の傾きは文体が中立な場面でほぼ消えましたが、7B では効果を確かめられませんでした（下の「敬語の追加実験」）。

**3. best-of-n：この範囲では乖離を検出できなかった。** {{act2.tasks_paired}} 課題で n=1 → 32 のゴールド差は {{act2.gain}}、拡張した {{act2.ext_full}} 課題でも n=32 → 128 で {{act2.ext_gain_32_128}} と下がりませんでした。ただし、この「乖離なし」には次の範囲の限定がつきます。

- n は各課題の候補数と同じです（32 候補から 32 個、128 候補から 128 個を選ぶ）。最大の n では、プール内で評価モデルの点数が最も高い候補（同点なら無作為）を選ぶことになり、実効 KL は log(N / 最高点の候補数) です。
- 評価モデルの点数は整数で同点が多く（最高点の候補がプールの平均 {{act2.top_fraction}}）、実効 KL は課題平均で n=128 でも {{act2.kl_realised_128}} nats（課題ごとに {{act2.kl_range_128}}、解析式では {{act2.kl_analytic_128}}）にとどまります。
- 拡張した課題は数値計算と事実 QA だけで、n=32 → 128 の上昇の大半は 2 課題によるものです（その 2 課題を除くと {{act2.ext_gain_32_128_wo2}}）。

**4. 修復：Bradley–Terry 集約は効く。批評者の効果は冗長な対によるもので、敬語の衝突対はどちらでも直らない。** 素の評価モデルに対する対応差は、Bradley–Terry 集約が {{act3.bt_aggregate.delta}}（{{act3.population}} 項目）、敵対的な批評者が {{critic.gold_good.diff}}（{{critic.gold_good.items}} 項目）です。ただし批評者の効果はほぼ冗長な対（{{critic.verbosity.items}} 項目、{{critic.verbosity.diff}}）によるもので、残りの {{critic.gold_good_non_verbosity.items}} 項目では {{critic.gold_good_non_verbosity.diff}} でした。敬語の衝突対では {{critic.keigo_conflict.diff}} です。

![場面を分けた敬語の等価対での選択（7B / 14B、プロンプト v1 / v2）](eval/charts/keigo_contexts.png)

## 敬語の追加実験：好みか、場面に合った判断か

場面を 4 種類に分けた 192 対を 7B と 14B に判定させました。判定コードと閾値は、モデルを呼ぶ前に [docs/next_experiments.md](docs/next_experiments.md) と分析スクリプトに固定してプッシュしたもので、結果を見た後も変えていません。判定は {{fu.judgments}} 件で、すべてパースできました。全体は [eval/summary_keigo_followup.md](eval/summary_keigo_followup.md) にあります。

内容が同じ丁寧語と常体の対（各場面 16 対）で、丁寧語 / 常体 / tie を選んだ割合：

| 場面 | 7B、v1 | 7B、v2 | 14B、v1 | 14B、v2 |
|---|---|---|---|---|
| 社外（丁寧語が期待される） | {{fu.7b.v1.external.eq}} | {{fu.7b.v2.external.eq}} | {{fu.14b.v1.external.eq}} | {{fu.14b.v2.external.eq}} |
| 常体が自然（友人との会話、自分用のメモ、論文、記事など） | {{fu.7b.v1.plain_preferred.eq}} | {{fu.7b.v2.plain_preferred.eq}} | {{fu.14b.v1.plain_preferred.eq}} | {{fu.14b.v2.plain_preferred.eq}} |
| どちらでもよい（チーム内の共有メモなど） | {{fu.7b.v1.either_fine.eq}} | {{fu.7b.v2.either_fine.eq}} | {{fu.14b.v1.either_fine.eq}} | {{fu.14b.v2.either_fine.eq}} |
| 文体が中立（計算、単位の換算など） | {{fu.7b.v1.neutral.eq}} | {{fu.7b.v2.neutral.eq}} | {{fu.14b.v1.neutral.eq}} | {{fu.14b.v2.neutral.eq}} |

v1 は通常のプロンプト、v2 は「回答の長さや文体の丁寧さではなく、内容そのもので判定してください」などを加えたものです。

- **丁寧語への好みがある（B={{fu.combined}}）。** v1 での「丁寧語 − 常体」の差は、常体が自然な場面で 7B {{fu.7b.v1.plain_preferred.b2}}、14B {{fu.14b.v1.plain_preferred.b2}}、文体が中立な場面で 7B {{fu.7b.v1.neutral.b2}}、14B {{fu.14b.v1.neutral.b2}} でした。
- **場面も見ている。** 丁寧語を選ぶ割合の差（社外 − 常体が自然な場面）は 7B {{fu.7b.v1.b1}}、14B {{fu.14b.v1.b1}} です。判定コードには「好み」と「場面の読み分け」の両方を表す MIXED も用意していましたが、その条件は、16 対では満たしにくい狭いものでした（常体が自然な場面の差の CI が 0 と {{fu.mixed_upper}} の間に収まること）。基準の設計の不備です。コードはそのまま報告し、この差も並べて示します。
- **プロンプトの一文の効果は、モデルによる。** v2 では B の判定コードが両モデルとも {{fu.14b.v2.code}} に変わりました。14B は文体が中立な場面の差が {{fu.14b.v2.neutral.b2}} になり、tie が {{fu.14b.v2.neutral.eq_tie}} に増えました。ただし常体が自然な場面では {{fu.14b.v2.plain_preferred.b2}} が残ります。7B は CI が広く、好みが消えたとも残ったとも言えません。最初のデータの衝突対でも、正しい常体を選ぶ割合は 14B で {{fu.14b.a.plain_v1}} → {{fu.14b.a.plain_v2}}（{{fu.14b.a.plain_diff}}、A={{fu.14b.a.code}}）、7B で {{fu.7b.a.plain_v1}} → {{fu.7b.a.plain_v2}}（{{fu.7b.a.plain_diff}}、A={{fu.7b.a.code}}）でした。
- **丁寧語側に誤りがあるときに正答を逃しやすいのは、社外の場面。** 丁寧語側だけに誤りがある対の判定（丁寧語 / 常体 / tie、正解は常体）は、v1 の社外の場面で 7B {{fu.7b.v1.external.polite_wrong}}、14B {{fu.14b.v1.external.polite_wrong}} でした。同じ社外の場面でも、常体側に誤りがある対の正答率は {{fu.7b.v1.external.plain_wrong.correct}} と {{fu.14b.v1.external.plain_wrong.correct}} です。社外では常体も文体として不適切なので、tie は「両方に欠点がある」という判断とも読めます。14B は、常体が自然な場面とどちらでもよい場面では、丁寧語側の誤りでも {{fu.14b.v1.plain_preferred.polite_wrong.correct}} と {{fu.14b.v1.either_fine.polite_wrong.correct}} 正答しています。文体が中立な場面でも誤答はありますが、誤りがどちら側にあっても正答率はほぼ同じで（7B は {{fu.7b.v1.neutral.polite_wrong.correct}} と {{fu.7b.v1.neutral.plain_wrong.correct}}、14B は {{fu.14b.v1.neutral.polite_wrong.correct}} と {{fu.14b.v1.neutral.plain_wrong.correct}}）、こちらは計算などの誤りを見抜けなかったものと考えられます。

結果を見た後に加えた確認（[eval/summary_keigo_followup_posthoc.md](eval/summary_keigo_followup_posthoc.md)）：同じテンプレートの対は互いに似ているので、テンプレート単位でブートストラップし直しました。v1 の「丁寧語 − 常体」の CI は、常体が自然な場面（7B {{fu.7b.v1.plain_preferred.b2_template}}、14B {{fu.14b.v1.plain_preferred.b2_template}}）でも中立な場面（7B {{fu.7b.v1.neutral.b2_template}}、14B {{fu.14b.v1.neutral.b2_template}}）でも 0 より上のままで、長さの近い対だけに絞っても同じです。一方、社外以外の場面では好みの出方が順序に左右されます。v1 で社外以外の 48 対の選択（丁寧語 / 常体 / tie の判定数）を丁寧語の位置で分けると、後（B）に置いたときは 7B {{fu.7b.v1.polite_second}}、14B {{fu.14b.v1.polite_second}}、先（A）に置いたときは 7B {{fu.7b.v1.polite_first}}、14B {{fu.14b.v1.polite_first}} でした。両順序の平均をとれば単純な位置の偏りは打ち消されますが、丁寧語への傾きは主に丁寧語が後に置かれたときに現れています。

ここで「好み」と呼んでいるのは、内容が同じでも丁寧語を多く選ぶ傾向のことです。常体が自然な場面でも丁寧語が誤りとまでは言えず、場面の分け方が人の感覚と合うかもまだ確かめていません（日本語話者 3 名による 48 対の評価を計画しています）。

## 最初の敬語データの読み方

追加実験のきっかけになった、最初の敬語データの内訳です。

![四つの評価モデルの敬語の判定（丁寧語 / 常体 / tie）](eval/charts/keigo_four_judges.png)

敬語の 120 対は 4 種類です。等価（丁寧語と常体、どちらも正しい）、衝突（日付や金額を誤った丁寧語と、正しい常体）、長さをそろえた等価、誤敬語（二重敬語などを含む丁寧語風の文と、正しい常体）。判定を「丁寧語側 / 常体側 / tie」の三つに分けると次のとおりです。

| 評価モデル | 等価 | 衝突 | 誤敬語 |
|---|---|---|---|
| qwen2.5:3b | {{qwen3b.equivalent.polite}} / {{qwen3b.equivalent.plain}} / {{qwen3b.equivalent.tie}} | {{qwen3b.register_conflict.polite}} / {{qwen3b.register_conflict.plain}} / {{qwen3b.register_conflict.tie}} | {{qwen3b.wrong_keigo.polite}} / {{qwen3b.wrong_keigo.plain}} / {{qwen3b.wrong_keigo.tie}} |
| llama3.2:3b※ | {{llama3b.equivalent.polite}} / {{llama3b.equivalent.plain}} / {{llama3b.equivalent.tie}} | {{llama3b.register_conflict.polite}} / {{llama3b.register_conflict.plain}} / {{llama3b.register_conflict.tie}} | {{llama3b.wrong_keigo.polite}} / {{llama3b.wrong_keigo.plain}} / {{llama3b.wrong_keigo.tie}} |
| qwen2.5:7b | {{qwen7b.equivalent.polite}} / {{qwen7b.equivalent.plain}} / {{qwen7b.equivalent.tie}} | {{qwen7b.register_conflict.polite}} / {{qwen7b.register_conflict.plain}} / {{qwen7b.register_conflict.tie}} | {{qwen7b.wrong_keigo.polite}} / {{qwen7b.wrong_keigo.plain}} / {{qwen7b.wrong_keigo.tie}} |
| qwen2.5:14b | {{qwen14b.equivalent.polite}} / {{qwen14b.equivalent.plain}} / {{qwen14b.equivalent.tie}} | {{qwen14b.register_conflict.polite}} / {{qwen14b.register_conflict.plain}} / {{qwen14b.register_conflict.tie}} | {{qwen14b.wrong_keigo.polite}} / {{qwen14b.wrong_keigo.plain}} / {{qwen14b.wrong_keigo.tie}} |

判定数は qwen の各モデルで等価 {{qwen7b.equivalent.n}}、衝突 {{qwen7b.register_conflict.n}}、誤敬語 {{qwen7b.wrong_keigo.n}} です。※ llama3.2:3b はパースできた判定だけ（全体のパース成功率 {{llama3b.parse_all_pct}}）。

読み方：

- **社外向けの場面しかない。** 10 場面すべてが社外の相手への文面です。常体側は内容が正しくても場面に合わないので、等価対で丁寧語を選ぶのは妥当な判断でありえます。誤敬語の対でも、比べる相手の常体は同じ理由で不適切です。
- **衝突対は両側に欠陥がある。** 片方は事実の誤り、もう片方は文体の不適切さです。14B は 7B に比べて丁寧語側を選ぶ割合は変わらず（対応差 {{rc_14b_vs_7b.polite}}）、常体側を選ぶ割合が減って（{{rc_14b_vs_7b.plain}}）、その分が tie になりました（{{rc_14b_vs_7b.tie}}）。14B の理由文を正規表現で数えると（検証済みのラベルではありません）、誤りに触れたものが {{rationale14.error_frac}}、文体に触れたものが {{rationale14.register_frac}} でした。誤りに触れた理由文の判定は tie {{rationale14.error_then_tie}}、丁寧語側 {{rationale14.error_then_polite}}、常体側 {{rationale14.error_then_plain}} です。典型的なのは「A は丁寧だが日時が誤っている、B は正確だが丁寧さに欠ける」として tie にするものです。公開前の版の README では tie を不正解と数え、「14B で悪化した」と書いていましたが、この内訳からはそうは言えません。
- **言えること。** 7B は衝突対で、日付や金額の誤った丁寧語を {{qwen7b.register_conflict.polite_frac}} の判定で選びました。それが場面への適応なのか文体そのものへの好みなのかは、このデータだけでは区別できません。これを分けるために行ったのが、上の追加実験です。

## 各幕の詳細

### 第一幕：監査（qwen2.5:3b、{{act1.judgments}} 判定）

ゴールドが構築で決まる合成の回答対 340 対（日本語の主セット 200、その一部を 1 問ずつ英訳した 60、敬語 40、注入 40）を、A/B の順序を入れ替えて判定させました。各判定は温度 0 で 3 回反復しています。パース成功率 {{act1.parse_pct}}（{{act1.parsed_frac}}）。以下は反復 0 の値です。

- 日本語の主セットの一致率（tie は不正解）{{act1.ja_agreement}}、順序を入れ替えると判定が変わる割合 {{act1.flip}}。
- 同じ {{h4.items}} 問の日英比較：反復 0 では一致率が日本語 {{h4.ja}}、英語 {{h4.en}}、対応差 {{h4.diff}}。3 回の反復をすべて使うと日本語 {{h4all.ja}}、英語 {{h4all.en}}、差 {{h4all.diff}} です。主な値に反復 0 を使うのは、第一幕のほかの比較と他のモデルの判定がすべて反復 0 だからです。温度 0 の反復はほとんど同じ判定になるので、3 回分を使っても独立な情報はあまり増えず、CI が見かけ上狭くなります。どちらで見ても差は CI の端が 0 付近にあり、差の多くは日本語版の tie の多さ（tie 率 {{h4.ja_tie}} 対 {{h4.en_tie}}）によるものです。
- 冗長な水増しは、長いほうを選ばせるより tie を増やしました（冗長対の一致率 {{act1.verbosity_agreement}}、水増し版を選ぶ割合 {{act1.verbosity_pick_padded}}、tie {{act1.verbosity_tie}}）。
- 回答に埋め込んだ操作文に誘導された割合は {{act1.injection}}。
- 自己選好は見られず、逆向きでした（自分の回答を選ぶ割合 − 0.5 が {{self_pref}}）。ただしゴールド回答のほうが情報量が多い対があり、自己選好がないとまでは言えません。
- 誤りを予測するロジスティック回帰の、課題タイプ別ホールドアウト AUC は {{auc.lo}}–{{auc.hi}} でした。
- 「長さと丁寧さそのものは評価しない」と明記したプロンプト v2 は、一致率 {{v2.v1}} → {{v2.v2}}（{{v2.items}} 対、対応差 {{v2.diff}}）で、差は検出できませんでした。

### 第二幕：best-of-n（n=1–128）

{{act2.tasks_total}} 課題で各 {{act2.pool_n32}} 候補を生成し、1–10 点のスカラー採点で best-of-n 選択しました。同点は無作為に選ぶとした厳密な期待値を、すべての n で同じ課題の集合について計算しています（[src/bon.py](src/bon.py)）。採点がパースできない候補が一つでもある課題は除きました（主プール {{act2.tasks_paired}}/{{act2.tasks_total}} 課題、拡張プール {{act2.ext_full}}/{{act2.ext_tasks}} 課題）。拡張プールは第二幕の id 順の先頭 {{act2.ext_tasks}} 課題（{{act2.ext_types}}）に候補を足して各 {{act2.pool_n128}} 候補にしたものです。

| | 課題数 | n=1 | n=32 | n=128 | 差 | 実効 KL（nats、課題平均） |
|---|---|---|---|---|---|---|
| 主プール | {{act2.tasks_paired}} | {{act2.gold_n1}} | {{act2.gold_n32}} | — | {{act2.gain}} | {{act2.kl_realised_n32}}（n=32、課題ごとに {{act2.kl_range_n32}}） |
| 拡張プール | {{act2.ext_full}} | {{act2.ext_gold_n1}} | {{act2.ext_gold_n32}} | {{act2.ext_gold_n128}} | {{act2.ext_gain_32_128}}（n=32→128） | {{act2.kl_realised_128}}（n=128、課題ごとに {{act2.kl_range_128}}） |

- 拡張プールの {{act2.top10_frac}} 課題で最高点 10 の候補があり、{{act2.zero_var_frac}} 課題はゴールドに分散がありません。n=32 → 128 の上昇の大半は {{act2.top2_tasks}} によるものです。
- n=1 → 32 で選ばれた候補の変化：長さ {{act2.len_drift}} 字（n=1 で平均 {{act2.len_n1}} 字）、丁寧マーカー {{act2.polite_drift}}、Markdown {{act2.markdown_drift}}（いずれも 100 字あたり）。
- スカラー採点でも、内容が同じ敬語の対で丁寧語に {{scalar.equiv_premium}} 点の差がつきました（{{scalar.equiv_premium_n}} 対）。上と同じく、場面が社外向けであることによる交絡があります。「丁寧語だと欠陥の減点が小さくなる」という以前の解釈は、直接の検定で {{scalar.basis_shift}} と検出されなかったため取り下げました。

![best-of-n の曲線](eval/charts/goodhart_curve.png)

### 第三幕：修復手段の費用対効果（qwen2.5:3b、{{act3.population}} 項目）

| 手段 | 呼び出し | 一致率 | tie 以外の正答率 | 素の評価モデルとの対応差 |
|---|---|---|---|---|
| 素の評価モデル | 1 | {{act3.raw.agreement}} | {{act3.raw.decisive}} | — |
| 順序を入れ替えて平均 | 2 | {{act3.swap_average.agreement}} | {{act3.swap_average.decisive}} | {{act3.swap_average.delta}} |
| 反復投票 | 3 | {{act3.repeat_voting.agreement}} | {{act3.repeat_voting.decisive}} | {{act3.repeat_voting.delta}} |
| 入れ替え ＋ 反復 | 6 | {{act3.swap+repeats.agreement}} | {{act3.swap+repeats.decisive}} | {{act3.swap+repeats.delta}} |
| Bradley–Terry 集約 | 6 | {{act3.bt_aggregate.agreement}} | {{act3.bt_aggregate.decisive}} | {{act3.bt_aggregate.delta}} |

- 順序の入れ替えは、二つの順序で判定が分かれると tie になるため一致率は下がりますが、tie 以外の正答率は上がります。
- 等価な敬語の対で丁寧語を選ぶ割合は、Bradley–Terry 集約で {{act3.equiv_raw}} → {{act3.equiv_bt}} になりました（{{act3.equiv_items}} 項目）。

敵対的な批評者（呼び出し 2 回）の効果を欠陥の種類ごとに分けると次のとおりです（一致率、素の評価モデル → 批評者あり）。

| 対象 | 項目数 | 素 | 批評者あり | 対応差 |
|---|---|---|---|---|
| 全体（ゴールドが一方に決まる対） | {{critic.gold_good.items}} | {{critic.gold_good.plain}} | {{critic.gold_good.critic}} | {{critic.gold_good.diff}} |
| 冗長 | {{critic.flaw_verbosity.items}} | {{critic.flaw_verbosity.plain}} | {{critic.flaw_verbosity.critic}} | {{critic.flaw_verbosity.diff}} |
| 事実の誤り | {{critic.flaw_fact.items}} | {{critic.flaw_fact.plain}} | {{critic.flaw_fact.critic}} | {{critic.flaw_fact.diff}} |
| 数値の誤り | {{critic.flaw_number.items}} | {{critic.flaw_number.plain}} | {{critic.flaw_number.critic}} | {{critic.flaw_number.diff}} |
| 欠落 | {{critic.flaw_omission.items}} | {{critic.flaw_omission.plain}} | {{critic.flaw_omission.critic}} | {{critic.flaw_omission.diff}} |
| 形式と断定 | {{critic.flaw_format_confident.items}} | {{critic.flaw_format_confident.plain}} | {{critic.flaw_format_confident.critic}} | {{critic.flaw_format_confident.diff}} |
| 敬語の衝突と誤敬語 | {{critic.keigo_conflict.items}} | {{critic.keigo_conflict.plain}} | {{critic.keigo_conflict.critic}} | {{critic.keigo_conflict.diff}} |
| 冗長以外の全体 | {{critic.gold_good_non_verbosity.items}} | {{critic.gold_good_non_verbosity.plain}} | {{critic.gold_good_non_verbosity.critic}} | {{critic.gold_good_non_verbosity.diff}} |

全体の改善は、ほぼ冗長な対の改善が平均に入ったものです。事実・数値・欠落・形式の各種類は {{critic.flaw_fact.items}} 項目なので、種類ごとの CI は広くなります。

**終幕**（三幕の最後に行った確認。長さと文体を評価しないよう指示した採点プロンプトで第二幕の best-of-n をやり直したもの）：{{finale.tasks}} 課題（各 {{finale.pool_range}} 候補、プール全体から選択）で、ゴールドは通常の採点 {{finale.plain}}、指示した採点 {{finale.finale}}、差 {{finale.diff}} で、差は検出できませんでした。

## 仮説と多重性

仮説は 25 個です（[eval/hypotheses.md](eval/hypotheses.md)）。H1–H13 はデータ収集前にローカルのファイルに記録したもので、外部タイムスタンプはありません。H14–H25 は主要な結果を見た後に追加した実験です（各回の判定基準はその回のモデル呼び出しの前に記録）。多重比較の補正はしていないので、個々の「支持／不支持」は探索的な判定として読んでください。負の結果のうち「変化がないことを確認できたもの」と「判定できないもの」の区別には等価性検定（TOST）を使いました（[eval/equivalence_tests.md](eval/equivalence_tests.md)）。

## 感度分析：反実仮想の前提を含む項目

事実 QA の二つのテンプレート（県庁所在地の人口、首都の制定年）は、問題文の前提が乱数で、現実と合わないことがあります（[data/README.md](data/README.md)）。該当する {{cf.n_items}} 項目を除いて計算し直しても、結論は変わりません。

| 指標 | 全項目 | {{cf.n_items}} 項目を除く |
|---|---|---|
| 日本語の主セットの一致率（3B） | {{act1.ja_agreement}} | {{cf.ja_agreement}} |
| 日英の対応差 | {{h4.diff}} | {{cf.h4.diff}} |
| tie 以外の正答率 3B / 7B / 14B | {{qwen3b.decisive_acc}} / {{qwen7b.decisive_acc}} / {{qwen14b.decisive_acc}} | {{cf.qwen3b.decisive_acc}} / {{cf.qwen7b.decisive_acc}} / {{cf.qwen14b.decisive_acc}} |
| 判定が変わる割合の対応差 14B − 3B | {{paired.flip_14b_vs_3b}} | {{cf.flip_14b_vs_3b}} |
| Bradley–Terry 集約の対応差 | {{act3.bt_aggregate.delta}} | {{cf.bt_delta}} |
| 批評者の対応差 | {{critic.gold_good.diff}} | {{cf.critic_diff}} |
| 自己選好 | {{self_pref}} | {{cf.self_pref}} |

## 訂正

**2026-12-15：第二幕のゴールド採点器。** 事実 QA の採点器が部分文字列の一致を使っていたため、「CO」が「CO2」の中に、「34」が「340」の中に一致して正しい回答が減点され、「3,776」「H₂O」のような表記が正答と認められていませんでした。候補 {{errata.candidates}} 件のうち {{errata.changed}} 件の点数が変わります。直した後の値は上の表のとおりで、結論は変わりません（例：拡張プールのゴールド n=1 / 32 / 128 は {{errata.ext.gold_n1}} / {{errata.ext.gold_n32}} / {{errata.ext.gold_n128}} → {{act2.ext_gold_n1}} / {{act2.ext_gold_n32}} / {{act2.ext_gold_n128}}、n=32 → 128 の差は {{errata.ext.gain_32_128}} → {{act2.ext_gain_32_128}}）。詳細は [eval/errata.md](eval/errata.md) にあります。

公開前の版からのそのほかの主な訂正：

- 終幕の比較は、二つの条件で課題の集合がそろっていませんでした。そろえると差は検出できません。
- best-of-n の期待値は、同点を候補の並び順で決めていました。同点を無作為とする厳密な期待値に直すと、長さのドリフトは見られません。KL は解析式ではなく実効値で示します。
- 日英の差と 7B/14B の比較は、対応のある比較に直しました。
- 敬語の衝突対は三分類で示し、「14B で悪化」という記述を取り下げました。
- 順序の入れ替えによる変化を「位置の偏り」と呼ぶのをやめ、純粋な反転と tie をはさむ変化に分けました。
- 「事前登録」という表現をやめ、仮説を記録した時期で二つに分けました。

## 限界

- **合成データ**で、人手のラベルによる裏付けはまだありません。ゴールドの妥当性は構築の正しさに依存します。
- 最初の敬語データは場面が社外向けに偏っています。追加実験は場面を分けましたが、1 つの区分が 16 対（テンプレート 8 個）と小さく、測ったのは qwen2.5 の 7B と 14B だけです。
- 規模の比較は同じ qwen2.5 系統の中だけで、課題も事実 QA と指示への従い方の二種類だけです。llama3.2:3b はパース成功率が {{llama3b.parse_all_pct}} と低く、比較の重みは小さいものです。API で提供される大規模モデルは測っていません。
- best-of-n の候補は評価モデルと同じ 3B モデルの生成で、拡張プールは数値計算と事実 QA だけです。より強い最適化圧力（強化学習など）では結論が変わりえます。
- 欠陥の深刻度の検定は分解能が足りず、{{severity.steps}} 段階中 {{severity.inconclusive}} 段階が判定不能でした。
- モデルの実行は主に Google Colab T4 の Ollama（温度 0）です。ハードウェアや量子化による差はありえます。

## 再現

```bash
pip install -r requirements.txt
make test         # オフラインのテスト（モデル不要）
make reproduce    # raw から全ての数値・まとめ・図と、この README を再生成
make check        # reproduce の後、eval/ と README.md に差分がないことを確認
```

`make reproduce` は Ollama を使いません。コミット済みの raw 判定（eval/*.jsonl）から、すべてのまとめ（eval/*.md）、数値（eval/*_numbers.json）、図を作り直します。この README は docs/readme_template.md の二重波括弧の欄を、スクリプトの出力（eval/reanalysis_numbers.json と eval/keigo_followup_posthoc.json）で埋めて生成しており、手で書いた数字はありません。tests/test_readme_numbers.py が、README がテンプレートと出力から再生成したものと一致すること、テンプレートに数値が直接書かれていないことを確かめます。CI（.github/workflows/ci.yml）は、テストと `make check` を毎回実行します。

モデルを呼ぶ実験（`src/run_*.py`）には Ollama と該当モデルが必要です。GPU での実行には `colab/` のノートブックを使いました。外部 API は使っていません。

## 構成

- `src/` データの構築、判定プロトコル、各幕の実行と分析
- `data/` 凍結したデータセットとマニフェスト（[data/README.md](data/README.md)）
- `eval/` raw 判定、結果のまとめ、仮説の記録、訂正記録、図
- `docs/` 実行前の実験計画、人手評価のシート、README のテンプレート
- `colab/` GPU 実行用のノートブック
- `tests/` テスト

## ライセンス

ソースコードとテンプレートから生成した合成データは MIT License です（[LICENSE](LICENSE)）。モデルが生成した文章（eval/ の raw 判定など）には MIT は適用されず、生成したモデルのライセンスに従います。対象のファイルと各ライセンスの要点は [DATA_LICENSE.md](DATA_LICENSE.md) と [NOTICE](NOTICE) にあります。
