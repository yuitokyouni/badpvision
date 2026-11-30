# SPEC.md — バドミントン試合分析パイプライン v1 (rallycv)

## 0. このドキュメントの扱い

- 本ファイルが単一の真実源。スキーマ・契約の変更は、実装より先にここを更新する。
- 仕様に無い判断が必要になったら、実装を止めて TODO.md に質問を書き、停止する。仕様を発明しない。
- 各マイルストーン(M)は完了条件を満たしてから次へ進む。完了条件をモックやスタブで形式的に満たすことは違反。

### 0.1 v0 からの変更点(要約)

| 項目 | v0 | v1 |
|---|---|---|
| 対象 | シングルス、後方高所アングル | ダブルス(シングルスも可)、固定カメラなら任意アングル。ただし 3.6 の精度ゲートで品質を管理 |
| キャリブレーション | プレーヤー上で外周 4 隅をクリック(4 点厳密解) | 6 点以上の最小二乗 + leave-one-out 検証 + 精度マップ(M7) |
| 選手トラック | 省略可 | 必須(M8)。4 人をスロット固定で追跡 |
| 打者・配球 | なし | 打者帰属と、配球先の近似(M9) |
| 分析 | なし | ルールベースの「要確認場面」抽出とレポート(M10) |
| sidecar | schema 0.2 | schema 0.3(0.2 と後方互換。追加のみ) |

## 1. 目的とスコープ

**目的**: ダブルスのペアが試合映像を振り返る際、「この場面の配球は良くない」「この場面でこの位置にいるのは良くない」といった議論の材料になる場面を、定量指標付きで自動抽出する。抽出は**候補提示**であり、良し悪しの最終判断は人が映像で行う。システムは断定しない。

入力: 三脚で固定したカメラによるバドミントン動画(mp4 / mov)。パン・ズーム・手持ちは不可。
出力:
- `tools/player/rally_player_v1.html` が読み込める sidecar JSON(schema 0.3)
- 層別の QC 画像・レポート(`docs/qc/`)
- 要確認場面リスト `data/out/{video_id}.flags.csv` と分析レポート `docs/qc/{video_id}_report.html`

スコープ:
L0 取込 → キャリブレーション(半自動) → 選手検出・追跡 → ヒット(手動打刻 または 自動検出) → 打者帰属・配球近似 → ルール評価 → sidecar・レポート出力 → 評価ハーネス。

スコープ外(実装禁止): モデルの学習・微調整、シャトルの 3D 復元、球種分類の学習、カメラが動く動画、完全自動キャリブレーション、レンズ歪み補正、Web フレームワーク導入、クラウド連携、LLM 呼び出し。

### 1.1 実装の優先順位

ヒットは M5 の手動打刻で代替できるため、目的に直結する経路を先に通す。

```
M0 → M1 → M7(キャリブ) → M8(選手) → M5(打刻拡張) → M9(打者・配球) → M10(分析) → M11(プレーヤー表示)
→ その後 M2 → M3 → M4 → M6(シャトル自動化で手動打刻を置き換える)
```

## 2. リポジトリ構成(この通りに作る)

```
repo/
  SPEC.md
  TODO.md                    # エージェントの質問・未決事項・停止理由
  README.md                  # 実行方法とevalの読み方のみ。宣伝文不要
  NOTICE                     # 第三者コード・重みの出典とライセンス
  pyproject.toml             # uv 管理, Python 3.11
  configs/default.yaml       # 全閾値・パラメータ(6章)
  src/rallycv/
    __init__.py
    ingest.py                # L0
    calib.py                 # M7 キャリブレーション(ホモグラフィ・精度マップ)
    courtmodel.py            # コート寸法・ライン・名前付き交点の辞書(3.5)
    players.py               # M8 検出・姿勢・追跡
    roster.py                # roster.yaml の読込・検証(3.7)
    shuttle.py               # TrackNetV3 ラッパ(推論のみ)
    audio.py                 # 音声オンセット(補助センサー)
    hits.py                  # ヒット検出(融合)
    rallies.py               # ラリー分割
    attribution.py           # M9 打者帰属・配球近似
    analysis.py              # M10 指標計算・ルール評価
    report.py                # M10 静的 HTML レポート生成(テンプレート文字列のみ)
    sidecar.py               # スキーマ定義・入出力・validate
    eval.py                  # 層別メトリクス
    cache.py                 # content-hash キャッシュ
    cli.py                   # entrypoint (rallycv コマンド)
  tools/player/rally_player_v1.html   # 既存。M5 と M11 以外で変更禁止
  tools/calib/calib_v1.html           # M7 で新規作成。M7 以外で変更禁止
  third_party/               # TrackNetV3 のコード配置場所(ライセンス確認の上)
  data/                      # 全体を .gitignore(sources.csv と golden/*.csv を除く)
    raw/  models/  work/  golden/  out/
  docs/qc/
  tests/
```

## 3. 不変契約

### 3.1 sidecar スキーマ v0.3

v0.2 と後方互換(フィールド追加のみ。削除・意味変更なし)。既存プレーヤーは `type` が `"end"` 以外のイベントと未知フィールドを無視することを確認済み(rally_player_v1.html の loadSidecar)。

```jsonc
{
  "meta": {
    "schema": "0.3",
    "fps": 60,
    "dur": 612.4,
    "video_hash": "a1b2c3d4e5f6",
    "H_court": [/* 3x3 行優先 9 要素。コート座標(m) → 画像ピクセル。h33=1 に正規化 */],
    "n_players": 4,                       // 2 | 4
    "roster": [                           // n_players=4 のとき必須
      { "slot": 0, "team": "A", "name": "yuito" },
      { "slot": 1, "team": "A", "name": "partner" },
      { "slot": 2, "team": "B", "name": "opp1" },
      { "slot": 3, "team": "B", "name": "opp2" }
    ],
    "focus_team": "A",                    // 分析の主体チーム
    "calib": {                            // M7 の結果
      "n_pts": 9, "rms_px": 1.4, "loo_rms_px": 2.9,
      "sigma_px": 4.0,                    // 足元点の想定画素誤差(config)
      "err_m_side0": 0.18, "err_m_side1": 1.35,   // 各ハーフの平均位置誤差(m, 1σ)
      "low_precision": [1]                // err_m が閾値超えのハーフ(0|1)
    }
  },
  "events": [
    { "t": 3.42, "p": 0, "h": 1, "s": "unknown",
      "from": [4.1, 2.9], "to": [1.2, 10.8], "to_src": "next_hitter",
      "pos": [/* 打球時刻の 4 スロット位置 x0,y0,...,x3,y3。欠測は null */] },
    { "t": 3.87, "type": "end", "rally": 0, "winner": 0, "outcome": "WIN", "shots": 5 },
    { "t": 3.42, "type": "flag", "rule": "R2", "team": "A", "slots": [0, 1],
      "rally": 0, "shot": 3, "clip": [1.42, 5.42],
      "metrics": { "dist": 0.8 }, "msg": "A ペアの間隔 0.8 m (閾値 1.2 m)" }
  ],
  "tracks": {
    "F": 18372,
    "players":    [/* n_players=2 のときのみ: f32 F*4 (v0.2 と同義) */],
    "players_d":  [/* n_players=4: f32 F*8, スロット順 x,y コート座標(m)。欠測 NaN */],
    "players_conf": [/* f32 F*4, 検出スコア 0–1。欠測 0 */],
    "players_err":  [/* f32 F*4, 位置誤差(m, 1σ)。3.6 の精度マップから算出 */],
    "shuttle":    [/* v0.2 と同義 */],
    "shuttle_px": [/* v0.2 と同義 */]
  }
}
```

フィールド定義:
- hit イベント: `t`(秒, 必須), `p`(打者のサイド 0|1), `h`(打者スロット 0–3), `s`(球種キー), `from`(打者の足元位置), `to`(配球先の近似, 3.8), `to_src`("next_hitter"|"manual"), `pos`(打球時刻の 4 人の位置), `f`(飛翔秒)。`wp`,`n`,`alt` は v1 でも出さない。
- end イベント: v0.2 と同じ。
- flag イベント: `t`, `type:"flag"`, `rule`, `team`, `slots`, `rally`, `shot`, `clip`([t0,t1] 秒), `metrics`(dict), `msg`(日本語 1 行)。
- `sidecar.validate(obj)` を実装し、全出力はこれを通してから書き出す(型・範囲・単調増加 t(hit/end について)・F と配列長の整合・roster のスロット重複なし・NaN は players_d のみ許可)。

### 3.2 ゴールデン CSV

`data/golden/{video_id}.csv`、ヘッダ付き:

```
video_id,rally,shot,t_hit,player,stroke,outcome,hitter,land_x,land_y
```

- v0 の列(`video_id`〜`outcome`)の定義は不変。`player` はサイド(0=手前)。
- 追加列はすべて任意(空可): `hitter`(スロット 0–3)、`land_x`,`land_y`(ラリー最終打の落下点, コート座標 m)。
- eval は列名で読む。v0 形式(追加列なし)の CSV も受け付ける。不正行は行番号付きで報告して停止する。

### 3.3 キャッシュと来歴

v0 と同じ。ステージ名に `calib`, `players`, `attribution`, `analysis` を追加。人手入力ファイル(calib クリック JSON, roster.yaml, golden CSV)は内容ハッシュを依存として manifest に記録し、変更されたら下流を再計算する。

### 3.4 動画正規化(L0)

- CFR 化: `ffmpeg -i in -vf fps=<fps> -c:v libx264 -crf 18 -preset fast -c:a copy out.mp4`。fps は元動画の公称値を丸めた 30 または 60。解像度は変更しない。
- iPhone の MOV に対応する: 回転メタデータは ffmpeg の自動回転に任せ、適用後の W, H を記録する。
- `color_transfer` が HLG(arib-std-b67)または PQ(smpte2084)の HDR 動画は、色閾値が狂うため既定で停止し、SDR で撮り直すか書き出し直すよう促すメッセージを出す(`ingest.hdr_policy: error`)。`tonemap` を選んだ場合は `ingest.tonemap_vf` の filter 文字列を使う。
- 以降の全ステージは CFR 前提。フレーム↔時刻の変換は `t = frame / fps` に固定する。

### 3.5 座標系とコートモデル

- コート座標はメートル。原点 = 手前サイドから見て左のコーナー。x∈[0, 6.10](幅)、y∈[0, 13.40](長さ)、ネットは y=6.70。サイド 0 = y<6.70(手前)。
- ライン寸法はラインの外縁で定義(幅 40 mm)。v1 はライン中心線で近似してよく、その旨を README に書く。
- `courtmodel.py` は名前付き交点の辞書を持つ。名前は `x{X}_y{Y}`(例 `x0.46_y0.76`)。
  - 縦線 X ∈ {0, 0.46, 3.05, 5.64, 6.10}、横線 Y ∈ {0, 0.76, 4.72, 8.68, 12.64, 13.40}。センターライン(X=3.05)は Y∈[0, 4.72] と [8.68, 13.40] にのみ存在する。存在しない交点は辞書に入れない。
  - ネットポスト根元: `post_L` = (0, 6.70), `post_R` = (6.10, 6.70)。ポストはダブルスサイドライン上に立つ(競技規則)。
- スロット: 人物に固定(0–3)。team A = {0,1}, team B = {2,3}。サイドはフレームごとに y から導出する(エンド交代でスロットは変わらない)。

### 3.6 キャリブレーション契約(M7)

入力: `tools/calib/calib_v1.html` が出力する `data/raw/{video_id}.calib.json`:

```json
{ "video_hash": "...", "t": 12.0, "points": [ { "name": "x0_y0", "u": 1351.2, "v": 1604.4 } ] }
```

- `video_hash` は元動画(ingest 前)の video_hash(3.3)。
- 点には任意で `"check": true` を付けられる。check 点は H の推定に使わず、再投影誤差の検証にのみ使う(M7 完了条件の「キャリブレーションに使っていない交点」)。1 の点数・両サイド条件は check でない点で数える。

calib_v1.html の仕様:
- 動画ファイルを開き、任意時刻のフレームで画像上をクリック → 3.5 の辞書から交点名を選ぶ、を繰り返す。
- 画面上に、現在の点で解いた H によるコートモデルの重ね描きと点ごとの再投影誤差を表示する(6 点以上で表示)。
- 「直線スナップ」(任意): クリック点の近傍 ±15 px でライン色画素を抽出し、2 本の直線の交点に吸着する。ライン色は HSV 範囲を UI で指定する。
- JSON をダウンロードする。ブラウザ永続化 API(localStorage 等)は使用禁止。外部ライブラリ禁止。

`rallycv calib <video>` の処理:
1. 点数 ≥ `calib.min_pts`(既定 6)、サイド 0 側(y<6.70)とサイド 1 側(y>6.70)にそれぞれ ≥2 点、ポスト根元は y=6.70 扱い。満たさなければ停止。
2. `cv2.findHomography(src, dst, method=0)`(正規化 DLT + LM)でコート→画像の H を解く。条件数が `calib.max_cond` を超えたら(共線に近い配置)停止。
3. 指標: `rms_px`(全点の再投影 RMS)と `loo_rms_px`(1 点ずつ抜いて解き直し、抜いた点の再投影誤差 RMS)。`rms_px > calib.max_rms_px` または `loo_rms_px > calib.max_loo_rms_px` なら停止し、誤差の大きい点名を報告する。
4. 精度マップ: 画像→コート写像 g = H⁻¹ の画素ヤコビアン J(2×2)から、位置誤差 err_m(x,y) = sigma_px · sqrt(λ_max(J Jᵀ)) を 0.25 m 格子で計算する。各ハーフの平均を `err_m_side0/1` とし、`calib.max_err_m` を超えたハーフを `low_precision` に入れる。
5. QC: `docs/qc/{video_id}_calib.png`(コートモデル重ね描き + 点ごとの誤差ラベル + 精度マップのヒートマップ)。

背景: 床面近くの低い位置から斜めに撮ると、奥側のハーフは地平線の近くに写り、数画素の誤差が 1 m 級の位置誤差になる(実例: 奥ハーフで 5 px ≈ 1 m)。ネットを越えた側に対応点が無いと外挿になり、さらに悪化する。このため 1 の両サイド条件と 4 の精度ゲートを必須とする。

### 3.7 選手検出・追跡契約(M8)

- 検出と姿勢: torchvision `keypointrcnn_resnet50_fpn`(既存依存の範囲内)。重みは `players.weights` のローカルパスから `load_state_dict` で読む(自動ダウンロード禁止)。出典とライセンスは NOTICE に記録する。
- 推論間引き: 約 `players.target_hz` Hz になるフレーム間隔で推論する(間隔 = round(fps / target_hz))。欠測 ≤ `players.max_gap_s` は線形補間、それ以上は NaN。`players.amp: true` のとき CUDA 上で autocast(fp16)を使う。
- 中断再開: `players.chunk_s` 秒ごとに部分結果を work 内のチャンクファイルとして書き、再実行時は完了済みチャンクを飛ばす(Colab などのセッション切断に備える)。shuttle ステージも同じ方式とする。
- 足元点(v1.1 で変更。ユーザー判断): 1 人につき左右 2 点の靴底点を観測する。各脚について、足首キーポイント(15, 16)を画像の下方向へ `players.sole_ratio` × すね長(同じ脚の膝 13/14 と足首の画素距離)だけ下げた点を靴底点とする。膝が無い脚は反対の脚のすね長を使う。足首と膝の判定はスコア ≥ `players.kp_thr`。**選手の位置は、2 点のうち画像で下側(v が大きい)の靴底点**(床に接している側)のコート座標とする。靴底点が 1 点も作れない検出は bbox 下辺中点を使う。
  - 理由: 床すれすれの撮影では、足首(床から約 7 cm)と靴底の画素差が奥側で 10–15 px あり、奥行き 3 m 前後の誤差になった(TODO Q8)。bbox 下端は光沢床への映り込みを含むことがあり使えない。
  - 2 点の平均を使わない理由: ホモグラフィは床面上の点を仮定するため、床から高さ h にある点は奥へ D·h/(h_cam − h) ずれる(D: カメラからの距離、h_cam: カメラの高さ)。実動画は h_cam ≈ 0.4 m で、上げた足 10 cm が 6 m 先で 2 m の誤差になり、同一人物の 2 点が 1 m 以上離れる検出が 54% あった。
  - `sole_ratio` の初期値 0.24 は、実動画の 12 足(手前・奥)で目視した 足首→靴底 / すね長 の平均(範囲 0.20–0.28)。
  - 両足が浮いている瞬間(ジャンプ)は奥へずれる。下の平滑化で抑える。
- コート内ゲート: 足元点をコート座標に写し、コートを側方 `players.margin_side`、後方 `players.margin_back` 広げた領域の外にある検出と、スコア < `players.det_thr` の検出を捨てる(隣のコートの人や観客を除外するため)。
- roster(人手): `data/raw/{video_id}.roster.yaml`

```yaml
focus_team: A
players:
  - { slot: 0, team: A, name: yuito }
  - { slot: 1, team: A, name: partner }
  - { slot: 2, team: B, name: opp1 }
  - { slot: 3, team: B, name: opp2 }
seeds:                       # 各スロットを、ある時刻の画像上の 1 点で指定する。エンド交代後は再シードを追加
  - { t: 5.0,   points: { 0: [2700, 1000], 1: [2860, 960], 2: [1270, 1100], 3: [1760, 1050] } }
  - { t: 940.0, points: { ... } }
swaps:                       # QC で見つけた ID 入れ替わりの訂正。t 以降の 2 スロットを交換
  - { t: 312.4, slots: [0, 1] }
```

- 外観特徴(v1.1 で変更): シャツ領域(肩 5/6・腰 11/12 で囲む四角形)と短パン領域(腰から膝 13/14 へ `players.shorts_frac` まで)のそれぞれについて、縁を 2 px 削った領域の Lab 中央値(計 6 次元)。外観距離 = 各次元の差を `players.app_sigma`([L, a, b] の典型的なばらつき)で割った値の二乗平均平方根。どちらかの領域が作れない場合、外観距離は 1.0 とする。
  - 理由: 実動画で、HSV ヒストグラム(胴体のみ)は同一人物と同ペアの相手の距離がほぼ同じ(奥ペア 0.51 / 0.56)で区別できなかった。奥ペアは短パンの明るさ(L 203 / 14)、手前ペアはシャツの b(125 / 112)で区別できる。
- 追跡(v1.1 で変更): シード時刻に各スロットを最近傍の検出に結び付け、外観テンプレート(上の外観特徴。シード時刻から `players.tmpl_s` 秒以内にそのスロットへ割り当てた検出の特徴の中央値。割り当てが無ければシード時刻の検出の特徴)を初期化する。各スロットは等速モデルの Kalman フィルタで状態(位置・速度)を持つ。加速度は白色雑音 σ = `players.accel_sigma`(m/s²)、初期速度の不確かさは `players.v0_sigma`(m/s)。観測の誤差共分散は 3.6 の精度マップ(sigma_px² · J Jᵀ)に下限 `players.meas_floor_m`² を足したもの。以降のフレームは、スロット × 検出のコスト = 予測とのマハラノビス距離(単位 σ) + `players.lambda_app` × 外観距離として `scipy.optimize.linear_sum_assignment` で割り当てる。割り当ての採否はマハラノビス距離 M だけで判定する: M ≤ `players.max_cost` は通常の更新、`max_cost` < M ≤ `players.max_cost_loose` は ID を割り当てたうえで観測の誤差を (M / max_cost)² 倍して更新(外れ値の影響を抑えつつ、取りこぼさない)、それを超える割り当ては欠測扱い。外観距離は誰に割り当てるかの順位付けだけに使う(実動画で、外観を採否に含めると重みを上げたときに正しい割り当てまで棄却され、欠測が 10–37% に増えたため)。前後方向に追跡し、シード間で結果が食い違う区間は TODO ではなく QC に赤で出す。
  - ネット制約: 選手はネットを越えないため、各スロットのサイドをシード時刻の位置で決め(次のシードまで固定。エンド交代は再シードで表す)、反対側に `players.net_margin_m` を超えて入った検出には割り当てない。奥側の誤差楕円は奥行き方向に長く、マハラノビス距離だけではネット越しの取り違えが起きたため。
  - 理由: 床すれすれの撮影では足元点の奥行き方向の雑音が 1 m 級になり、ユークリッド距離の割り当てでは選手の取り違えと軌跡の暴れが起きた。誤差の大きい方向(奥行き)を誤差の大きさで割って比べる。
- 平滑化(v1.1 で変更): 割り当てた観測列を Kalman フィルタ + RTS 平滑化(前後両方向の情報を使う)で平滑し、平滑後の軌跡から `players.robust_k` σ を超えて離れた観測の誤差を (r / robust_k)² 倍して平滑化し直す(`players.robust_iter` 回)。その結果を sidecar に出す(Savitzky–Golay は使わない)。平滑化前の生値は work に置く。
- QC: `docs/qc/{video_id}_ids.png`(各ラリー開始時刻での 4 スロットの切り抜きをグリッド表示。名前を焼き込み)と `docs/qc/{video_id}_feet.png`(数フレームの足元点重ね描き)。
- QC(ユーザー要望で追加): `docs/qc/{video_id}_topdown.mp4`。左に映像と足元点、右に俯瞰図(位置・3.6 の精度マップから求めた 1σ 誤差楕円・直近 2 秒の軌跡)。推論フレームごとに 1 コマ。前後のシードからの追跡が食い違う点は赤い輪で示す。

### 3.8 打者帰属と配球近似(M9)

- ヒットの供給元: `attribution.hits_source` = `golden`(M5 の手動打刻)| `auto`(M3)。
- サイド `p`: golden では `player` 列。auto ではラリー内で交互になる制約を使い、最初の打球のサイドは打球時刻にシャトル画素位置に最も近い選手のサイドとする。
- 打者スロット `h`: golden の `hitter` 列があればそれを使う。無ければ、該当サイドの 2 スロットのうち、打球時刻の bbox を上方向と左右に `attribution.reach_ratio` × bbox 高さだけ広げた領域とシャトル画素位置との距離が小さい方とする。シャトル画素位置が無い(手動打刻のみ)場合は推定しない(`h` を省略)。
- `from` = 打者の打球時刻の足元位置。
- `to`(ラリー最終打以外) = 次打の打者の、次打時刻の足元位置。`to_src="next_hitter"`。これは落下点ではなく「どの位置の相手に打たせたか」の近似で、打点と足元のずれ(リーチ 1 m 前後)を含む。README とレポートに明記する。
- `to`(ラリー最終打) = golden の `land_x, land_y` があればそれ、`to_src="manual"`。無ければ省略。
- `pos` = 打球時刻の 4 スロット位置(平滑後)。

### 3.9 分析ルール(M10)

原則:
- ルールはペアが議論して決める仮説であり、既定値は仮置き。すべてのしきい値は `configs/default.yaml` の `analysis` に置く。
- flag は「要確認の候補」。各 flag は計算に使った指標を `metrics` に必ず含める。
- ゲート: 関与するスロットの `players_err` > `analysis.max_err_m` の場面、および `low_precision` のハーフにいるスロットが関与する場面は評価しない(スキップ数をレポートに出す)。各ラリーの最初の `analysis.skip_first_shots` 打(サーブとレシーブ)はフォーメーション系ルールの対象外。
- 主体は `focus_team`。同じルールを相手チームにも適用し、比較用にレポートに出す。

指標(打球 i ごと):
- `recv_move`: 打球 i の時刻から次打時刻までに、次打の打者が動いた距離(m)。
- `pair_dx`, `pair_dy`, `pair_dist`: 相手の打球時刻における、主体ペア 2 人の横・縦の差と距離。
- `formation`: |pair_dy| < `analysis.form_tol` かつ |pair_dx| ≥ `analysis.form_tol` → `side_by_side`。|pair_dx| < `analysis.form_tol` かつ |pair_dy| ≥ `analysis.form_tol` → `front_back`。それ以外 → `transition`。
- `cover_r`: 相手の打球時刻に、主体ハーフを 0.25 m 格子で走査し、各格子点から主体ペアのうち近い方までの距離の最大値(被覆半径)。その最大値を取る点が `cover_gap`。

ルール(既定。すべて仮置き):
- R1 正面配球: 主体チームの打球 i で `recv_move < analysis.feed_m`(1.0)。相手がほぼ動かずに打てた。
- R2 ペア接近: 相手の打球時刻に `pair_dist < analysis.overlap_m`(1.2)。
- R3 被覆の穴: 相手の打球時刻に `cover_r > analysis.gap_m`(3.0)。
- R4 振られ: 相手の打球 i に対し、主体側の次打の打者の `recv_move > analysis.caught_m`(3.0)。
- R5 守備陣形: 主体チームの打球 i の `to` がネットから `analysis.deep_m`(4.0)以上離れている(相手を後ろに下げた)のに、相手の次打時刻の `formation` が `side_by_side` でない。

出力:
- sidecar に flag イベントを追加する(`clip` = [t − `analysis.clip_pre_s`, t + `analysis.clip_post_s`])。
- `data/out/{video_id}.flags.csv`: `t,rally,shot,rule,team,slots,clip_t0,clip_t1,metrics_json,msg,review`。`review` 列は空で出力し、人が `ok`(指摘が妥当)/`ng`(不当)/`?` を記入する。
- `docs/qc/{video_id}_report.html`: ルール別件数、人別の `to` 分布ヒートマップ(3×3 ゾーン)、フォーメーション構成比、精度ゲートによるスキップ数。静的 HTML。外部ライブラリなし。SVG は Python のテンプレート文字列で生成する。
- `review` 記入済みの flags.csv がある場合、`rallycv eval` はルール別の妥当率(ok / (ok+ng))を出す。

## 4. 技術制約

- Python 3.11、uv 管理。依存は pyproject 記載のもののみ: numpy, scipy, opencv-python-headless, torch, torchvision, pandas, pyarrow, pytest, click, pyyaml。ffmpeg は subprocess 呼び出し(システム依存として README に明記)。
- ライセンス: GPL/AGPL 依存の追加禁止(Ultralytics 系を含む)。TrackNetV3 はライセンスを確認してから third_party/ に配置し、出典・ライセンスを NOTICE に記録する。商用利用と両立しない場合は配置せず TODO.md に書いて停止する。
- モデル重みの自動ダウンロード禁止。パスは configs で受け、無ければ明確なエラーメッセージで停止する。
- GPU は任意。CUDA → MPS → CPU の順で自動選択し、ログに出す。CPU では遅くてよいが、`players.target_hz` で負荷を調整できること。
- Colab 等のリモート GPU で実行する場合も、ノートブックは `git clone`・`uv sync`・`uv run rallycv ...` を呼ぶだけとし、ロジックを書かない。ノートブックはリポジトリに置かない。手順は README に記載する。`data/work` は永続ストレージ(Google Drive 等)に置けるよう、パスを `configs` の `paths.work` で変更可能にする。
- notebook 禁止。すべて src + tests。print デバッグを残さない。
- LLM API の呼び出し禁止。出力はすべて決定的な計算で生成する。

## 5. マイルストーン

### M0 スキャフォールド

2 章の構成どおりの雛形。`cache.py`、`sidecar.py`(スキーマ 0.3 の定数と validate)、`courtmodel.py`、CLI の骨格。validate と courtmodel(交点辞書の件数と存在しない交点の除外)の単体テストを含める。

完了条件: `uv run pytest -q` が緑 / `uv run rallycv --help` が ingest, calib, players, shuttle, hits, rallies, attribute, analyze, export, eval, run を列挙する。

### M1 L0 取込

`rallycv ingest <video>`: ハッシュ計算 → 回転・HDR 判定 → CFR 化 → メタ抽出(fps, W, H, dur, color_transfer)→ work 配置 → manifest。

完了条件: `data/raw/` の実動画(iPhone の MOV を 1 本以上含む)で 2 回実行し、2 回目がキャッシュヒットでスキップされること。HDR 動画で停止メッセージが出ること(HDR 動画が無ければ TODO.md に記録)。

### M2 シャトル推論

v0 と同じ。`rallycv shuttle <video>` が TrackNetV3 の学習済み重みで推論し、`tracks.shuttle_px` を出す。入力解像度への座標復元を必ず検証する。

完了条件: 出力 sidecar をプレーヤーに動画と一緒に読み込ませ、シャトル軌跡が映像上のシャトルに目視で重なるスクリーンショットを docs/qc/ に置く。

### M3 ヒット検出 + ラリー分割

v0 と同じ(audio.py / hits.py / rallies.py)。音声のみのイベントは採用しない。

完了条件: `rallycv eval` がゴールデンのある動画でヒット F1(±2 フレーム)を出力すること。数値目標は設けない。まず測る。

### M4 評価ハーネス

v0 と同じ(ヒット P/R/F1、ラリー分割 IoU、球種 macro-F1 の枠)。加えて、ゴールデンに `hitter` があれば打者帰属の正解率、flags.csv に `review` があればルール別の妥当率を出す。

完了条件: ゴールデンのある 2 本以上で表が出る。README に数値の読み方を 1 段落。

### M5 プレーヤー拡張: アノテーション(HTML を触ってよい M の一つ)

`rally_player_v1.html` にアノテーションモードを追加する。

- `a`: 現在時刻に hit を追加(打者は直前に選択。既定は交互)
- 打者選択: `z` = サイド 0、`x` = サイド 1(v0 と同じ)。ダブルスでは `a` を押す前に `u`/`i`/`o`/`p` でスロット 0/1/2/3 を指定する(`e` は end に使用済みのため避ける。既存キーは Space・矢印・`,`・`.`・Escape)(`player` は roster とその時刻の位置から自動で決める。roster 未読込時はスロット指定を無効化)
- 数字キーで直近 hit の球種: `1`sv_s `2`sv_l `3`clear `4`drop `5`smash `6`net `7`lift `8`drive `9`push `0`block
- `d`: 直近 hit を削除 / `e`: 現在ラリーの end を打刻し、再押下で WIN→OUT→NET をトグル
- `l`: 直後の映像クリック 1 回を、現在ラリーの最終打の落下点として記録(H_court がある時のみ。H⁻¹ でコート座標化)
- `g`: 3.2 形式のゴールデン CSV をダウンロード
- 既存機能・キー割当・スキーマの後方互換を壊さない。ブラウザ永続化 API は使用禁止。
- 既知の脆弱点の修正: `tracks.players` が無く `tracks.shuttle` だけがある sidecar で `sample()` が null 参照で落ちる。null 耐性を追加する。`players_d` のみの sidecar でも落ちないこと。

完了条件: 実動画の再生中に、スロットを指定した hit を 3 つと落下点 1 つを打刻し、`g` で落ちた CSV が 3.2 の検証を通る。

### M6 バッチ + QC

`rallycv run <video> --stages ...` で全ステージを通す。各ヒット時刻のフレームを切り出したサムネイルグリッド(タイムスタンプと打者名を焼き込み)を `docs/qc/{video_id}_hits.png` に生成する。

完了条件: 1 コマンドで 動画 → sidecar → flags → レポートまで通り、途中ステージがキャッシュされていれば再利用されること。

### M7 キャリブレーション

3.6 のとおり、`tools/calib/calib_v1.html` と `rallycv calib`。

完了条件: 実動画 1 本以上で、calib.json → H → `docs/qc/{video_id}_calib.png` が出る。手前・奥それぞれのハーフで、キャリブレーションに使っていない交点を 2 点以上画像上で目視確認し、その再投影誤差を QC 画像に記載する。精度マップの `err_m_side0/1` を README の実行例に載せる。

### M8 選手検出・追跡

3.7 のとおり、`rallycv players`。

完了条件: 実動画 1 本以上で `players_d` を含む sidecar が出て、validate を通る。`_ids.png` を人が確認し、見つけた入れ替わりの件数 / ラリー数を README に記録する(数値目標は設けない。まず測る)。`swaps` で訂正すると `_ids.png` が直ることを確認する。

### M9 打者帰属・配球近似

3.8 のとおり、`rallycv attribute`。

完了条件: M5 で作ったゴールデン(hitter 付き)のある実動画で、hit イベントに `h`, `from`, `to`, `to_src`, `pos` が入り validate を通る。`hits_source=auto` は M3 完了後に追加検証する。

### M10 分析・レポート

3.9 のとおり、`rallycv analyze`。

完了条件: 実動画 1 本以上で flags.csv とレポートが出る。人が flags.csv の 20 件以上に `review` を記入し、`rallycv eval` がルール別の妥当率を出す。妥当率を見て閾値を見直すかどうかは人が決める(エージェントは閾値を自動調整しない)。

### M11 プレーヤー拡張: ダブルス表示(HTML を触ってよい M の一つ)

- `players_d` があれば 4 人を roster の名前とチーム色で描画する(映像上と俯瞰図の両方)。`players` のみの sidecar は従来どおり。
- flag イベントの一覧パネル: クリックで `clip[0]` へシークし、`clip` の区間をループ再生する。ルール名で絞り込める。
- 打球時刻に `from` → `to` の矢印を俯瞰図に描く(`to_src="next_hitter"` は破線)。
- 既存機能・キー割当の後方互換を壊さない。

完了条件: M10 の出力 sidecar で、flag を 3 件クリックしてそれぞれの場面がループ再生されるスクリーンショットを docs/qc/ に置く。

## 6. configs/default.yaml(初期値)

```yaml
paths:   { work: "data/work" }
ingest:  { crf: 18, hdr_policy: error, tonemap_vf: "" }
calib:   { min_pts: 6, max_cond: 1.0e+7, max_rms_px: 3.0, max_loo_rms_px: 6.0,
           sigma_px: 4.0, max_err_m: 0.5 }
players: { weights: "data/models/keypointrcnn_resnet50_fpn_coco.pth",
           target_hz: 15, amp: true, chunk_s: 60, max_gap_s: 0.5, det_thr: 0.7, kp_thr: 0.3,
           sole_ratio: 0.24, margin_side: 1.0, margin_back: 2.5,
           lambda_app: 3.0, app_sigma: [20.0, 3.0, 3.0], shorts_frac: 0.6, tmpl_s: 2.0, max_cost: 3.0, max_cost_loose: 6.0, accel_sigma: 8.0, v0_sigma: 3.0,
           meas_floor_m: 0.1, robust_k: 3.0, robust_iter: 2, net_margin_m: 1.5 }
shuttle: { weights: "data/models/TrackNet_best.pt",
           inpaint_weights: "data/models/InpaintNet_best.pt",
           conf_thr: 0.5, batch: 8 }
audio:   { band_hz: [1800, 9000], frame_ms: 5, mad_k: 4.0 }
hits:    { smooth_win: 7, angle_deg: 55, min_gap_s: 0.25, audio_snap_ms: 80 }
rallies: { min_track_s: 1.0, max_hit_gap_s: 2.0, min_hits: 2 }
attribution: { hits_source: golden, reach_ratio: 0.6 }
analysis: { max_err_m: 0.5, skip_first_shots: 2, form_tol: 1.5,
            feed_m: 1.0, overlap_m: 1.2, gap_m: 3.0, caught_m: 3.0, deep_m: 4.0,
            clip_pre_s: 2.0, clip_post_s: 2.0 }
```

閾値・窓幅の類をコードに直書きしない。すべてここに置き、config_hash の対象にする。`analysis` の値はペアが決める仮説の初期値であり、変更履歴は git で残す。

## 7. 禁止事項

スキーマの黙示変更 / data 配下のコミット(sources.csv と golden/*.csv を除く) / 重みの自動ダウンロード / GPL・AGPL 依存の追加 / LLM API の呼び出し / モック実装による完了条件の偽装 / M5・M11 以外でのプレーヤー変更 / M7 以外での calib_v1.html 変更 / 分析閾値の自動調整 / スコープ外機能の先行実装。完了条件を満たせない場合は、理由と試行内容を TODO.md に書いて停止する。

## 8. 実データについて

実動画・calib.json・roster.yaml・ゴールデン CSV はユーザーが `data/raw/` と `data/golden/` に置く。存在しない場合、合成データで代用して完了扱いにせず、TODO.md に「ユーザー待ち」と記録して停止する。

## 9. 撮影ガイド(非規範。README に転記する)

精度の大部分は撮影条件で決まる。

- 三脚で固定する。試合中に触らない。動いた場合はその時刻以降を別のキャリブレーションにする(v1 では動画を分割して扱う)。
- 推奨: エンドライン中央の後方、高さ 2 m 以上(ギャラリーや観覧席が使えるなら最適)。低い位置しか使えない場合は、`focus_team` の側の後方に置く(精度が落ちる奥側のハーフを相手側に回すため)。
- 4 本のコーナーと両ネットポストの根元が画面に入ること。奥側ハーフの交点が 2 点以上見えること。
- レンズは 1x(超広角 0.5x は周辺の歪みが残りやすい)。HDR 撮影はオフ。1080p・60 fps(検出器は内部で短辺約 800 px に縮小するため 4K の利点は小さく、ファイルサイズと転送時間が増えるだけになる)。
- エンド交代のたびに、roster.yaml に再シードを追加する。
