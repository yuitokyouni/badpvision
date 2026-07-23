# SPEC.md — バドミントン試合分析パイプライン v0 (rallycv)

## 0. このドキュメントの扱い

- 本ファイルが単一の真実源。スキーマ・契約の変更は、実装より先にここを更新する。
- 仕様に無い判断が必要になったら、実装を止めて TODO.md に質問を書き、停止する。仕様を発明しない。
- 各マイルストーン(M)は完了条件を満たしてから次へ進む。完了条件をモックやスタブで形式的に満たすことは違反。

## 1. 目的とスコープ

入力: バドミントンシングルスの後方高所アングル動画(mp4)。
出力: `tools/player/rally_player_v1.html` が読み込める sidecar JSON と、層別の QC レポート。

v0 のスコープ: L0 取込(CFR 正規化) → シャトル 2D 推論(TrackNetV3) → ヒット検出(軌道+音声融合) → ラリー分割 → sidecar 出力 → 評価ハーネス。

スコープ外(実装禁止): モデルの学習・微調整、3D 復元、球種分類の学習、ダブルス対応、任意アングル対応、Web フレームワーク導入、クラウド連携。

## 2. リポジトリ構成(この通りに作る)

```
repo/
  SPEC.md
  TODO.md                    # エージェントの質問・未決事項・停止理由
  README.md                  # 実行方法とevalの読み方のみ。宣伝文不要
  pyproject.toml             # uv 管理, Python 3.11
  configs/default.yaml       # 全閾値・パラメータ(6章)
  src/rallycv/
    __init__.py
    ingest.py                # L0
    shuttle.py               # TrackNetV3 ラッパ(推論のみ)
    audio.py                 # 音声オンセット(補助センサー)
    hits.py                  # ヒット検出(融合)
    rallies.py               # ラリー分割
    sidecar.py               # スキーマ定義・入出力・validate
    eval.py                  # 層別メトリクス
    cache.py                 # content-hash キャッシュ
    cli.py                   # entrypoint (rallycv コマンド)
  tools/player/rally_player_v1.html   # 既存。M5 以外で変更禁止
  third_party/               # 予約のみ。TrackNetV3 コードは同梱しない(§4)
  external/                  # gitignored。TrackNetV3 を git clone してパス参照
  data/                      # 原則 gitignore。例外: raw/sources.csv, golden/*.csv
    raw/  models/  work/  golden/  out/
  docs/qc/
  tests/
    fixtures/                # 合成クリップのみ(§8)。実データは置かない
```


## 3. 不変契約

### 3.1 sidecar スキーマ v0.2

プレーヤー実装と一致済み。フィールド追加は後方互換なら可(プレーヤーは未知フィールドを無視する)。削除・意味変更は不可。

```jsonc
{
  "meta": {
    "schema": "0.2",
    "fps": 30,               // トラックのフレームレート(=CFR化後の動画fps)
    "dur": 612.4,            // 秒
    "video_hash": "a1b2c3d4e5f6",   // 3.3 の定義
    "H_court": [/* 3x3 を行優先で9要素, 省略可 */]
  },
  "events": [
    { "t": 3.42, "p": 0, "s": "smash",
      "from": [4.1, 2.9], "to": [1.2, 10.8], "f": 0.45 },
    { "t": 3.87, "type": "end", "rally": 0, "winner": 0,
      "outcome": "WIN", "shots": 5 }
  ],
  "tracks": {
    "F": 18372,              // フレーム数
    "players":    [/* f32, F*4: x0,y0,x1,y1 コート座標(m) */],
    "shuttle":    [/* f32, F*4: x,y,z,vis コート座標(m)。F*3(x,y,vis)も可 */],
    "shuttle_px": [/* f32, F*3: u,v,conf 画像ピクセル(動画ネイティブ解像度) */]
  }
}
```

v0 パイプラインが必ず出力するもの: `meta`(H_court なし可)、`events`(hit は `t` 必須、`p` 省略可、`s` は "unknown" 可、`from/to/f` 省略可)、`tracks.shuttle_px`。`players` とコート座標系の `shuttle` は v0 では省略してよい。

座標系の定義: コート座標はメートル。原点=手前(下側プレーヤー)から見て左のコーナー。x∈[0, 6.10](幅)、y∈[0, 13.40](長さ)、ネットは y=6.70。p=0 が手前(y<6.70 側)。画像ピクセルは正規化後動画のネイティブ解像度(L0 は解像度を変更しない)。

events の hit フィールド一覧(任意含む): `t`(秒), `p`(0|1), `s`(球種キー: 3.2 参照), `from`,`to`(コート座標), `f`(飛翔秒), `wp`,`n`,`alt`(分析層用、v0 では出さない)。end: `t`,`type:"end"`,`rally`,`winner`(0|1|null),`outcome`("WIN"|"OUT"|"NET"|""),`shots`。

`sidecar.validate(obj)` を実装し、全出力はこれを通してから書き出す(型・範囲・単調増加 t・F と配列長の整合)。

### 3.2 ゴールデン CSV

`data/golden/{video_id}.csv`、ヘッダ付き:

```
video_id,rally,shot,t_hit,player,stroke,outcome
```

`t_hit` は秒(小数 2 桁)、`player`∈{0,1}(0=手前)、`stroke`∈{sv_s, sv_l, clear, drop, smash, net, lift, drive, push, block, unknown}、`outcome` はラリー最終打の行のみ {WIN, OUT, NET}、それ以外は空。人手作成物なので eval 側で読み込み時に検証し、不正行は行番号付きで報告して停止する。

### 3.3 キャッシュと来歴

- 全ステージ出力は `data/work/{video_hash}/{stage}/{config_hash}/` に置く。
- `video_hash` = 動画ファイル内容の sha256 先頭 12 桁。`config_hash` = そのステージに影響する設定(configs から抽出した dict)の正規化 JSON の sha256 先頭 8 桁。
- 各出力ディレクトリに `manifest.json`: 入力ハッシュ、`git describe --always --dirty`、使用設定、生成時刻、依存ステージの config_hash。
- 同一 (video_hash, stage, config_hash) が存在すれば再計算しない。`--force` で上書き。

### 3.4 動画正規化(L0)

- CFR 化: `ffmpeg -i in -vf fps=<fps> -c:v libx264 -crf 18 -preset fast -c:a copy out.mp4`。fps は元動画の公称値を丸めた 30 または 60(メタデータから判定)。解像度は変更しない。
- 以降の全ステージは CFR 前提。フレーム↔時刻の変換は `t = frame / fps` に固定し、これ以外の換算を書かない。

## 4. 技術制約

- Python 3.11、uv 管理。依存は pyproject 記載のもののみ: numpy, scipy, opencv-python-headless, torch, torchvision, pandas, pyarrow, pytest, click。ffmpeg は subprocess 呼び出し(システム依存として README に明記)。
- ライセンス: GPL/AGPL 依存の追加禁止(Ultralytics 系を含む)。TrackNetV3 は本リポジトリへ同梱・再配布しない。`git clone` で `external/TrackNetV3`(gitignored) またはリポジトリ外パスへ取得し、`configs/default.yaml` の `shuttle.repo` でパス参照する。upstream URL と取得コミット SHA を README に記録する。GitHub API 上 license が null / 不明、または商用利用と両立しない場合も同梱は行わず、この外部参照方式に限定する(取得・参照できない場合は TODO.md に書いて停止)。
- モデル重みの自動ダウンロード禁止。パスは `configs/default.yaml` の `shuttle.weights` で受け、無ければ明確なエラーメッセージで停止。
- GPU は任意。CUDA が無ければ CPU で動くこと(遅くてよい)。デバイスは自動選択し、ログに出す。
- notebook 禁止。すべて src + tests。print デバッグを残さない。

## 5. マイルストーン

### M0 スキャフォールド

2 章の構成どおりの雛形。`cache.py`、`sidecar.py`(スキーマ定数と validate)、CLI の骨格(`rallycv --help` で全サブコマンドが見える)。validate の単体テストを含め pytest が空でなく通る。

完了条件: `uv run pytest -q` が緑 / `uv run rallycv --help` が ingest, shuttle, hits, rallies, export, eval, run を列挙する。

### M1 L0 取込

`rallycv ingest <video>`: ハッシュ計算 → CFR 化 → メタ抽出(fps, W, H, dur)→ work 配置 → manifest 書き出し。

完了条件: `data/raw/` のサンプル動画(ユーザーが配置する。無ければ TODO.md に記録して停止)で 2 回実行し、2 回目がキャッシュヒットでスキップされること。

### M2 シャトル推論

`rallycv shuttle <video>`: `shuttle.repo` 上の TrackNetV3(外部 clone)と学習済み重みで推論し、フレームごとの (u, v, conf) を parquet(work 内)と sidecar 断片(`data/out/{video_id}.sidecar.json` の tracks.shuttle_px + meta)に書く。前処理・後処理は TrackNetV3 リポジトリの実装に準拠。入力解像度への座標復元を必ず検証する(リサイズ係数の掛け戻し)。`third_party/` へのベンダーは禁止。

完了条件: 出力 sidecar をプレーヤーに動画と一緒に読み込ませ、シャトル軌跡が映像上のシャトルに目視で重なるスクリーンショットを docs/qc/ に置く。反復中は §8 の短尺クリップを用い、目視 QC もクリップでよい。

### M3 ヒット検出 + ラリー分割

- `audio.py`: ffmpeg で 22.05kHz mono wav 抽出 → 1.8–9kHz バンドパス → 5ms フレーム RMS → 正の差分 → 中央値+k·MAD の適応閾値でオンセット。単独では信用しない(会話検証済み: 体育館では過剰検出する)。
- `hits.py`: shuttle_px 系列を平滑化(Savitzky–Golay 等)→ 速度ベクトル → 方向反転・角度変化 > θ の極値を候補化 → conf 低区間は候補禁止 → 候補±`audio_snap_ms`(既定 80ms)内に音声オンセットがあれば時刻をそちらへスナップ。音声のみのイベントは採用しない。
- `rallies.py`: conf > τ が連続する区間+ヒット密度でラリー区間化し、end イベント(outcome は空文字で可、winner は null)を生成。
- events(hit: t, s="unknown")として sidecar に統合。

完了条件: `rallycv eval` (M4 と並行実装可)がゴールデンのある動画でヒット F1(±2 フレーム)を出力すること。数値目標は設けない。まず測る。

### M4 評価ハーネス

`rallycv eval <video>`: `data/golden/{video_id}.csv` と突合し、(a) ヒット検出 Precision / Recall / F1(±2 フレーム許容、貪欲最近傍 1 対 1 マッチング)、(b) ラリー分割 IoU(ゴールデン側のラリー区間は [そのラリーの最初の t_hit, 最後の t_hit] と操作的に定義)、(c) 球種 macro-F1 の枠(v0 は全予測 "unknown" なので N/A 表示)を、標準出力の表と `docs/qc/{video_id}.html` に出す。

完了条件: ゴールデンのある 2 本以上で表が出る。README に数値の読み方を 1 段落(F1 の定義と±2f 窓の意味を含む)。

### M5 プレーヤー拡張(HTML を触ってよい唯一の M)

`rally_player_v1.html` にアノテモードを追加する。

- `a`: 現在時刻に hit を追加(打者は直前に `z`/`x` で 0/1 を選択、既定は交互)
- 数字キーで直近 hit の球種: `1`sv_s `2`sv_l `3`clear `4`drop `5`smash `6`net `7`lift `8`drive `9`push `0`block
- `d`: 直近 hit を削除 / `e`: 現在ラリーの end を打刻し、再押下で WIN→OUT→NET をトグル
- `g`: 3.2 形式のゴールデン CSV をダウンロード
- 既存機能・キー割当・スキーマの後方互換を壊さない。ブラウザ永続化 API(localStorage 等)は使用禁止。
- 既知の脆弱点の修正を含める: tracks.players が無く tracks.shuttle(コート座標系)だけがある sidecar で `sample()` が null 参照で落ちる。null 耐性を追加する。

完了条件: デモ再生中に hit を 3 つ打刻し、`g` で落ちた CSV が 3.2 の検証を通る。

### M6 バッチ + QC

`rallycv run <video> --stages ingest,shuttle,hits,rallies,export`。QC として、検出した各ヒット時刻のフレームを切り出したサムネイルグリッド(タイムスタンプ焼き込み)を `docs/qc/{video_id}_hits.png` に生成。

完了条件: 1 コマンドで 動画 → sidecar → QC まで通り、途中ステージがキャッシュされていれば再利用されること。

## 6. configs/default.yaml(初期値)

```yaml
ingest:  { crf: 18 }
shuttle: { weights: "data/models/TrackNet_best.pt",
           inpaint_weights: "data/models/InpaintNet_best.pt",
           repo: "external/TrackNetV3",
           conf_thr: 0.5, batch: 8 }
audio:   { band_hz: [1800, 9000], frame_ms: 5, mad_k: 4.0 }
hits:    { smooth_win: 7, angle_deg: 55, min_gap_s: 0.25, audio_snap_ms: 80 }
rallies: { min_track_s: 1.0, max_hit_gap_s: 2.0, min_hits: 2 }
```

閾値・窓幅の類をコードに直書きしない。すべてここに置き、config_hash の対象にする。

## 7. 禁止事項

スキーマの黙示変更 / data 配下のコミット / 重みの自動ダウンロード / GPL・AGPL 依存の追加 / モック実装による完了条件の偽装 / M5 以外でのプレーヤー変更 / スコープ外機能の先行実装。完了条件を満たせない場合は、理由と試行内容を TODO.md に書いて停止する。

## 8. 実データと実行環境

- エージェント作業はユーザーのマシン上のローカル作業コピーで実行することを前提とする。
  Cloud/リモートのエージェント環境は git clone ベースであり、gitignore された
  data/ 配下(動画・モデル重み)が存在しない。実データを完了条件に含む M1, M2, M3,
  M4, M6 をリモート環境で「データが無い」「代替データで通した」扱いにしてはならない。
- data/ 配下はエディタのインデックス対象外だが、ローカルのファイルシステム上には
  実在する。存在確認・操作はすべてターミナルコマンドで行う。動画・重みを read_file
  等でコンテキストに読み込もうとしない(バイナリが「読めない」ことは異常ではない)。
- 実動画・golden CSV・モデル重みの配置はユーザーの責務。エージェントは外部取得を
  提案・実行せず、欠けていれば TODO.md に「ユーザー待ち」と記録して停止する。
- 自動テスト用に ffmpeg の testsrc で生成した2秒程度の合成クリップを tests/fixtures/
  に置いてよい(ユーザーデータではないためコミット可)。合成クリップは「コードが動く」
  確認にのみ使い、完了条件の実データ検証を代替しない。
- M2/M3 の反復検証はフル試合動画ではなく、ユーザーが切った短尺クリップ
  (例: `data/raw/{id}_clip90.mp4`、約90秒)で行う。本番実行のみフル動画。
  クリップは `data/raw/sources.csv` に行を追加し、notes に
  `clip, 派生元{元video_id}` と書いて来歴を残す。
