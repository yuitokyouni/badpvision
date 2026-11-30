# rallycv

バドミントン(ダブルス/シングルス)の固定カメラ映像から、ペアで議論する材料になる場面を定量指標付きで抽出するパイプライン。仕様は [SPEC.md](SPEC.md)、未決事項と停止理由は [TODO.md](TODO.md)。

## セットアップ

前提: [uv](https://docs.astral.sh/uv/)、ffmpeg / ffprobe(システム依存。libx264 と、HDR をトーンマップする場合は zscale を有効にしたビルド)。

```bash
uv sync
```

```bash
uv run pytest -q
```

```bash
uv run rallycv --help
```

設定は `configs/default.yaml`。別の設定を使うときは `uv run rallycv --config my.yaml <command> ...`。キャッシュ(`data/work`)の場所は `paths.work` で変えられる。

## 実行方法

### L0 取込(M1)

```bash
uv run rallycv ingest data/raw/<video>.MOV
```

- 出力: `{paths.work}/{video_hash}/ingest/{config_hash}/` に CFR 化した `video.mp4`、`meta.json`(fps, W, H, dur, F, color_transfer, 元動画の回転・公称 fps など)、`manifest.json`。
- 同じ動画・同じ設定で 2 回目を実行すると `cache hit` をログに出してスキップする。`--force` で再計算する。
- fps は元動画の公称値を 30 または 60 に丸める(29.97 → 30、59.94 → 60)。以降の全ステージで `t = frame / fps`。
- `video_id` はファイル名の拡張子を除いた部分(Unicode NFC に正規化。macOS 由来の NFD 名でも同じ ID になる)。

**HDR 動画**(iPhone の既定設定は HDR = HLG)は既定で停止する。SDR で撮り直すか書き出し直すか、設定で次のようにトーンマップを指定する。実動画(iPhone, HLG + Dolby Vision 8.4)で動作を確認した filter 文字列:

```yaml
ingest:
  crf: 18
  hdr_policy: tonemap
  tonemap_vf: "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p"
```

末尾の `format=yuv420p` は必須。これが無いと 10bit の H.264 が出力され、Chrome などのブラウザ(プレーヤー)で再生できない。

### Colab 等のリモート GPU

ノートブックにはロジックを書かず、次のコマンドを呼ぶだけにする(ノートブックはリポジトリに置かない)。`data/work` は Google Drive 等の永続ストレージに置き、`paths.work` で指す。

```bash
git clone <this repo> && cd badpvision
```

```bash
uv sync
```

```bash
uv run rallycv --config /content/drive/MyDrive/rallycv.yaml ingest /content/drive/MyDrive/raw/<video>.MOV
```

## 近似と既知のバイアス

- コートのライン寸法は本来ラインの外縁で定義されるが(幅 40 mm)、v1 はライン中心線で近似する。
- 交点名は `x{X}_y{Y}` で、数値は末尾の 0 を落として書く(例 `x0_y0`, `x0.46_y0.76`, `x6.1_y13.4`)。ネットポスト根元は `post_L`, `post_R`。

## 撮影ガイド(SPEC 9 章の転記)

精度の大部分は撮影条件で決まる。

- 三脚で固定する。試合中に触らない。動いた場合はその時刻以降を別のキャリブレーションにする(v1 では動画を分割して扱う)。
- 推奨: エンドライン中央の後方、高さ 2 m 以上(ギャラリーや観覧席が使えるなら最適)。低い位置しか使えない場合は、`focus_team` の側の後方に置く(精度が落ちる奥側のハーフを相手側に回すため)。
- 4 本のコーナーと両ネットポストの根元が画面に入ること。奥側ハーフの交点が 2 点以上見えること。
- レンズは 1x(超広角 0.5x は周辺の歪みが残りやすい)。HDR 撮影はオフ。1080p・60 fps(検出器は内部で短辺約 800 px に縮小するため 4K の利点は小さく、ファイルサイズと転送時間が増えるだけになる)。
- エンド交代のたびに、roster.yaml に再シードを追加する。
