# rallycv

バドミントン試合分析パイプライン v0。仕様は `SPEC.md` を参照。

## 前提

- Python 3.11（`uv` 管理）
- システムに `ffmpeg` が必要（subprocess 呼び出し）

## セットアップ

```bash
uv sync
```

## 実行

```bash
uv run rallycv --help
uv run rallycv ingest <video>
uv run rallycv shuttle <video>
uv run rallycv hits <video>
uv run rallycv rallies <video>
uv run rallycv export <video>
uv run rallycv eval <video>
uv run rallycv run <video> --stages ingest,shuttle,hits,rallies,export
```

入力動画は `data/raw/`、ゴールデン CSV は `data/golden/`、出力は `data/out/` と `docs/qc/`。

## 評価（eval）の読み方

`rallycv eval` はゴールデン CSV と検出結果を突合する。ヒット F1 は ±2 フレーム許容で貪欲最近傍の 1 対 1 マッチングにより Precision / Recall / F1 を算出する（予測と正解の時刻差が `2/fps` 秒以内なら一致）。ラリー IoU はゴールデン側ラリー区間を「そのラリーの最初の t_hit から最後の t_hit」と操作的に定義して測る。球種 macro-F1 は v0 では予測がすべて `unknown` のため N/A。
