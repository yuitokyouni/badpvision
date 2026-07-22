# TODO.md — 未決事項・停止理由

## 方針更新(済): TrackNetV3 は同梱しない

- SPEC §2 / §4 / §6 を更新済み: `third_party/` へベンダーせず、`git clone` → `external/TrackNetV3`(gitignored) またはリポジトリ外パスを `shuttle.repo` で参照する。
- 補足: 公式 upstream `qaz812345/TrackNetV3` は現時点の GitHub API では `license: MIT` と出るが、同梱・再配布を避ける外部参照方式を採用する(ユーザー指示)。

## 停止: M1 完了条件 — 実 mp4 未配置

- `data/raw/sources.csv` は取得済み(main からマージ)。エントリ:
  - `iSq7IzRu928` → `https://youtu.be/iSq7IzRu928`
- しかし `data/raw/*.mp4` はまだ無い。SPEC §8 は実動画を `data/raw/` に置く前提。
- **次のアクション候補**(どれか指示ください):
  1. エージェントが `sources.csv` の URL から yt-dlp 等で `data/raw/iSq7IzRu928.mp4` を取得して M1 検証を続行する
  2. ユーザーが手元の mp4 を別経路(添付 / 直置き URL)で渡す
- 合成データでの完了扱いは禁止のまま。
