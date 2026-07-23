# TODO.md — 未決事項・停止理由

## Cloud Agent 作業の終了(このブランチ)

- 実行環境の前提を SPEC §8 に明文化済み。以後の M1–M4/M6(実データ依存)は
  **ローカル Agent** で継続する。Cloud Agent は実データの外部取得・代替完了をしない。
- ローカル手順:
  1. `git fetch && git checkout cursor/m0-scaffold-30d5` (または PR を merge)
  2. `data/raw/` に実 mp4 があることをターミナルで確認
  3. M2/M3 用に 90 秒クリップを切る例:
     `ffmpeg -ss 60 -t 90 -i data/raw/iSq7IzRu928.mp4 -c copy data/raw/iSq7IzRu928_clip90.mp4`
  4. `sources.csv` にクリップ行を追加(notes: `clip, 派生元iSq7IzRu928`)
  5. 同じプロンプトでローカル Agent に M1 完了条件から再開

## 方針更新(済)

- TrackNetV3: `third_party/` 同梱禁止。`external/` clone + `shuttle.repo` 参照。
- data/: 原則 gitignore。例外は `raw/sources.csv` と `golden/*.csv`。
- 合成 testsrc クリップは `tests/fixtures/` のみ(完了条件の代替禁止)。
