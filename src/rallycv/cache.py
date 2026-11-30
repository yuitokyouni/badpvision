"""content-hash キャッシュと来歴(SPEC 3.3)。

出力先: {paths.work}/{video_hash}/{stage}/{config_hash}/
- video_hash  = 動画ファイル内容の sha256 先頭 12 桁
- config_hash = ステージに影響する設定 dict の正規化 JSON の sha256 先頭 8 桁
- manifest.json に入力ハッシュ(人手入力ファイル含む)、git describe、設定、生成時刻、依存ステージの config_hash を記録する。
- 同一 (video_hash, stage, config_hash) が存在し、記録済みの入力・依存が現在と一致すれば再計算しない。
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"
MANIFEST = "manifest.json"
PENDING = "pending.json"
_CHUNK = 1 << 22


class ConfigError(RuntimeError):
    pass


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else DEFAULT_CONFIG
    if not p.is_file():
        raise ConfigError(f"設定ファイルがありません: {p}")
    with p.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ConfigError(f"設定ファイルの形式が不正です: {p}")
    return cfg


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def config_hash(section: Any) -> str:
    return hashlib.sha256(canonical_json(section).encode("utf-8")).hexdigest()[:8]


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            b = f.read(_CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def video_hash(path: str | Path) -> str:
    return file_sha256(path)[:12]


def git_describe() -> str:
    try:
        out = subprocess.run(
            ["git", "describe", "--always", "--dirty"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def work_root(cfg: dict[str, Any]) -> Path:
    p = Path(cfg.get("paths", {}).get("work", "data/work"))
    return p if p.is_absolute() else Path.cwd() / p


@dataclass
class Stage:
    """1 ステージ分のキャッシュディレクトリ。"""

    root: Path
    vhash: str
    stage: str
    config: dict[str, Any]
    inputs: dict[str, str] = field(default_factory=dict)  # 名前 -> 内容ハッシュ
    deps: dict[str, str] = field(default_factory=dict)    # 依存ステージ名 -> config_hash

    @property
    def chash(self) -> str:
        return config_hash(self.config)

    @property
    def dir(self) -> Path:
        return self.root / self.vhash / self.stage / self.chash

    def manifest(self) -> dict[str, Any] | None:
        p = self.dir / MANIFEST
        if not p.is_file():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None

    def is_fresh(self) -> bool:
        m = self.manifest()
        if m is None:
            return False
        return m.get("inputs") == self.inputs and m.get("deps") == self.deps

    def prepare(self, force: bool = False) -> bool:
        """再計算が必要なら作業ディレクトリを用意して True を返す。キャッシュヒットなら False。

        manifest は完了時にのみ書くため、manifest の無いディレクトリは未完了として扱う。
        ただしチャンク単位の再開(SPEC 3.7)のため、未完了ディレクトリの中身は消さない。
        """
        if not force and self.is_fresh():
            log.info("cache hit: %s/%s/%s", self.vhash, self.stage, self.chash)
            return False
        key = {"inputs": self.inputs, "deps": self.deps}
        pend = self.dir / PENDING
        stale_partial = pend.is_file() and json.loads(pend.read_text(encoding="utf-8")) != key
        if self.dir.exists() and (force or self.manifest() is not None or stale_partial):
            # 強制再計算、入力・依存が変わった完了済み出力、別入力で途中まで進んだ出力は作り直す
            shutil.rmtree(self.dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        pend.write_text(canonical_json(key), encoding="utf-8")
        return True

    def commit(self, extra: dict[str, Any] | None = None) -> Path:
        m = {
            "stage": self.stage,
            "video_hash": self.vhash,
            "config_hash": self.chash,
            "config": self.config,
            "inputs": self.inputs,
            "deps": self.deps,
            "git": git_describe(),
            "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        }
        if extra:
            m["extra"] = extra
        p = self.dir / MANIFEST
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(p)
        (self.dir / PENDING).unlink(missing_ok=True)
        return p


def find_completed(root: Path, vhash: str, stage: str) -> list[Path]:
    """指定ステージの完了済み出力ディレクトリ(新しい順)。"""
    base = root / vhash / stage
    if not base.is_dir():
        return []
    dirs = [d for d in base.iterdir() if (d / MANIFEST).is_file()]
    return sorted(dirs, key=lambda d: (d / MANIFEST).stat().st_mtime, reverse=True)
