"""rallycv コマンドの entrypoint。"""

from __future__ import annotations

import logging
from pathlib import Path

import click

from . import __version__, cache

log = logging.getLogger("rallycv")

# 未実装ステージ -> 担当マイルストーン(SPEC 5 章)。実装したら該当コマンドを置き換える。
_PENDING = {
    "shuttle": "M2", "hits": "M3", "rallies": "M3",
    "attribute": "M9", "analyze": "M10", "export": "M6", "eval": "M4", "run": "M6",
}


def _setup_logging(verbose: int) -> None:
    level = logging.DEBUG if verbose > 0 else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__)
@click.option("--config", "config_path", type=click.Path(dir_okay=False, path_type=Path),
              default=None, help="設定 YAML(既定: configs/default.yaml)")
@click.option("-v", "--verbose", count=True, help="詳細ログ")
@click.pass_context
def main(ctx: click.Context, config_path: Path | None, verbose: int) -> None:
    """バドミントン試合分析パイプライン(SPEC.md v1)。"""
    _setup_logging(verbose)
    try:
        ctx.obj = cache.load_config(config_path)
    except cache.ConfigError as e:
        raise click.ClickException(str(e)) from e


@main.command()
@click.argument("videos", nargs=-1, required=True,
                type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--force", is_flag=True, help="キャッシュを無視して再計算")
@click.pass_obj
def ingest(cfg: dict, videos: tuple[Path, ...], force: bool) -> None:
    """L0 取込: ハッシュ → 回転・HDR 判定 → CFR 化 → メタ抽出 → work 配置。"""
    from .ingest import IngestError, run

    failed = 0
    for v in videos:
        try:
            m = run(v, cfg, force=force)
            click.echo(f"{m.video_id}\t{m.video_hash}\t{m.W}x{m.H}\t{m.fps}fps\t{m.F}f\t{m.dur:.2f}s")
        except IngestError as e:
            failed += 1
            click.echo(f"[停止] {v}\n{e}", err=True)
    if failed:
        raise SystemExit(1)


@main.command()
@click.argument("video", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--points", "points", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None,
              help="calib.json(既定: data/raw/{video_id}.calib.json)")
@click.option("--force", is_flag=True, help="キャッシュを無視して再計算")
@click.pass_obj
def calib(cfg: dict, video: Path, points: Path | None, force: bool) -> None:
    """M7 キャリブレーション: calib.json → H・精度マップ・QC 画像。"""
    from .calib import CalibError, run
    from .ingest import IngestError

    try:
        r = run(video, cfg, force=force, calib_json=points)
    except (CalibError, IngestError) as e:
        raise click.ClickException(str(e)) from e
    m = r.meta()
    click.echo(f"rms {m['rms_px']} px / loo {m['loo_rms_px']} px / err_m side0 {m['err_m_side0']} m, "
               f"side1 {m['err_m_side1']} m / low_precision {m['low_precision']}")


@main.command()
@click.argument("video", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--roster", "roster_path", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              default=None, help="roster.yaml(既定: data/raw/{video_id}.roster.yaml)")
@click.option("--force", is_flag=True, help="キャッシュを無視して再計算(検出チャンクは再利用)")
@click.option("--detect-only", is_flag=True, help="検出と外観特徴だけを実行する(calib・roster 不要)")
@click.pass_obj
def players(cfg: dict, video: Path, roster_path: Path | None, force: bool, detect_only: bool) -> None:
    """M8 選手の検出・追跡: players.npz と俯瞰アニメーション QC。"""
    from .calib import CalibError
    from .ingest import IngestError
    from .players import PlayersError, run, run_detect_only
    from .roster import RosterError

    try:
        out = run_detect_only(video, cfg) if detect_only else run(video, cfg, force=force, roster_path=roster_path)
    except (CalibError, IngestError, PlayersError, RosterError) as e:
        raise click.ClickException(str(e)) from e
    click.echo(str(out))


def _pending(name: str, milestone: str) -> None:
    @main.command(name=name, help=f"未実装({milestone})。", context_settings={"ignore_unknown_options": True})
    @click.argument("args", nargs=-1, type=click.UNPROCESSED)
    def _cmd(args: tuple[str, ...]) -> None:
        raise click.ClickException(f"`{name}` は {milestone} で実装予定です(SPEC 5 章)。")


for _n, _m in _PENDING.items():
    _pending(_n, _m)


if __name__ == "__main__":
    main()
