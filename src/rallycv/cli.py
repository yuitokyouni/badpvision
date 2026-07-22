"""CLI entrypoint: ``rallycv`` command."""

from __future__ import annotations

from pathlib import Path

import click


@click.group()
@click.version_option(package_name="rallycv")
def main() -> None:
    """Badminton rally analysis pipeline (rallycv)."""


@main.command()
@click.argument("video", type=click.Path(exists=True, path_type=Path))
@click.option("--force", is_flag=True, help="Overwrite cached stage outputs.")
def ingest(video: Path, force: bool) -> None:
    """L0: CFR-normalize video and write work cache."""
    import logging

    from rallycv import ingest as ingest_mod

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ingest_mod.run(video, force=force)


@main.command()
@click.argument("video", type=click.Path(exists=True, path_type=Path))
@click.option("--force", is_flag=True, help="Overwrite cached stage outputs.")
def shuttle(video: Path, force: bool) -> None:
    """TrackNetV3 shuttle inference → parquet + sidecar fragment."""
    from rallycv import shuttle as shuttle_mod

    shuttle_mod.run(video, force=force)


@main.command()
@click.argument("video", type=click.Path(exists=True, path_type=Path))
@click.option("--force", is_flag=True, help="Overwrite cached stage outputs.")
def hits(video: Path, force: bool) -> None:
    """Hit detection (trajectory + audio fusion)."""
    from rallycv import hits as hits_mod

    hits_mod.run(video, force=force)


@main.command()
@click.argument("video", type=click.Path(exists=True, path_type=Path))
@click.option("--force", is_flag=True, help="Overwrite cached stage outputs.")
def rallies(video: Path, force: bool) -> None:
    """Rally segmentation and end events."""
    from rallycv import rallies as rallies_mod

    rallies_mod.run(video, force=force)


@main.command("export")
@click.argument("video", type=click.Path(exists=True, path_type=Path))
@click.option("--force", is_flag=True, help="Overwrite existing sidecar.")
def export_cmd(video: Path, force: bool) -> None:
    """Merge stage outputs into a full sidecar JSON."""
    raise NotImplementedError("export is implemented in M3/M6")


@main.command("eval")
@click.argument("video", type=click.Path(exists=True, path_type=Path))
def eval_cmd(video: Path) -> None:
    """Evaluate against data/golden/{video_id}.csv."""
    from rallycv import eval as eval_mod

    eval_mod.run(video)


@main.command()
@click.argument("video", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--stages",
    default="ingest,shuttle,hits,rallies,export",
    show_default=True,
    help="Comma-separated stage list.",
)
@click.option("--force", is_flag=True, help="Overwrite cached stage outputs.")
def run(video: Path, stages: str, force: bool) -> None:
    """Run a pipeline of stages (M6)."""
    raise NotImplementedError("run is implemented in M6")


if __name__ == "__main__":
    main()
