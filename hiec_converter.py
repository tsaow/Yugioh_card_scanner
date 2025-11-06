#!/usr/bin/env python3
"""
Convert all .heic/.HEIC photos in a folder to JPEG (default) or PNG.

On macOS, this prefers the built-in `sips` tool (no extra installs). If `sips`
is unavailable, it will try Pillow + pillow-heif if installed. You can choose
the output format and destination directory.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Tuple


def find_heic_files(source_dir: Path) -> List[Path]:
    return sorted([p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() == ".heic"])


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def build_output_path(input_path: Path, output_dir: Path, output_format: str) -> Path:
    ext = ".jpg" if output_format == "jpeg" else ".png"
    return (output_dir / input_path.stem).with_suffix(ext)


def convert_with_sips(
    inputs: Iterable[Path],
    output_dir: Path,
    output_format: str,
    jpeg_quality: int,
    overwrite: bool,
    dry_run: bool,
) -> Tuple[int, int, int]:
    processed = 0
    skipped = 0
    failed = 0

    for src in inputs:
        dst = build_output_path(src, output_dir, output_format)

        if dst.exists() and not overwrite:
            print(f"[skip] {dst} exists (use --overwrite to replace)")
            skipped += 1
            continue

        if dry_run:
            print(f"[dry-run] sips -> {src} => {dst}")
            processed += 1
            continue

        try:
            if output_format == "jpeg":
                # sips quality is 0-100
                cmd = [
                    "sips",
                    "-s",
                    "format",
                    "jpeg",
                    "-s",
                    "formatOptions",
                    str(jpeg_quality),
                    str(src),
                    "--out",
                    str(dst),
                ]
            else:
                cmd = [
                    "sips",
                    "-s",
                    "format",
                    "png",
                    str(src),
                    "--out",
                    str(dst),
                ]

            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            print(f"[ok] {src.name} -> {dst.name}")
            processed += 1
        except subprocess.CalledProcessError as exc:
            print(f"[fail] {src} -> {dst} | sips error: {exc}")
            failed += 1

    return processed, skipped, failed


def convert_with_pillow(
    inputs: Iterable[Path],
    output_dir: Path,
    output_format: str,
    jpeg_quality: int,
    overwrite: bool,
    dry_run: bool,
) -> Tuple[int, int, int]:
    try:
        from PIL import Image  # type: ignore
        import pillow_heif  # type: ignore

        pillow_heif.register_heif_opener()
    except Exception as exc:  # noqa: BLE001 - show precise guidance to user
        print(
            "[error] Pillow + pillow-heif are required when `sips` is unavailable.\n"
            "Install with: pip install pillow pillow-heif\n"
            f"Details: {exc}"
        )
        return 0, 0, len(list(inputs))

    processed = 0
    skipped = 0
    failed = 0

    for src in inputs:
        dst = build_output_path(src, output_dir, output_format)

        if dst.exists() and not overwrite:
            print(f"[skip] {dst} exists (use --overwrite to replace)")
            skipped += 1
            continue

        if dry_run:
            print(f"[dry-run] pillow-heif -> {src} => {dst}")
            processed += 1
            continue

        try:
            with Image.open(src) as im:  # type: ignore
                if output_format == "jpeg":
                    if im.mode in {"RGBA", "P"}:
                        im = im.convert("RGB")
                    im.save(dst, format="JPEG", quality=jpeg_quality, optimize=True)
                else:
                    # PNG ignores JPEG quality
                    if im.mode == "P":
                        im = im.convert("RGBA")
                    im.save(dst, format="PNG", optimize=True)

            print(f"[ok] {src.name} -> {dst.name}")
            processed += 1
        except Exception as exc:  # noqa: BLE001
            print(f"[fail] {src} -> {dst} | Pillow error: {exc}")
            failed += 1

    return processed, skipped, failed


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert HEIC photos to JPEG or PNG")
    parser.add_argument(
        "--src",
        type=Path,
        default=Path(__file__).parent / "photos",
        help="Source directory containing .heic files (default: ./photos)",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="Destination directory (default: ./photos_converted/<format>)",
    )
    parser.add_argument(
        "--format",
        choices=("jpeg", "png"),
        default="jpeg",
        help="Output format (default: jpeg)",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=95,
        help="JPEG quality 1-100 (default: 95; ignored for PNG)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing outputs",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be converted without writing files",
    )

    args = parser.parse_args(argv)

    source_dir: Path = args.src
    if not source_dir.exists() or not source_dir.is_dir():
        print(f"[error] Source directory not found: {source_dir}")
        return 2

    output_dir: Path
    if args.dest is None:
        output_dir = Path(__file__).parent / "photos_converted" / args.format
    else:
        output_dir = args.dest

    ensure_directory(output_dir)

    heic_files = find_heic_files(source_dir)
    if not heic_files:
        print(f"[info] No .heic files found in {source_dir}")
        return 0

    print(f"[info] Converting {len(heic_files)} file(s) from {source_dir} -> {output_dir} as {args.format}")

    sips_path = shutil.which("sips")
    if sips_path:
        processed, skipped, failed = convert_with_sips(
            heic_files, output_dir, args.format, max(1, min(args.quality, 100)), args.overwrite, args.dry_run
        )
    else:
        processed, skipped, failed = convert_with_pillow(
            heic_files, output_dir, args.format, max(1, min(args.quality, 100)), args.overwrite, args.dry_run
        )

    print(
        f"[done] processed={processed} skipped={skipped} failed={failed} | output={output_dir}"
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())


