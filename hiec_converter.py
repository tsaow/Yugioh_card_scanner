#!/usr/bin/env python3
"""
Convert all .heic/.HEIC photos in a folder to JPEG (default) or PNG.

On macOS, this prefers the built-in `sips` tool (no extra installs). If `sips`
is unavailable, it will try Pillow + pillow-heif if installed. You can choose
the output format and destination directory.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Iterable, List, Tuple


def setup_logging(verbose: bool = False) -> None:
    """Configure logging with appropriate level."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(message)s',
        level=level,
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def find_heic_files(source_dir: Path) -> List[Path]:
    """Find all HEIC files in source directory.
    
    Args:
        source_dir: Directory to search for HEIC files
        
    Returns:
        Sorted list of HEIC file paths
        
    Raises:
        PermissionError: If directory is not readable
    """
    try:
        files = [p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() == ".heic"]
        return sorted(files)
    except PermissionError as e:
        logging.error(f"Permission denied reading directory: {source_dir}")
        raise PermissionError(f"Cannot read directory {source_dir}: {e}") from e


def ensure_directory(path: Path) -> None:
    """Create directory if it doesn't exist.
    
    Args:
        path: Directory path to create
        
    Raises:
        OSError: If directory cannot be created
    """
    try:
        path.mkdir(parents=True, exist_ok=True)
        # Verify we can write to the directory
        if not os.access(path, os.W_OK):
            raise PermissionError(f"Directory {path} is not writable")
    except OSError as e:
        logging.error(f"Failed to create directory {path}: {e}")
        raise


def build_output_path(input_path: Path, output_dir: Path, output_format: str) -> Path:
    """Build output file path from input path.
    
    Args:
        input_path: Source HEIC file path
        output_dir: Destination directory
        output_format: Output format ('jpeg' or 'png')
        
    Returns:
        Full path for output file
    """
    ext = ".jpg" if output_format == "jpeg" else ".png"
    return (output_dir / input_path.stem).with_suffix(ext)


def validate_quality(quality: int) -> int:
    """Validate and clamp quality value to valid range.
    
    Args:
        quality: Quality value (should be 1-100)
        
    Returns:
        Clamped quality value between 1 and 100
    """
    if quality < 1 or quality > 100:
        logging.warning(f"Quality {quality} out of range, clamping to 1-100")
    return max(1, min(quality, 100))


def check_file_permissions(file_path: Path) -> bool:
    """Check if file is readable.
    
    Args:
        file_path: Path to check
        
    Returns:
        True if file is readable, False otherwise
    """
    return os.access(file_path, os.R_OK)


def atomic_write(content_writer, output_path: Path) -> None:
    """Write file atomically using temporary file.
    
    Args:
        content_writer: Function that takes a file path and writes content
        output_path: Final destination path
        
    Raises:
        Exception: If write or move operation fails
    """
    temp_fd = None
    temp_path = None
    try:
        # Create temp file in same directory to ensure same filesystem
        temp_fd, temp_path = tempfile.mkstemp(
            dir=output_path.parent,
            prefix=f".tmp_{output_path.stem}_",
            suffix=output_path.suffix
        )
        os.close(temp_fd)  # Close fd, we'll use the path
        temp_path = Path(temp_path)
        
        # Write content
        content_writer(temp_path)
        
        # Atomic rename
        temp_path.replace(output_path)
        temp_path = None  # Successfully moved, don't delete
        
    except Exception as e:
        logging.error(f"Atomic write failed for {output_path}: {e}")
        raise
    finally:
        # Clean up temp file if it still exists
        if temp_path and temp_path.exists():
            try:
                temp_path.unlink()
            except Exception as e:
                logging.warning(f"Failed to clean up temp file {temp_path}: {e}")


def convert_with_sips(
    inputs: Iterable[Path],
    output_dir: Path,
    output_format: str,
    jpeg_quality: int,
    overwrite: bool,
    dry_run: bool,
    max_retries: int = 2,
) -> Tuple[int, int, int]:
    """Convert HEIC files using macOS sips command.
    
    Args:
        inputs: Iterable of source HEIC files
        output_dir: Destination directory
        output_format: Output format ('jpeg' or 'png')
        jpeg_quality: JPEG quality (1-100)
        overwrite: Whether to overwrite existing files
        dry_run: If True, only simulate conversion
        max_retries: Maximum retry attempts for failed conversions
        
    Returns:
        Tuple of (processed, skipped, failed) counts
    """
    processed = 0
    skipped = 0
    failed = 0
    
    input_list = list(inputs)
    total = len(input_list)

    for idx, src in enumerate(input_list, 1):
        logging.info(f"Processing [{idx}/{total}]: {src.name}")
        
        # Check file readability
        if not check_file_permissions(src):
            logging.error(f"Cannot read file: {src}")
            failed += 1
            continue
        
        # Check file size
        try:
            file_size = src.stat().st_size
            if file_size == 0:
                logging.error(f"File is empty: {src}")
                failed += 1
                continue
            logging.debug(f"File size: {file_size / (1024*1024):.2f} MB")
        except Exception as e:
            logging.error(f"Cannot stat file {src}: {e}")
            failed += 1
            continue
        
        dst = build_output_path(src, output_dir, output_format)

        if dst.exists() and not overwrite:
            logging.info(f"Skipping {dst} (exists, use --overwrite to replace)")
            skipped += 1
            continue

        if dry_run:
            logging.info(f"[DRY-RUN] Would convert: {src} => {dst}")
            processed += 1
            continue

        # Retry logic for transient failures
        success = False
        for attempt in range(max_retries):
            try:
                if output_format == "jpeg":
                    cmd = [
                        "sips",
                        "-s", "format", "jpeg",
                        "-s", "formatOptions", str(jpeg_quality),
                        str(src),
                        "--out", str(dst),
                    ]
                else:
                    cmd = [
                        "sips",
                        "-s", "format", "png",
                        str(src),
                        "--out", str(dst),
                    ]

                logging.debug(f"Running command: {' '.join(cmd)}")
                result = subprocess.run(
                    cmd,
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=60,  # 60 second timeout
                )
                
                # Verify output file was created and is not empty
                if not dst.exists():
                    raise RuntimeError(f"Output file was not created: {dst}")
                
                output_size = dst.stat().st_size
                if output_size == 0:
                    dst.unlink()  # Remove empty file
                    raise RuntimeError(f"Output file is empty: {dst}")
                
                logging.info(f"✓ Converted: {src.name} -> {dst.name} ({output_size / 1024:.1f} KB)")
                processed += 1
                success = True
                break
                
            except subprocess.TimeoutExpired:
                logging.warning(f"Timeout converting {src} (attempt {attempt + 1}/{max_retries})")
                if dst.exists():
                    dst.unlink()  # Clean up partial file
                if attempt < max_retries - 1:
                    time.sleep(1)  # Brief pause before retry
                    
            except subprocess.CalledProcessError as exc:
                stderr = exc.stderr.decode('utf-8', errors='replace') if exc.stderr else 'No error message'
                logging.warning(f"Conversion error for {src} (attempt {attempt + 1}/{max_retries}): {stderr}")
                if dst.exists():
                    dst.unlink()  # Clean up partial file
                if attempt < max_retries - 1:
                    time.sleep(1)
                    
            except Exception as exc:
                logging.warning(f"Unexpected error for {src} (attempt {attempt + 1}/{max_retries}): {exc}")
                if dst.exists():
                    try:
                        dst.unlink()
                    except:
                        pass
                if attempt < max_retries - 1:
                    time.sleep(1)
        
        if not success:
            logging.error(f"✗ Failed to convert {src} after {max_retries} attempts")
            failed += 1

    return processed, skipped, failed


def convert_with_pillow(
    inputs: Iterable[Path],
    output_dir: Path,
    output_format: str,
    jpeg_quality: int,
    overwrite: bool,
    dry_run: bool,
    max_retries: int = 2,
) -> Tuple[int, int, int]:
    """Convert HEIC files using Pillow library.
    
    Args:
        inputs: Iterable of source HEIC files
        output_dir: Destination directory
        output_format: Output format ('jpeg' or 'png')
        jpeg_quality: JPEG quality (1-100)
        overwrite: Whether to overwrite existing files
        dry_run: If True, only simulate conversion
        max_retries: Maximum retry attempts for failed conversions
        
    Returns:
        Tuple of (processed, skipped, failed) counts
    """
    # Import and register HEIF support
    try:
        from PIL import Image  # type: ignore
        import pillow_heif  # type: ignore

        pillow_heif.register_heif_opener()
        logging.debug("Successfully loaded Pillow and pillow-heif")
    except ImportError as exc:
        logging.error(
            "Pillow + pillow-heif are required when `sips` is unavailable. "
            "Install with: pip install pillow pillow-heif"
        )
        logging.error(f"Import error: {exc}")
        input_list = list(inputs)
        return 0, 0, len(input_list)
    except Exception as exc:
        logging.error(f"Failed to register HEIF support: {exc}")
        input_list = list(inputs)
        return 0, 0, len(input_list)

    processed = 0
    skipped = 0
    failed = 0
    
    input_list = list(inputs)
    total = len(input_list)

    for idx, src in enumerate(input_list, 1):
        logging.info(f"Processing [{idx}/{total}]: {src.name}")
        
        # Check file readability
        if not check_file_permissions(src):
            logging.error(f"Cannot read file: {src}")
            failed += 1
            continue
        
        # Check file size
        try:
            file_size = src.stat().st_size
            if file_size == 0:
                logging.error(f"File is empty: {src}")
                failed += 1
                continue
            logging.debug(f"File size: {file_size / (1024*1024):.2f} MB")
        except Exception as e:
            logging.error(f"Cannot stat file {src}: {e}")
            failed += 1
            continue
        
        dst = build_output_path(src, output_dir, output_format)

        if dst.exists() and not overwrite:
            logging.info(f"Skipping {dst} (exists, use --overwrite to replace)")
            skipped += 1
            continue

        if dry_run:
            logging.info(f"[DRY-RUN] Would convert: {src} => {dst}")
            processed += 1
            continue

        # Retry logic for transient failures
        success = False
        for attempt in range(max_retries):
            try:
                def write_image(temp_path: Path) -> None:
                    """Write converted image to temporary path."""
                    with Image.open(src) as im:  # type: ignore
                        # Validate image
                        if im.width == 0 or im.height == 0:
                            raise ValueError(f"Invalid image dimensions: {im.width}x{im.height}")
                        
                        logging.debug(f"Image info: {im.format} {im.mode} {im.width}x{im.height}")
                        
                        if output_format == "jpeg":
                            # Convert to RGB for JPEG
                            if im.mode in {"RGBA", "P", "LA"}:
                                logging.debug(f"Converting from {im.mode} to RGB for JPEG")
                                # Create white background for transparency
                                if im.mode in {"RGBA", "LA"}:
                                    background = Image.new("RGB", im.size, (255, 255, 255))
                                    if im.mode == "RGBA":
                                        background.paste(im, mask=im.split()[-1])  # Use alpha channel as mask
                                    else:
                                        background.paste(im.convert("RGB"))
                                    im = background
                                else:
                                    im = im.convert("RGB")
                            im.save(temp_path, format="JPEG", quality=jpeg_quality, optimize=True)
                        else:
                            # PNG preserves transparency
                            if im.mode == "P":
                                logging.debug(f"Converting from {im.mode} to RGBA for PNG")
                                im = im.convert("RGBA")
                            im.save(temp_path, format="PNG", optimize=True)
                
                # Use atomic write to prevent corruption
                atomic_write(write_image, dst)
                
                # Verify output
                output_size = dst.stat().st_size
                if output_size == 0:
                    dst.unlink()
                    raise RuntimeError(f"Output file is empty: {dst}")
                
                logging.info(f"✓ Converted: {src.name} -> {dst.name} ({output_size / 1024:.1f} KB)")
                processed += 1
                success = True
                break
                
            except (IOError, OSError) as exc:
                logging.warning(f"I/O error for {src} (attempt {attempt + 1}/{max_retries}): {exc}")
                if dst.exists():
                    try:
                        dst.unlink()
                    except:
                        pass
                if attempt < max_retries - 1:
                    time.sleep(1)
                    
            except Exception as exc:
                logging.warning(f"Conversion error for {src} (attempt {attempt + 1}/{max_retries}): {exc}")
                if dst.exists():
                    try:
                        dst.unlink()
                    except:
                        pass
                if attempt < max_retries - 1:
                    time.sleep(1)
        
        if not success:
            logging.error(f"✗ Failed to convert {src} after {max_retries} attempts")
            failed += 1

    return processed, skipped, failed


def main(argv: List[str] | None = None) -> int:
    """Main entry point for HEIC converter.
    
    Args:
        argv: Command line arguments (None to use sys.argv)
        
    Returns:
        Exit code (0 for success, non-zero for errors)
    """
    parser = argparse.ArgumentParser(
        description="Convert HEIC photos to JPEG or PNG with robust error handling",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --src ./photos --format jpeg --quality 90
  %(prog)s --src ./photos --dest ./output --format png --overwrite
  %(prog)s --dry-run --verbose
        """
    )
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
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose debug logging",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Maximum retry attempts for failed conversions (default: 2)",
    )

    args = parser.parse_args(argv)
    
    # Setup logging
    setup_logging(args.verbose)
    
    logging.info("=" * 60)
    logging.info("HEIC to JPEG/PNG Converter")
    logging.info("=" * 60)

    # Resolve and validate source directory
    try:
        source_dir: Path = args.src.resolve()
    except Exception as e:
        logging.error(f"Invalid source path: {args.src} - {e}")
        return 2
    
    if not source_dir.exists():
        logging.error(f"Source directory does not exist: {source_dir}")
        return 2
    
    if not source_dir.is_dir():
        logging.error(f"Source path is not a directory: {source_dir}")
        return 2
    
    if not os.access(source_dir, os.R_OK):
        logging.error(f"Source directory is not readable: {source_dir}")
        return 2

    # Determine output directory
    output_dir: Path
    if args.dest is None:
        output_dir = (Path(__file__).parent / "photos_converted" / args.format).resolve()
    else:
        try:
            output_dir = args.dest.resolve()
        except Exception as e:
            logging.error(f"Invalid destination path: {args.dest} - {e}")
            return 2
    
    # Create output directory
    try:
        ensure_directory(output_dir)
    except Exception as e:
        logging.error(f"Failed to create output directory: {e}")
        return 2

    # Validate quality parameter
    quality = validate_quality(args.quality)
    if quality != args.quality:
        logging.info(f"Quality adjusted from {args.quality} to {quality}")
    
    # Validate max retries
    max_retries = max(1, min(args.max_retries, 5))
    if max_retries != args.max_retries:
        logging.warning(f"Max retries adjusted from {args.max_retries} to {max_retries}")

    # Find HEIC files
    logging.info(f"Scanning for HEIC files in: {source_dir}")
    try:
        heic_files = find_heic_files(source_dir)
    except PermissionError as e:
        logging.error(f"Cannot read source directory: {e}")
        return 2
    except Exception as e:
        logging.error(f"Error scanning for HEIC files: {e}")
        return 2
    
    if not heic_files:
        logging.info(f"No .heic files found in {source_dir}")
        return 0

    logging.info(f"Found {len(heic_files)} HEIC file(s)")
    logging.info(f"Output directory: {output_dir}")
    logging.info(f"Output format: {args.format.upper()}")
    if args.format == "jpeg":
        logging.info(f"JPEG quality: {quality}")
    logging.info(f"Overwrite mode: {'ON' if args.overwrite else 'OFF'}")
    if args.dry_run:
        logging.info("DRY RUN MODE - No files will be written")
    logging.info("-" * 60)

    # Determine conversion method
    sips_path = shutil.which("sips")
    if sips_path:
        logging.info(f"Using macOS sips tool: {sips_path}")
        converter_func = convert_with_sips
    else:
        logging.info("sips not found, using Pillow library")
        converter_func = convert_with_pillow
    
    # Start conversion
    start_time = time.time()
    try:
        processed, skipped, failed = converter_func(
            heic_files,
            output_dir,
            args.format,
            quality,
            args.overwrite,
            args.dry_run,
            max_retries,
        )
    except KeyboardInterrupt:
        logging.warning("\n\nConversion interrupted by user")
        return 130  # Standard exit code for SIGINT
    except Exception as e:
        logging.error(f"Unexpected error during conversion: {e}", exc_info=args.verbose)
        return 1
    
    elapsed = time.time() - start_time

    # Print summary
    logging.info("-" * 60)
    logging.info("CONVERSION SUMMARY")
    logging.info("-" * 60)
    logging.info(f"Processed: {processed}")
    logging.info(f"Skipped:   {skipped}")
    logging.info(f"Failed:    {failed}")
    logging.info(f"Total:     {len(heic_files)}")
    logging.info(f"Time:      {elapsed:.2f}s")
    if processed > 0:
        logging.info(f"Speed:     {elapsed/processed:.2f}s per file")
    logging.info(f"Output:    {output_dir}")
    logging.info("=" * 60)
    
    if failed > 0:
        logging.warning(f"⚠️  {failed} file(s) failed to convert")
        return 1
    
    if processed > 0:
        logging.info(f"✓ Successfully converted {processed} file(s)")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())


