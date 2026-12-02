"""Shared command-line helpers for safe output handling."""

import hashlib
from pathlib import Path
import re
from collections.abc import Iterable


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 digest of a file without loading it all into memory."""
    if chunk_size <= 0:
        raise ValueError("Hash chunk size must be positive.")

    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_run_name(value: str) -> str:
    """Validate a filename-safe run name."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
        raise ValueError(
            "Run names must start with a letter or number and contain only "
            "letters, numbers, dots, underscores, or hyphens."
        )
    return value


def prepare_output_paths(
    paths: Iterable[Path],
    *,
    overwrite: bool,
    protected_paths: Iterable[Path] = (),
) -> None:
    """Check output conflicts and create parent directories before writing."""
    output_paths = [Path(path) for path in paths]
    resolved_outputs = [path.resolve() for path in output_paths]
    if len(set(resolved_outputs)) != len(resolved_outputs):
        raise ValueError("Output paths must be unique.")

    protected = {Path(path).resolve() for path in protected_paths}
    collisions = [path for path, resolved in zip(output_paths, resolved_outputs) if resolved in protected]
    if collisions:
        raise ValueError(
            "An output path would overwrite an input file: "
            + ", ".join(str(path) for path in collisions)
        )

    existing = [path for path in output_paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing output files:\n"
            + "\n".join(str(path) for path in existing)
            + "\nChoose a new output directory or pass --overwrite."
        )

    for path in output_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
