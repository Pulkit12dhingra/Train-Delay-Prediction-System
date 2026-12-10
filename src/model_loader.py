from pathlib import Path


def find_model_path(model_dir: Path, project_root: Path) -> Path:
    """Find a non-empty best-model artifact, preferring the model directory."""
    search_roots = (Path(model_dir), Path(project_root))
    for root in search_roots:
        if not root.is_dir():
            continue
        candidates = sorted(
            path for path in root.glob("best_model*.pkl")
            if path.is_file() and path.stat().st_size > 0
        )
        if candidates:
            return candidates[0]

    raise FileNotFoundError(
        "No non-empty best_model*.pkl artifact found in "
        f"{Path(model_dir)} or {Path(project_root)}"
    )
