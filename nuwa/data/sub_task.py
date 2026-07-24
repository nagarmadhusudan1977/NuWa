"""Parser and validator for official ImageNet sub-task class list files."""

from __future__ import annotations

from pathlib import Path

from nuwa.core.interfaces import SubTask


class SubTaskIntegrityError(ValueError):
    """Exception raised when a subtask file fails format or integrity validation."""

    pass


def load_sub_task(name: str, root: str | Path | None = None) -> SubTask:
    """Load an ImageNet sub-task file by name.

    Parses the file, validates the number of classes matches the name's suffix,
    and checks for duplicate class IDs.

    Args:
        name: Name of the sub-task (e.g. 'T1-10').
        root: Directory containing sub-task files. Defaults to
              project_root / 'data' / 'sub_task' / 'imagenet'.

    Returns:
        SubTask: The parsed and validated subtask.

    Raises:
        ValueError: If the subtask name format is invalid.
        FileNotFoundError: If the class list file is not found.
        SubTaskIntegrityError: If validation checks fail.
    """
    # Parse expected size from filename (e.g. T1-10 -> 10)
    try:
        expected_n = int(name.split("-")[-1])
    except (ValueError, IndexError) as e:
        raise ValueError(
            f"Invalid subtask name format '{name}'. Expected format like 'T1-10'."
        ) from e

    # Determine default subtask files directory if not specified
    if root is None:
        project_root = Path(__file__).resolve().parent.parent.parent
        root_path = project_root / "data" / "sub_task" / "imagenet"
        file_path = root_path / f"{name}.txt"
    else:
        root_path = Path(root)
        if root_path.is_file() or root_path.suffix == ".txt":
            file_path = root_path
        else:
            file_path = root_path / f"{name}.txt"

    if not file_path.exists():
        raise FileNotFoundError(f"Subtask definition file not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as handle:
        content = handle.read()

    # Parse comma-separated and whitespace-separated integers
    tokens = content.replace("\n", ",").replace("\r", ",").split(",")
    class_ids_list = []
    for token in tokens:
        token = token.strip()
        if token:
            try:
                class_ids_list.append(int(token))
            except ValueError as e:
                raise SubTaskIntegrityError(
                    f"Failed to parse class ID token '{token}' as an integer."
                ) from e

    class_ids = tuple(class_ids_list)

    # Check for duplicate class IDs
    if len(class_ids) != len(set(class_ids)):
        duplicates = sorted(list({cid for cid in class_ids if class_ids.count(cid) > 1}))
        raise SubTaskIntegrityError(
            f"Duplicate class IDs found in subtask '{name}': {duplicates}"
        )

    # Check that class count matches the filename specification
    if len(class_ids) != expected_n:
        raise SubTaskIntegrityError(
            f"Subtask integrity error: name specifies size {expected_n}, "
            f"but file contained {len(class_ids)} classes."
        )

    return SubTask(name=name, class_ids=class_ids, size=expected_n)
