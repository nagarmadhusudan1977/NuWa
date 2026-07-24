"""Unit tests for NuWa data loading and sub-task utilities."""

from __future__ import annotations

from pathlib import Path
from PIL import Image
import pytest
import torch

from nuwa.core.interfaces import SubTask
from nuwa.data.sub_task import SubTaskIntegrityError, load_sub_task
from nuwa.data.imagenet import SubTaskImageFolder
from nuwa.registry import SAMPLING_REGISTRY


def test_load_sub_task_parsing(tmp_path: Path) -> None:
    """Verify that load_sub_task parses valid files and validates size/duplicates."""
    # 1. Valid comma-separated case
    file_a = tmp_path / "T1-3.txt"
    with file_a.open("w", encoding="utf-8") as f:
        f.write("153, 400, 549")

    sub_task = load_sub_task("T1-3", root=tmp_path)
    assert sub_task.name == "T1-3"
    assert sub_task.class_ids == (153, 400, 549)
    assert sub_task.size == 3

    # 2. Valid whitespace/newline case
    file_b = tmp_path / "T2-4.txt"
    with file_b.open("w", encoding="utf-8") as f:
        f.write("153\n400,\n549 \n  633")

    sub_task_b = load_sub_task("T2-4", root=tmp_path)
    assert sub_task_b.class_ids == (153, 400, 549, 633)

    # 3. Duplicate class IDs -> raises SubTaskIntegrityError
    file_c = tmp_path / "T3-3.txt"
    with file_c.open("w", encoding="utf-8") as f:
        f.write("153, 400, 153")

    with pytest.raises(SubTaskIntegrityError, match="Duplicate class IDs"):
        load_sub_task("T3-3", root=tmp_path)

    # 4. Incorrect count -> raises SubTaskIntegrityError
    file_d = tmp_path / "T4-5.txt"
    with file_d.open("w", encoding="utf-8") as f:
        f.write("153, 400, 549")  # specifies 5 classes, but has 3

    with pytest.raises(SubTaskIntegrityError, match="size 5, but file contained 3"):
        load_sub_task("T4-5", root=tmp_path)


def test_random_sampling_strategy() -> None:
    """Verify that the random sampling strategy is deterministic and respects local generator."""
    sampler_cls = SAMPLING_REGISTRY.get("random")
    sampler = sampler_cls()

    # Mock dataset
    class DummyDataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return 50
        def __getitem__(self, idx: int) -> int:
            return idx

    dataset = DummyDataset()

    # Sampling same seed yields same indices
    ind_a1 = sampler(dataset, k=10, seed=42)
    ind_a2 = sampler(dataset, k=10, seed=42)
    assert ind_a1 == ind_a2
    assert len(ind_a1) == 10

    # Different seed yields different indices
    ind_b = sampler(dataset, k=10, seed=43)
    assert ind_a1 != ind_b

    # Sampling out of bounds -> raises ValueError
    with pytest.raises(ValueError, match="calibration samples"):
        sampler(dataset, k=60, seed=42)


def test_max_sampling_strategy() -> None:
    """Max-norm sampling selects images with largest L2 norm deterministically."""
    import nuwa.data.calibration_sampler  # noqa: F401
    from nuwa.registry import SAMPLING_REGISTRY

    sampler_cls = SAMPLING_REGISTRY.get("max")
    sampler = sampler_cls()

    class DummyDataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return 4

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
            scale = float(idx + 1)
            return torch.full((3, 4, 4), scale), idx

    dataset = DummyDataset()
    indices = sampler(dataset, k=2, seed=0)
    assert indices == [3, 2]


def test_subtask_image_folder_filtering(tmp_path: Path) -> None:
    """Verify that SubTaskImageFolder correctly filters classes and maps labels."""
    # Create directories for classes 153 and 400
    class_153_dir = tmp_path / "153"
    class_400_dir = tmp_path / "400"
    class_153_dir.mkdir()
    class_400_dir.mkdir()

    # Save a dummy image in each folder
    img = Image.new("RGB", (16, 16), color="red")
    img.save(class_153_dir / "img1.png")
    img.save(class_400_dir / "img2.png")

    sub_task = SubTask(name="T1-2", class_ids=(153, 400), size=2)

    # 1. Successful initialization and mapping
    dataset = SubTaskImageFolder(sub_task, root=tmp_path)
    assert len(dataset) == 2

    # Verify original ImageNet labels are preserved
    labels = [dataset[0][1], dataset[1][1]]
    assert sorted(labels) == [153, 400]

    # 2. Missing class in directory -> raises SubTaskIntegrityError
    sub_task_missing = SubTask(name="T1-3", class_ids=(153, 400, 549), size=3)
    with pytest.raises(SubTaskIntegrityError, match="zero images found.*549"):
        SubTaskImageFolder(sub_task_missing, root=tmp_path)


def test_build_calibration_dataloader_selects_k_indices(tmp_path: Path) -> None:
    """Calibration dataloader uses SAMPLING_REGISTRY and returns exactly K samples."""
    from nuwa.data.calibration import build_calibration_dataloader

    for class_id in (153, 400, 549):
        class_dir = tmp_path / str(class_id)
        class_dir.mkdir(parents=True)
        Image.new("RGB", (32, 32)).save(class_dir / "img.jpg")

    sub_task = SubTask(name="T1-3", class_ids=(153, 400, 549), size=3)
    loader = build_calibration_dataloader(
        sub_task=sub_task,
        root=tmp_path,
        model_name="deit_tiny_patch16_224",
        batch_size=1,
        calibration_samples=2,
        sampling="random",
        seed=42,
    )
    seen = 0
    for _batch in loader:
        seen += 1
    assert seen == 2


@pytest.mark.parametrize(
    ("name", "expected_size"),
    [
        ("T1-10", 10),
        ("T2-10", 10),
        ("T3-10", 10),
        ("T4-25", 25),
        ("T5-25", 25),
        ("T6-25", 25),
        ("T7-50", 50),
        ("T8-50", 50),
        ("T9-100", 100),
    ],
)
def test_official_imagenet_sub_tasks(name: str, expected_size: int) -> None:
    """All Table 1 sub-task files from the official NuWa repo are present and valid."""
    sub_task = load_sub_task(name)
    assert sub_task.name == name
    assert sub_task.size == expected_size
    assert len(sub_task.class_ids) == expected_size
    assert len(set(sub_task.class_ids)) == expected_size


def test_bootstrap_imagenet_fixture(tmp_path: Path) -> None:
    """Synthetic fixture bootstrap creates train/val splits for all sub-task classes."""
    from nuwa.data.fixtures import bootstrap_imagenet_fixture

    sub_task_dir = tmp_path / "sub_tasks"
    sub_task_dir.mkdir()
    (sub_task_dir / "T1-2.txt").write_text("2,5", encoding="utf-8")

    dataset_root = tmp_path / "fixture_imagenet"
    bootstrap_imagenet_fixture(
        root=dataset_root,
        sub_task_name="T1-2",
        sub_task_root=sub_task_dir,
        images_per_class=1,
    )

    for split in ("train", "val"):
        for class_id in (2, 5):
            class_dir = dataset_root / split / str(class_id)
            assert class_dir.is_dir()
            assert any(class_dir.glob("*.jpg"))
