"""算法目录契约、线程安全生命周期、CLI 端到端往返与文档相对链接完整性测试。"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
import pytest
import tifffile
from markdown_it import MarkdownIt
from scipy.ndimage import map_coordinates

from image_stitcher import (
    AlgorithmError,
    StitcherCatalog,
    create,
    list_algorithm_entries,
    stitch_tiff_folder,
)
from image_stitcher.cli import main as cli_main
from image_stitcher.manifest import validate_manifest, validate_result_spec
from image_stitcher.tile_stitching import build_nominal_grid_positions

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_catalog_discovery_lifecycle_and_contract_guards() -> None:
    """验证 StitcherCatalog 自动发现、init/run/release 状态机与全部契约异常拦截。"""
    catalog = StitcherCatalog()
    specs = catalog.list_algorithms(audience="all")
    assert {(s["id"], s["version"]) for s in specs} == {
        ("tile_stitching", "1.0.0"),
        ("mosaic_seam_removal", "1.0.0"),
    }
    assert catalog.list_algorithms(audience="vision") == []
    assert len(list_algorithm_entries()) == 2

    for spec in specs:
        validate_manifest(spec)
        validate_result_spec(spec)
        assert spec["model_required"] is False

    algo_m = create("mosaic_seam_removal", version="1.0.0")
    assert algo_m.status()["state"] == "unloaded"

    dummy_mosaic = np.full((128, 128), 110, dtype=np.uint8)
    with pytest.raises(AlgorithmError) as exc_uninit:
        algo_m.run(dummy_mosaic)
    assert exc_uninit.value.code == "NOT_INITIALIZED"

    with pytest.raises(AlgorithmError) as exc_weights:
        algo_m.init(device="cpu", model_path="forbidden.pt")
    assert exc_weights.value.code == "INVALID_PARAMETERS"

    assert algo_m.init(device="cpu")["state"] == "ready"
    out_default = algo_m.run(dummy_mosaic)
    assert set(out_default["outputs"]) == {"image"}
    assert out_default["default_output"] == "image"

    out_with_s = algo_m.run(dummy_mosaic, {"return_shading_field": True})
    assert set(out_with_s["outputs"]) == {"image", "shading_field"}

    with pytest.raises(AlgorithmError) as exc_bad_param:
        algo_m.run(dummy_mosaic, {"shading_strength": 99.0})
    assert exc_bad_param.value.code == "INVALID_PARAMETERS"

    bad_float = np.full((64, 64), np.nan, dtype=np.float32)
    with pytest.raises(AlgorithmError) as exc_nan:
        algo_m.run(bad_float)
    assert exc_nan.value.code == "INVALID_IMAGE"

    algo_m.release()
    assert algo_m.status()["state"] == "unloaded"

    # 验证 tile_stitching 契约接口（ZYX 多视野栈 -> YX 拼接画布）
    algo_s = catalog.create("tile_stitching", version="1.0.0")
    algo_s.init(device="cpu")
    try:
        stack = np.full((4, 64, 64), 200, dtype=np.uint16)
        stack[:, 20:44, 20:44] += 150
        stitched_out = algo_s.run(stack, {"grid_cols": 2, "overlap": 0.2})
        assert stitched_out["outputs"]["image"].dtype == np.uint16
        assert stitched_out["outputs"]["image"].ndim == 2
        assert stitched_out["outputs"]["image"].shape[0] > 64
    finally:
        algo_s.release()


def test_cli_check_tiff_folder_and_remove_seams_roundtrip(tmp_path: Path) -> None:
    """验证 --check 环境检查、文件夹级 TIFF 拼接与单图去缝 CLI 端到端闭环。"""
    assert cli_main(["--check"]) == 0

    rng = np.random.default_rng(55)
    yy, xx = np.mgrid[0:160, 0:160].astype(np.float32)
    canvas = np.full((160, 160), 30.0, dtype=np.float32)
    for _ in range(40):
        cy, cx = rng.uniform(12, 148), rng.uniform(12, 148)
        canvas += rng.uniform(80, 220) * np.exp(-0.5 * (((yy - cy) / 3.0) ** 2 + ((xx - cx) / 3.0) ** 2))

    ht, wt = 96, 96
    nom = build_nominal_grid_positions((2, 2), (ht, wt), overlap=0.25, scan_order="raster")
    ty, tx = np.mgrid[0:ht, 0:wt].astype(np.float32)
    in_dir = tmp_path / "tiles"
    in_dir.mkdir()
    for k, (py, px) in enumerate(nom):
        patch = map_coordinates(canvas, [ty + py, tx + px], order=1, mode="nearest")
        tifffile.imwrite(str(in_dir / f"tile_{k}.tif"), np.clip(np.rint(patch), 0, 65535).astype(np.uint16))

    out_tif = tmp_path / "stitched.tif"
    res = stitch_tiff_folder(
        in_dir,
        out_tif,
        grid_shape=(2, 2),
        overlap=0.25,
        scan_order="auto",
        blend_mode="feather",
        device="cpu",
    )
    assert out_tif.is_file()
    assert out_tif.with_suffix(".stitch_report.json").is_file()
    loaded = tifffile.imread(str(out_tif))
    assert loaded.shape == res["outputs"]["image"].shape
    assert loaded.dtype == np.uint16

    healed_tif = tmp_path / "healed.tif"
    assert cli_main(["--mode", "remove-seams", str(out_tif), str(healed_tif), "--device", "cpu"]) == 0
    assert healed_tif.is_file()
    assert tifffile.imread(str(healed_tif)).shape == loaded.shape


def test_docs_showcase_assets_mermaid_and_zero_broken_markdown_links() -> None:
    """验证根目录 README、docs/ 技术文档、7 张展示图、Mermaid 流程图与全仓零断链。"""
    assert (REPO_ROOT / "README.md").is_file()
    assert (REPO_ROOT / "tmp" / ".gitkeep").is_file()

    docs_dir = REPO_ROOT / "docs"
    for name in ("README.md", "user_guide.md", "architecture.md", "algorithm_principles.md", "benchmark_report.md"):
        assert (docs_dir / name).is_file(), f"缺少技术文档 docs/{name}"

    arch_text = (docs_dir / "architecture.md").read_text(encoding="utf-8")
    assert "flowchart TD" in arch_text

    showcase = docs_dir / "showcase"
    expected_pngs = (
        "01_mosaic_seam_removal.png",
        "02_widefield_5stage_benchmark.png",
        "03_label_free_3d_pgt_overview.png",
        "04_label_free_poisson_vs_multiband.png",
        "05_label_free_150pct_noise_continuity.png",
        "06_abberior_confocal_3x3_spiral.png",
        "07_abberior_confocal_seam_zoom.png",
    )
    for png in expected_pngs:
        path = showcase / png
        assert path.is_file() and path.stat().st_size > 10_000, f"缺少或损坏的可视化截图 {path}"

    parser = MarkdownIt("commonmark").enable("table")
    broken: list[tuple[str, str]] = []
    for md_file in sorted(REPO_ROOT.rglob("*.md")):
        tokens = parser.parse(md_file.read_text(encoding="utf-8-sig"))
        while tokens:
            token = tokens.pop()
            tokens.extend(token.children or [])
            if token.type not in ("link_open", "image"):
                continue
            url = token.attrGet("href") or token.attrGet("src") or ""
            parsed = urlsplit(url)
            rel_path = unquote(parsed.path)
            if (
                parsed.scheme
                or parsed.netloc
                or not rel_path
                or Path(rel_path).is_absolute()
                or rel_path.startswith("/")
            ):
                continue
            target = (md_file.parent / rel_path).resolve()
            if not target.exists():
                broken.append((str(md_file), url))
    assert broken == [], f"发现损坏的 Markdown 相对链接: {broken}"
