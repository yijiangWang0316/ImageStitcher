"""算法目录发现、线程安全生命周期管理与高层函数式调用入口。

合并了原清单扫描注册表与线程安全运行时适配器封装：
- `Algorithm`: 提供 `init()` / `run()` / `release()` / `status()` 契约状态机；
- `StitcherCatalog`: 自动发现包内所有带 `algorithm.json` 的算法模块；
- `stitch_tiles` / `remove_mosaic_seams`: 面向科研脚本与业务流水线的直接函数接口。
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

from .manifest import (
    AlgorithmError,
    validate_image,
    validate_manifest,
    validate_parameters,
    validate_result,
)

PACKAGE_ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class AlgorithmEntry:
    """包内已注册算法的轻量级描述条目。"""

    algorithm_id: str
    version: str
    dimension: str
    summary: str
    module_dir: Path


class Algorithm:
    """线程安全的算法生命周期封装器，在执行前后强制校验清单契约。"""

    def __init__(self, spec: dict[str, Any], runner_type: type[Any]) -> None:
        self._spec = spec
        self._runner_type = runner_type
        self._runner: Any = None
        self._configuration: tuple[str, None] | None = None
        self._lock = Lock()

    def describe(self) -> dict[str, Any]:
        """返回当前算法元数据清单的深拷贝。"""
        return deepcopy(self._spec)

    def status(self) -> dict[str, Any]:
        """返回当前运行时初始化状态（ready / unloaded）。"""
        return {"state": "ready" if self._runner is not None else "unloaded", "error": None}

    def init(self, *, device: str = "cpu", model_path: str | None = None) -> dict[str, Any]:
        """校验目标计算设备并初始化底层 Runner（纯物理算法不接受外部模型权重）。"""
        from torch import cuda
        from torch import device as torch_device

        if model_path is not None:
            raise AlgorithmError("INVALID_PARAMETERS", "纯物理拼接与去缝算法不使用外部模型权重")

        dev = torch_device(device)
        if dev.type not in self._spec.get("supported_devices", ["cpu", "cuda"]):
            raise AlgorithmError("INVALID_DEVICE", f"该算法不支持设备 {dev}")
        if dev.type == "cuda":
            index = 0 if dev.index is None else dev.index
            if index >= cuda.device_count():
                raise AlgorithmError("DEVICE_UNAVAILABLE", f"当前环境无法使用 {dev}")
            resolved = f"cuda:{index}"
        else:
            resolved = "cpu"

        configuration = (resolved, None)
        with self._lock:
            if self._runner is not None:
                if configuration != self._configuration:
                    raise AlgorithmError("ALREADY_INITIALIZED", "更换设备前请先调用 release()")
                return self.status()
            runner = self._runner_type()
            runner.init(device=resolved, model_path=None)
            self._runner = runner
            self._configuration = configuration
            return self.status()

    def run(self, image: np.ndarray, parameters: dict[str, Any] | None = None) -> dict[str, Any]:
        """执行输入校验、算法推理与输出契约检查，返回完整结构化结果字典。"""
        with self._lock:
            if self._runner is None:
                raise AlgorithmError("NOT_INITIALIZED", "请先调用 init()")
            spec = self._spec
            validated = validate_parameters(spec["parameters"], parameters)
            validate_image(image, spec["input"], max_bytes=None)
            raw_result = self._runner.run(image, validated)
            output = validate_result(raw_result, spec, image, None, validated)
            assert self._configuration is not None
            return output | {
                "default_output": spec["default_output"],
                "metadata": {
                    "algorithm_id": spec["id"],
                    "version": spec["version"],
                    "contract_version": spec["contract_version"],
                    "device": self._configuration[0],
                    "parameters": validated,
                    "input_axes": spec["input"]["axes"],
                    "output_axes": spec["output"]["axes"],
                },
            }

    def release(self) -> None:
        """释放底层 Runner 状态，释放后可重新指定设备初始化。"""
        with self._lock:
            if self._runner is not None:
                self._runner.release()
                self._runner = None
                self._configuration = None


class StitcherCatalog:
    """自动发现 `image_stitcher` 包内各算法模块并提供按需实例化服务。"""

    def __init__(self) -> None:
        self._specs: dict[tuple[str, str], dict[str, Any]] = {}
        self._paths: dict[tuple[str, str], Path] = {}
        for manifest_path in sorted(PACKAGE_ROOT.glob("*/algorithm.json")):
            algo_dir = manifest_path.parent
            if algo_dir.name.startswith("_"):
                continue
            try:
                spec = json.loads(manifest_path.read_text(encoding="utf-8"))
                required_fields = (
                    "id",
                    "version",
                    "name",
                    "category",
                    "language",
                    "contract_version",
                    "model_required",
                    "input",
                    "output",
                    "parameters",
                )
                for field in required_fields:
                    if field not in spec:
                        raise ValueError(f"缺少必填字段 {field}")
                algorithm_id, version = spec["id"], spec["version"]
                if (
                    not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", algorithm_id)
                    or not re.fullmatch(r"\d+\.\d+\.\d+", version)
                    or algo_dir.name != algorithm_id
                ):
                    raise ValueError("算法标识或版本号格式与目录名不一致")
                if spec["category"] != "postprocessing" or spec.get("modality") not in {
                    "fluorescence",
                    "general",
                    "label_free",
                }:
                    raise ValueError("本目录仅接收显微图像后处理算法清单")
                validate_manifest(spec)
                key = (algorithm_id, version)
                if key in self._specs:
                    raise ValueError("存在重复的算法版本")
                self._specs[key] = spec
                self._paths[key] = algo_dir
            except (KeyError, ValueError, TypeError, AlgorithmError) as error:
                raise AlgorithmError("INVALID_MANIFEST", f"{algo_dir.name}: {error}") from error

    def list_algorithms(self, *, audience: str = "all") -> list[dict[str, Any]]:
        """列出已注册算法的完整清单列表。"""
        if audience not in {"all", "vision"}:
            raise ValueError("audience 仅支持 all / vision")
        return deepcopy(
            [spec for spec in self._specs.values() if audience == "all" or spec.get("vision_visible", False)]
        )

    def entries(self) -> tuple[AlgorithmEntry, ...]:
        """返回面向文档与界面展示的精简算法条目元组。"""
        items: list[AlgorithmEntry] = []
        for (aid, ver), spec in sorted(self._specs.items()):
            dim = f"{spec['input']['axes']}->{spec['output']['axes']}"
            items.append(
                AlgorithmEntry(
                    algorithm_id=aid,
                    version=ver,
                    dimension=dim,
                    summary=spec["name"],
                    module_dir=self._paths[(aid, ver)],
                )
            )
        return tuple(items)

    def _resolve_version(self, algorithm_id: str, version: str | None) -> str:
        if version is not None:
            return version
        candidates = [ver for (aid, ver) in self._specs if aid == algorithm_id]
        if not candidates:
            raise AlgorithmError("ALGORITHM_NOT_FOUND", f"未找到算法 {algorithm_id}")
        return max(candidates, key=lambda s: tuple(int(part) for part in s.split(".")))

    def describe(self, algorithm_id: str, *, version: str | None = None) -> dict[str, Any]:
        """获取指定算法的清单描述字典。"""
        resolved = self._resolve_version(algorithm_id, version)
        key = (algorithm_id, resolved)
        if key not in self._specs:
            raise AlgorithmError("ALGORITHM_NOT_FOUND", f"未找到 {algorithm_id}@{resolved}")
        return deepcopy(self._specs[key])

    def create(self, algorithm_id: str, *, version: str | None = None) -> Algorithm:
        """创建指定算法的隔离 `Algorithm` 运行实例。"""
        resolved = self._resolve_version(algorithm_id, version)
        spec = self.describe(algorithm_id, version=resolved)
        rel_pkg = self._paths[(algorithm_id, resolved)].relative_to(PACKAGE_ROOT)
        adapter_module = ".".join((__package__, *rel_pkg.parts, "runtime_adapter"))
        return Algorithm(spec, import_module(adapter_module).Runner)


def list_algorithms(*, audience: str = "all") -> list[dict[str, Any]]:
    """便捷接口：列出全部可用算法清单。"""
    return StitcherCatalog().list_algorithms(audience=audience)


def list_algorithm_entries() -> tuple[AlgorithmEntry, ...]:
    """便捷接口：列出全部可用算法摘要条目。"""
    return StitcherCatalog().entries()


def describe(algorithm_id: str, *, version: str | None = None) -> dict[str, Any]:
    """便捷接口：查看指定算法的元数据清单。"""
    return StitcherCatalog().describe(algorithm_id, version=version)


def create(algorithm_id: str, *, version: str | None = None) -> Algorithm:
    """便捷接口：创建指定算法的线程安全运行实例。"""
    return StitcherCatalog().create(algorithm_id, version=version)


def stitch_tiles(
    tiles: Sequence[np.ndarray] | np.ndarray,
    positions: np.ndarray | Sequence[Sequence[float]] | None = None,
    *,
    device: str = "cpu",
    **options: Any,
) -> dict[str, Any]:
    """执行 2D/3D 全模态多视野显微图像物理拼接主流程。"""
    from .tile_stitching.pipeline import run_tile_stitching

    return run_tile_stitching(tiles, positions=positions, device=device, **options)


def remove_mosaic_seams(
    image: np.ndarray,
    *,
    device: str = "cpu",
    **options: Any,
) -> dict[str, Any]:
    """执行单张已拼接大图的周期性暗角块逆补偿与十字接缝消除流程。"""
    from .mosaic_seam_removal.pipeline import run_mosaic_seam_removal

    return run_mosaic_seam_removal(image, device=device, **options)
