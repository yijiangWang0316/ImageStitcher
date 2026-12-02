"""算法清单（Manifest）、参数范围、输入图像与命名数组输出契约校验模块。

本模块负责在运行前后严格校验：
1. `algorithm.json` 清单格式是否合规；
2. 用户传入的算法参数类型、上下界、枚举值与步长是否有效；
3. 输入/输出多维数组（`YX` / `ZYX`）的维度、位深、字节序与有限性（禁止 NaN/Inf）；
4. 错误信息自动脱敏，隐藏本地路径与敏感凭据字段。
"""

from __future__ import annotations

import math
import re
import time
from copy import deepcopy
from numbers import Integral, Real
from typing import Any

import numpy as np

NAME_PATTERN = re.compile(r"[a-z][a-z0-9_]{0,63}")


class AlgorithmError(RuntimeError):
    """结构化算法运行异常，内置本地路径与凭据脱敏保护。"""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        error_type: str = "AlgorithmError",
        resource_context: dict[str, Any] | None = None,
        public_message: str | None = None,
    ) -> None:
        self.code = code
        self.error_type = error_type
        self.resource_context = resource_context
        self.public_message = public_message

        text = str(message).strip() or f"{error_type}: operation failed without an error message"
        # 对可能混入日志的密钥或口令进行脱敏
        text = re.sub(
            r"(Bearer\s+|(?:token|password|secret|credential|api_key)\s*[=:]\s*)[^\s,;\"']+",
            r"\1[redacted]",
            text,
            flags=re.I,
        )
        # 屏蔽 Windows 盘符路径或 UNC 网络路径，防止向外部界面泄露宿主机目录
        text = re.sub(r"(?:[A-Za-z]:[/\\]|\\\\)[^\s\"'<>|]*", "[local path]", text)
        super().__init__(text[:2048])


def parameter_message(spec: dict[str, Any], value: Any = None, *, missing: bool = False) -> str:
    """根据参数清单定义生成面向中文用户的友好校验提示。"""
    label = spec.get("label", "参数")
    unit = {"px": "像素", "nm/px": "nm/像素", "µm/px": "µm/像素"}.get(spec.get("unit"), spec.get("unit", ""))
    suffix = f" {unit}" if unit else ""

    if missing:
        return f"请填写“{label}”，单位为 {unit}。" if unit else f"请填写“{label}”。"
    kind = spec["type"]
    if kind == "boolean":
        return f"请将“{label}”设置为开启或关闭。"
    if kind == "string":
        return f"“{label}”的选项无效，请重新选择。"

    numeric = isinstance(value, Integral if kind == "integer" else Real) and not isinstance(value, (bool, np.bool_))
    if not numeric:
        return f"“{label}”需要填写{'整数' if kind == 'integer' else '数值'}。"
    if "oneOf" in spec:
        choices = [
            f"{rule['const']:g}" if "const" in rule else f"{rule['minimum']:g}～{rule['maximum']:g}"
            for rule in spec["oneOf"]
        ]
        return f"“{label}”应为{'或'.join(choices)}{suffix}。"
    if "exclusiveMinimum" in spec:
        return f"“{label}”应大于 {spec['exclusiveMinimum']:g}，且不超过 {spec['maximum']:g}{suffix}。"
    message = f"“{label}”应在 {spec['minimum']:g}～{spec['maximum']:g}{suffix}之间"
    if "multipleOf" in spec:
        message += f"，且为 {spec['multipleOf']:g} 的整数倍"
    return message + "。"


def validate_parameters(specs: dict[str, Any], supplied: dict[str, Any] | None) -> dict[str, Any]:
    """按参数定义补齐默认值，并校验类型、有限性与取值范围。"""
    if supplied is None:
        supplied = {}
    if not isinstance(supplied, dict):
        raise AlgorithmError(
            "INVALID_PARAMETERS",
            "parameters 必须是字典",
            public_message="参数设置无效，请恢复默认参数后重试。",
        )

    unknown = set(supplied) - set(specs)
    if unknown:
        raise AlgorithmError(
            "INVALID_PARAMETERS",
            f"未知参数：{', '.join(map(str, unknown))}",
            public_message="参数中包含当前算法不支持的设置，请恢复默认参数后重试。",
        )

    result: dict[str, Any] = {}
    for name, spec in specs.items():
        if spec.get("required", False) and name not in supplied:
            raise AlgorithmError(
                "INVALID_PARAMETERS",
                f"必须显式提供 {name}：{spec['description']}",
                public_message=parameter_message(spec, missing=True),
            )
        value = supplied.get(name, spec["default"])
        kind = spec["type"]
        if kind in ("integer", "number"):
            valid = isinstance(value, Integral if kind == "integer" else Real) and not isinstance(
                value, (bool, np.bool_)
            )
            try:
                valid = valid and math.isfinite(value) and spec["minimum"] <= value <= spec["maximum"]
                if valid and "multipleOf" in spec:
                    ticks = value / spec["multipleOf"]
                    valid = math.isclose(ticks, round(ticks), abs_tol=1e-10, rel_tol=0)
                if "exclusiveMinimum" in spec:
                    valid = valid and value > spec["exclusiveMinimum"]
            except (OverflowError, TypeError, ValueError):
                valid = False
        elif kind == "boolean":
            valid = isinstance(value, bool)
        elif kind == "string":
            valid = isinstance(value, str) and value in spec["enum"]
        else:
            raise AlgorithmError("INVALID_MANIFEST", f"未知参数类型：{kind}")

        if valid and "oneOf" in spec:
            valid = (
                sum(
                    (value == rule["const"] if "const" in rule else rule["minimum"] <= value <= rule["maximum"])
                    for rule in spec["oneOf"]
                )
                == 1
            )
        if not valid:
            raise AlgorithmError(
                "INVALID_PARAMETERS",
                f"{name} 不符合类型或范围：{spec['description']}",
                public_message=parameter_message(spec, value),
            )
        result[name] = int(value) if kind == "integer" else float(value) if kind == "number" else value
    return result


def validate_result_spec(spec: dict[str, Any]) -> None:
    """校验清单中的命名数组输出与科研标量区间定义（named_arrays_v1 契约）。"""
    arrays = spec.get("outputs", {})
    scalars = spec.get("scalars", {})
    if (
        spec.get("result_contract") != "named_arrays_v1"
        or not isinstance(arrays, dict)
        or not 1 <= len(arrays) <= 8
        or spec.get("default_output") not in arrays
        or arrays[spec["default_output"]] != spec["output"]
        or spec["input"]["axes"] not in {"YX", "ZYX"}
        or spec.get("instance_output")
        or spec.get("stateful")
        or spec.get("file_execution", {"mode": "whole_array"}) != {"mode": "whole_array"}
    ):
        raise ValueError("Invalid named_arrays_v1 contract")

    for name, item in arrays.items():
        if "present_when" in item:
            condition = item["present_when"]
            if not isinstance(condition, dict) or not condition or name == spec["default_output"]:
                raise ValueError("Invalid conditional output")
            for key, value in condition.items():
                parameter = spec["parameters"].get(key, {})
                if not (
                    (parameter.get("type") == "boolean" and type(value) is bool)
                    or (parameter.get("type") == "string" and value in parameter["enum"])
                ):
                    raise ValueError("Invalid output parameter condition")

        rgb = (
            item.get("axes") == "YXC"
            and item.get("semantic") == "rgb_display"
            and item.get("dtype") == "uint8"
            and item.get("channels") == 3
            and spec["output"]["axes"] in {"YX", "YXC"}
        )
        spatial = item.get("axes") == ("YX" if spec["output"]["axes"] == "YXC" else spec["output"]["axes"])
        if (
            not NAME_PATTERN.fullmatch(name)
            or not (spatial or rgb)
            or item.get("dtype") not in {"same", "uint8", "uint16", "uint32", "float32"}
            or (item.get("dtype") == "same" and item.get("dtypes") != spec["input"]["dtypes"])
            or (item.get("dtype") != "same" and item.get("dtypes") != [item["dtype"]])
            or not item.get("semantic")
        ):
            raise ValueError("Invalid named array declaration")

    if not isinstance(scalars, dict) or len(scalars) > 64:
        raise ValueError("Invalid scalar declaration")
    for name, item in scalars.items():
        if (
            not NAME_PATTERN.fullmatch(name)
            or item.get("type") not in {"number", "integer"}
            or any(type(item.get(k)) not in {int, float} or not math.isfinite(item[k]) for k in ("minimum", "maximum"))
            or item["minimum"] > item["maximum"]
        ):
            raise ValueError("Invalid scalar range")


def validate_manifest(spec: dict[str, Any]) -> None:
    """校验单个算法的 `algorithm.json` 元数据清单完整性。"""
    if "aliases" in spec:
        raise ValueError("只接受当前算法 ID，不声明旧名称别名")
    if type(spec.get("vision_visible", False)) is not bool:
        raise ValueError("vision_visible 必须是布尔值 true/false")
    if spec.get("modality", "general") not in {"general", "label_free", "fluorescence"}:
        raise ValueError("modality 应为 general/label_free/fluorescence")
    if spec.get("method", "model" if spec["model_required"] else "classical") not in {"classical", "model"}:
        raise ValueError("method 应为 classical/model")
    lifecycle = spec.get("lifecycle", "resident")
    if lifecycle not in {"request", "resident"} or (spec["model_required"] and lifecycle != "resident"):
        raise ValueError("lifecycle 必须为 request/resident；模型只能显式驻留")
    if not isinstance(spec["name"], str) or not spec["name"].strip():
        raise ValueError("name 必须是非空业务名称")
    if not isinstance(spec["model_required"], bool) or spec["language"] not in {"python", "cpp"}:
        raise ValueError("language 或 model_required 无效")
    if "supported_devices" in spec and (
        not isinstance(spec["supported_devices"], list)
        or not spec["supported_devices"]
        or any(d not in {"cpu", "cuda"} for d in spec["supported_devices"])
    ):
        raise ValueError("supported_devices 必须显式声明 cpu / cuda")

    for direction in ("input", "output"):
        contract = spec[direction]
        if not isinstance(contract, dict) or contract.get("axes") not in {"YX", "ZYX"}:
            raise ValueError(f"{direction}.axes 仅支持 YX/ZYX")
        dtypes = contract.get("dtypes")
        supported = {"uint8", "uint16", "uint32", "float32"}
        if not isinstance(dtypes, list) or not dtypes or any(dtype not in supported for dtype in dtypes):
            raise ValueError(f"{direction}.dtypes 无效")
        shape = contract.get("min_shape", [1] * len(contract["axes"]))
        if len(shape) != len(contract["axes"]) or any(type(n) is not int or n < 1 for n in shape):
            raise ValueError(f"{direction}.min_shape 无效")

    if "result_contract" in spec:
        validate_result_spec(spec)
    output = spec["output"]
    if not spec["input"]["axes"].endswith(output["axes"]):
        raise ValueError("当前统一接口只支持同形输出或末尾空间轴投影")
    if output.get("dtype") not in ["same", *output["dtypes"]]:
        raise ValueError("output.dtype 应为 same 或输出 dtypes 中的一项")
    if output["dtype"] == "same" and not set(spec["input"]["dtypes"]) <= set(output["dtypes"]):
        raise ValueError("same 输出必须支持全部输入位深")

    parameters = spec["parameters"]
    if not isinstance(parameters, dict):
        raise ValueError("parameters 必须是对象")
    for name, definition in parameters.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or not isinstance(definition, dict):
            raise ValueError("参数名称或定义无效")
        for field in ("label", "description"):
            if not isinstance(definition.get(field), str) or not definition[field].strip():
                raise ValueError(f"参数 {name} 缺少 {field}")
        if definition.get("exposure") not in {"basic", "advanced", "system"}:
            raise ValueError(f"参数 {name} 缺少有效 exposure")
        if not isinstance(definition.get("required", False), bool):
            raise ValueError(f"参数 {name} 的 required 应为布尔值")
        kind = definition.get("type")
        if kind == "string":
            values = definition.get("enum")
            if not isinstance(values, list) or not values or any(not isinstance(v, str) for v in values):
                raise ValueError(f"参数 {name} 需要非空字符串 enum")
        elif kind in {"integer", "number"}:
            for bound in ("minimum", "maximum"):
                value = definition.get(bound)
                if type(value) not in {int, float} or not math.isfinite(value):
                    raise ValueError(f"参数 {name} 缺少有限 {bound}")
        elif kind != "boolean":
            raise ValueError(f"参数 {name} 的 type 无效")

    # 校验全部默认参数组合是否满足清单自身约束
    validate_parameters(parameters, {name: definition["default"] for name, definition in parameters.items()})


def validate_image(image: Any, spec: dict[str, Any], max_bytes: int | None = 512 * 1024 * 1024) -> None:
    """校验输入或输出 NumPy 数组的轴数、位深、最小尺寸、字节预算及数值有限性。"""
    axes = spec["axes"]
    if not isinstance(image, np.ndarray) or image.ndim != len(axes) or not image.size:
        raise AlgorithmError("INVALID_IMAGE", f"输入应为非空 {axes} 数组")
    if image.dtype.name not in spec["dtypes"] or not image.dtype.isnative:
        raise AlgorithmError("INVALID_IMAGE", f"仅支持本机字节序的 {spec['dtypes']}")
    if any(size < minimum for size, minimum in zip(image.shape, spec.get("min_shape", []), strict=False)):
        raise AlgorithmError("INVALID_IMAGE", f"尺寸至少为 {spec['min_shape']}")
    if max_bytes is not None and image.nbytes > max_bytes:
        raise AlgorithmError(
            "RESOURCE_LIMIT",
            f"算法数组超过 {max_bytes} bytes",
            error_type="ResourceLimitError",
            resource_context={
                "resource_kind": "array_budget",
                "estimated_working_bytes": int(image.nbytes),
                "limit_bytes": max_bytes,
                "sampled_at_unix": time.time(),
                "accuracy": "exact_array_size",
            },
        )
    if image.dtype.kind in "fc" and not spec.get("allow_nonfinite", False):
        if not np.isfinite(image).all():
            raise AlgorithmError("INVALID_IMAGE", "图像不能包含 NaN 或 Inf")


def validate_result(
    value: Any,
    spec: dict[str, Any],
    source: np.ndarray,
    max_bytes: int | None = None,
    parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """校验算法运行结果是否严格满足输出数组、标量指标与诊断字典契约。"""
    expected = {"outputs", "scalars", "diagnostics"}
    if not isinstance(value, dict) or set(value) != expected:
        raise AlgorithmError("INVALID_OUTPUT", "Expected outputs, scalars and diagnostics")

    arrays, scalars = value["outputs"], value["scalars"]
    parameters = parameters or {}
    expected_arrays = {
        key
        for key, port in spec["outputs"].items()
        if all(parameters.get(k) == v for k, v in port.get("present_when", {}).items())
    }
    if set(arrays) != expected_arrays or set(scalars) != set(spec["scalars"]):
        raise AlgorithmError("INVALID_OUTPUT", "Named outputs or scalars differ from manifest")

    for name, array in arrays.items():
        declaration = spec["outputs"][name]
        validate_image(array, declaration, max_bytes=max_bytes)
        dtype = str(source.dtype) if declaration["dtype"] == "same" else declaration["dtype"]
        if str(array.dtype) != dtype:
            raise AlgorithmError("INVALID_OUTPUT", f"Named output dtype mismatch: {name}")
        if spec["id"] == "tile_stitching":
            # 多视野拼接后的大画布空间尺寸必然大于等于单个原始视野
            if (
                array.ndim != len(declaration["axes"])
                or array.shape[-2] < source.shape[-2]
                or array.shape[-1] < source.shape[-1]
            ):
                raise AlgorithmError("INVALID_OUTPUT", f"Invalid stitched canvas shape for {name}: {array.shape}")
        else:
            expected_shape = source.shape[-len(declaration["axes"]) :]
            if array.shape != expected_shape:
                raise AlgorithmError("INVALID_OUTPUT", f"Named output shape mismatch for {name}: {array.shape}")

    for name, item in spec["scalars"].items():
        number = scalars[name]
        if (
            type(number) not in ({int} if item["type"] == "integer" else {int, float})
            or isinstance(number, bool)
            or not math.isfinite(number)
            or not item["minimum"] <= number <= item["maximum"]
        ):
            raise AlgorithmError("INVALID_OUTPUT", f"Invalid scientific scalar: {name}={number!r}")

    if not isinstance(value["diagnostics"], dict):
        raise AlgorithmError("INVALID_OUTPUT", "Invalid diagnostics")
    return deepcopy(value) | {"outputs": arrays}
