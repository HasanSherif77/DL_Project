"""YAML config loading with inheritance (``base:``), dotted overrides and attribute access.

Example
-------
>>> cfg = load_config("configs/cls_resnet18.yaml", overrides=["train.lr=0.0003"])
>>> cfg.train.lr
0.0003
"""
from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

# PyYAML (YAML 1.1) reads "1e-3" as a *string*. We turn such strings into floats so that
# teammates can write learning rates the natural way.
_SCI_RE = re.compile(r"^[+-]?\d+(\.\d*)?[eE][+-]?\d+$")


class AttrDict(dict):
    """A dict that also allows attribute access: ``cfg.train.lr == cfg["train"]["lr"]``."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = _wrap(value)

    def to_dict(self) -> dict:
        return to_plain(self)


def _wrap(obj: Any) -> Any:
    if isinstance(obj, AttrDict):
        return obj
    if isinstance(obj, Mapping):
        return AttrDict({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v) for v in obj]
    return obj


def to_plain(obj: Any) -> Any:
    """Recursively convert AttrDict/tuples back to plain dict/list (YAML/JSON friendly)."""
    if isinstance(obj, Mapping):
        return {k: to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    return obj


def deep_merge(base: Mapping, new: Mapping) -> dict:
    """Return a new dict where ``new`` is recursively merged on top of ``base``."""
    out = copy.deepcopy(dict(base))
    for key, value in new.items():
        if key in out and isinstance(out[key], Mapping) and isinstance(value, Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _coerce(obj: Any) -> Any:
    if isinstance(obj, str) and _SCI_RE.match(obj.strip()):
        return float(obj)
    if isinstance(obj, Mapping):
        return {k: _coerce(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_coerce(v) for v in obj]
    return obj


def _load_raw(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    base = data.pop("base", None)
    if base:
        base_path = (path.parent / base).resolve()
        data = deep_merge(_load_raw(base_path), data)
    return data


def parse_value(text: str) -> Any:
    """Parse a command line override value: int, float, bool, null, list/dict or string."""
    low = text.strip().lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("null", "none", "~"):
        return None
    for caster in (int, float):
        try:
            return caster(text)
        except ValueError:
            pass
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def set_path(cfg: dict, path: str, value: Any) -> None:
    """Set ``cfg['a']['b']['c'] = value`` from the dotted path ``'a.b.c'`` (creates levels)."""
    keys = path.split(".")
    node = cfg
    for key in keys[:-1]:
        if key not in node or not isinstance(node[key], Mapping):
            node[key] = AttrDict() if isinstance(node, AttrDict) else {}
        node = node[key]
    node[keys[-1]] = _wrap(value) if isinstance(node, AttrDict) else value


def get_path(cfg: Mapping, path: str, default: Any = None) -> Any:
    node: Any = cfg
    for key in path.split("."):
        if not isinstance(node, Mapping) or key not in node:
            return default
        node = node[key]
    return node


def apply_overrides(cfg: dict, overrides: Iterable[str] | None) -> dict:
    """Apply ``key.sub=value`` strings to ``cfg`` in place."""
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override '{item}' must look like key.subkey=value")
        key, value = item.split("=", 1)
        set_path(cfg, key.strip(), parse_value(value))
    return cfg


def load_config(path: str | Path, overrides: Iterable[str] | None = None) -> AttrDict:
    """Load a YAML config (following ``base:`` inheritance) and apply dotted overrides."""
    raw = _coerce(_load_raw(Path(path).resolve()))
    cfg = _wrap(raw)
    apply_overrides(cfg, overrides)
    return cfg


def save_config(cfg: Mapping, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(to_plain(cfg), handle, sort_keys=False)


def flatten_dict(d: Mapping, prefix: str = "") -> dict:
    """{'a': {'b': 1}} -> {'a.b': 1}. Lists are kept as values."""
    flat: dict = {}
    for key, value in d.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flat.update(flatten_dict(value, name))
        else:
            flat[name] = value
    return flat
