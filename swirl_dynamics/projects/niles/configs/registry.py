# Copyright 2026 The swirl_dynamics Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Lightweight registry for named NiLES `ml_collections.ConfigDict` presets."""

from collections.abc import Callable, MutableMapping
from typing import Any

import ml_collections

ConfigFactory = Callable[[], ml_collections.ConfigDict]

_CONFIG_REGISTRY: dict[str, ConfigFactory] = {}


def register_config(
    name: str,
) -> Callable[[ConfigFactory], ConfigFactory]:
  """Decorator registering a `ConfigDict` factory under `name`.

  Args:
    name: Unique string identifier for the preset (e.g. `"kolmogorov_re20k"`).

  Returns:
    Decorator registering and returning the factory callable unchanged.

  Raises:
    ValueError: If `name` is empty or already registered to a different factory.
  """
  if not name:
    raise ValueError("Config name must be non-empty.")

  def _decorator(fn: ConfigFactory) -> ConfigFactory:
    if name in _CONFIG_REGISTRY and _CONFIG_REGISTRY[name] is not fn:
      raise ValueError(f"Config {name!r} is already registered.")
    _CONFIG_REGISTRY[name] = fn
    return fn

  return _decorator


def list_configs() -> tuple[str, ...]:
  """Returns sorted names of all registered NiLES configuration presets."""
  return tuple(sorted(_CONFIG_REGISTRY))


def get_config(name: str, **overrides: Any) -> ml_collections.ConfigDict:
  """Instantiates a registered `ConfigDict` preset with optional dot overrides.

  Args:
    name: Registered preset name (see `list_configs()`).
    **overrides: Optional dotted or top-level field overrides applied to the
      returned `ConfigDict` (e.g. `seed=42`).

  Returns:
    A fresh `ml_collections.ConfigDict` copy for the requested preset.

  Raises:
    KeyError: If `name` is not registered, or if any override key path does not
      resolve to an existing field in the configuration.
  """
  if name not in _CONFIG_REGISTRY:
    raise KeyError(
        f"Unknown NiLES config {name!r}. Available: {list_configs()}."
    )
  cfg = _CONFIG_REGISTRY[name]()
  for key, value in overrides.items():
    parts = key.split(".")
    target: Any = cfg
    for part in parts[:-1]:
      if (
          not isinstance(target, (ml_collections.ConfigDict, MutableMapping))
          or part not in target
      ):
        raise KeyError(
            f"Unknown override key {key!r} for NiLES config {name!r}."
        )
      target = target[part]
    if (
        not isinstance(target, (ml_collections.ConfigDict, MutableMapping))
        or parts[-1] not in target
    ):
      raise KeyError(f"Unknown override key {key!r} for NiLES config {name!r}.")
    target[parts[-1]] = value
  return cfg
