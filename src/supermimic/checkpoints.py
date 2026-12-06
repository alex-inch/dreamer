"""Save and restore SuperMimic model checkpoints via Orbax."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, TypedDict

import orbax.checkpoint as ocp
from flax import nnx

from supermimic.wm import Actor, Critic, SuperMimicConfig, SuperMimicWM


class SuperMimicModels(TypedDict):
    world_model: SuperMimicWM
    actor: Actor
    critic: Critic

_TUPLE_FIELDS = frozenset(
    {
        "dynamics_hidden_dims",
        "head_hidden_dims",
        "actor_hidden_dims",
        "critic_hidden_dims",
        "action_low",
        "action_high",
    }
)


def save_checkpoint(
    directory: str | Path,
    models: dict[str, nnx.Module],
    config: SuperMimicConfig,
    metadata: dict[str, Any],
) -> None:
    """Persist world model, actor, and critic weights alongside config and metadata."""
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    state = {name: nnx.state(model) for name, model in models.items()}

    with ocp.StandardCheckpointer() as checkpointer:
        checkpointer.save(directory / "models", state)
        checkpointer.wait_until_finished()

    information = {"model_config": asdict(config), **metadata}
    (directory / "metadata.json").write_text(json.dumps(information, indent=2))


def load_checkpoint(
    directory: str | Path,
) -> tuple[SuperMimicModels, dict[str, Any]]:
    """Restore saved SuperMimic models and metadata from `directory`."""
    directory = Path(directory).resolve()
    metadata = json.loads((directory / "metadata.json").read_text())
    raw_cfg = dict(metadata["model_config"])
    for key in _TUPLE_FIELDS:
        if key in raw_cfg and isinstance(raw_cfg[key], list):
            raw_cfg[key] = tuple(raw_cfg[key])
    config = SuperMimicConfig(**raw_cfg)

    models: SuperMimicModels = {
        "world_model": SuperMimicWM(config, rngs=nnx.Rngs(0)),
        "actor": Actor(config, rngs=nnx.Rngs(1)),
        "critic": Critic(config, rngs=nnx.Rngs(2)),
    }
    state = {name: nnx.state(model) for name, model in models.items()}
    with ocp.StandardCheckpointer() as checkpointer:
        restored = checkpointer.restore(directory / "models", target=state)

    nnx.update(models["world_model"], restored["world_model"])
    nnx.update(models["actor"], restored["actor"])
    nnx.update(models["critic"], restored["critic"])
    return models, metadata
