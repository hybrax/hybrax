# Customization

> Every hook Hybrax looks for, what it does, when it fires, and what happens if you
> omit it.

## How discovery works

`custom.py` is a plain Python module. Hybrax looks up each hook **by name**, with an
ordinary attribute lookup. There is no registration, no decorator and no base class for
the file itself.

:::{admonition} A misspelled name is silent
:class: danger
`build_reaction_modul` is not an error. It is a hook that does not exist, which means the
default is used and your code never runs.

Every `prepare`, `train` and `loo` run does log which hooks it found, at startup:
`<stage> hooks detected: ...` and `<stage> hooks default: ...`. Nothing *raises*, but the
evidence is right there if you check it. If an edit to `custom.py` appears to have had no
effect, check that line before anything else. This is the single most common cause of "my
custom module isn't doing anything". `hybrax train --config train-config.json --dry-run`
prints the `train` lines (and the resulting model) without training.
:::

## The ten hooks

| Hook | Stage | Returns | If omitted |
|---|---|---|---|
| [`transform_process_collection`](prepare.md#hook-transform_process_collection) | prepare | the collection | no-op |
| `augment_state_values` | prepare | an array of values | no-op |
| [`transform_augmented_child`](prepare.md#hook-transform_augmented_child) | prepare | one augmented child | no-op |
| [`transform_augmented_process_collection`](prepare.md#hook-transform_augmented_process_collection) | prepare | the collection | no-op |
| [`estimate_all_scales`](scaling.md#the-hook) | train setup | `EstimatedScales` | **every scale is 1.0** |
| [`build_reaction_module`](reaction_module.md#the-hook) | train setup | `RateModule` | `DefaultReactionModule` (2-layer MLP) |
| [`build_loss_module`](loss_module.md#the-hook) | train setup | `UserLossModule` | `DefaultLossModule` (per-target MSE) |
| [`build_learning_rate`](train.md#hook-build_learning_rate) | train setup | `float` or `optax.Schedule` | constant `train.learning_rate` |
| [`build_optimizer`](train.md#hook-build_optimizer) | train setup | `optax.GradientTransformation` | clip + adam/sgd |
| [`build_solver`](train.md#hook-build_solver) | train and prediction setup | `diffrax.AbstractSolver` instance | `diffrax.Tsit5()` |

**Prepare order:** `prepare.process_rename_map` → `transform_process_collection` →
augmentation, which calls `augment_state_values` and then
`transform_augmented_child` once per finished child →
`transform_augmented_process_collection`.

**Setup order:** `estimate_all_scales` → `build_reaction_module` →
`build_loss_module` → `build_learning_rate` → `build_optimizer`.

That ordering is why scales arrive at the reaction module as `**scale_kwargs`: they
already exist by the time it is built.

**Type-checked:** `transform_process_collection`, `transform_augmented_child`,
`transform_augmented_process_collection`, `estimate_all_scales`,
`build_reaction_module`, `build_loss_module` and `build_solver` raise `TypeError` if
they return the wrong type. `augment_state_values` raises `ValueError` for a wrong
shape or non-finite values. `build_learning_rate` and `build_optimizer` are not
checked.

## Signatures

```python
def transform_process_collection(collection, config): ...
    # -> collection.  Must RETURN it, even after changing it in place.

def augment_state_values(*, parent_name, child_name, state_name,
                         times, base_values, augmented_values, config): ...
    # -> ndarray of values for this synthetic child's state.  Called for every
    #    state whose values augmentation sets, also for those without noise.

def transform_augmented_child(*, child, parent, config): ...
    # -> the child, after changing it in place.  Called once per augmented
    #    child, with the parent it came from (read-only).

def transform_augmented_process_collection(collection, config): ...
    # -> collection, parents plus augmented children.  Runs even without
    #    prepare.augmentation.  Must RETURN it, even after changing it in place.

def estimate_all_scales(runtime_data, target_names, config): ...
    # -> EstimatedScales.  runtime_data is a RuntimeDataContext: collection-free
    #    numeric traces (raw_state_trace, initial_volume, ...) plus
    #    runtime_data.controls_store, always available, no separate argument needed.

def build_reaction_module(*, target_names, process_names, config, seed,
                          training_parent_collection, **scale_kwargs): ...
    # -> RateModule.  training_parent_collection is the BioProcessCollection
    #    used for training; build_rhs_ode(process) on one of its processes gives you
    #    layout. The resolved EstimatedScales fields arrive separately, unpacked
    #    into **scale_kwargs.

def build_loss_module(*, target_names, process_names, config, seed,
                      training_parent_collection): ...
    # -> UserLossModule

def build_learning_rate(custom_cfg, train_cfg, total_updates): ...
    # -> float | optax.Schedule

def build_optimizer(custom_cfg, train_cfg): ...
    # -> optax.GradientTransformation

def build_solver(config): ...
    # -> diffrax.AbstractSolver instance, also rebuilt for saved-model prediction
```

## Three things that are not `get_hook` hooks

**`get_custom_config(raw_custom, config)`** runs *before* every hook. Whatever it returns
becomes `config.custom` everywhere. Define it to get a validated config object instead of
the permissive default:

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class MyConfig:
    hidden_width: int = 32

def get_custom_config(raw_custom, config):
    return MyConfig(**raw_custom)
```

**`CONFIG` / `get_config()`**: a module-level dict, or a function returning one, merged
into the config. `get_config()` wins if both exist.

**`dense_grid_n`** is a *property on your loss module*, not a hook, but it behaves like
an extension point: declaring it makes the trainer populate every `dense_*` field on
`LossInputs`. See [The Loss Module](loss_module.md#the-dense-grid).

## A minimal complete `custom.py`

The two hooks that matter most, for a batch process with no feeds:

```python
import equinox as eqx, jax, jax.numpy as jnp, numpy as np
from hybrax.train import (EstimatedScales, ReactionOutputs,
                      RateModule, trainable_field)

class MyModule(RateModule):
    mlp: eqx.nn.MLP = trainable_field()

    def __init__(self, *, key, **scale_kwargs):
        super().__init__(**scale_kwargs)
        self.mlp = eqx.nn.MLP(in_size=self.n_modeled_RMCs,
                              out_size=self.n_modeled_ReactionOde_rates,
                              width_size=16, depth=2, key=key)

    def __call__(self, t, inputs):
        del t
        return ReactionOutputs(
            SCL_modeled_ReactionOde_rates=self.mlp(inputs.SCL_modeled_RMCs),
            SCL_modeled_Inflows_rates=jnp.zeros(self.n_modeled_Inflows),
            SCL_modeled_Outflows_rates=jnp.zeros(self.n_modeled_Outflows),
        )

def build_reaction_module(*, seed, **kwargs):
    return MyModule(key=jax.random.key(seed),
                    **{k: v for k, v in kwargs.items() if k.startswith("SCALE_")})

def estimate_all_scales(runtime_data, target_names, config):
    ...   # see the Scaling page: this one is worth writing properly
```

A runnable version, with the scale hook filled in, is in
[Tutorial 4](../tutorials/04_your_first_custom_py.md).

## Gotchas

- **`custom.py` is copied into the run directory** and is part of the model. Reconstruction
  re-runs your hooks, so a run directory without it cannot be loaded.
- **`custom.py` must be self-contained.** Only `custom.py` itself is saved alongside
  the model in each checkpoint, so it has to contain all the helpers it uses. Do not
  import other files from its folder. Loading a `custom.py` raises `ValueError` if
  one of its `import` statements, anywhere in the file including inside a hook,
  loads a file from its own folder or below, including a package installed in
  editable mode from there. This catches the common mistake; it does not see
  imports made by other packages or built at runtime.
- **A missing `custom_py` *path*** is a `FileNotFoundError`; a missing *hook inside* it is
  silent. Two very different failure modes.
- **Treat hook arguments as read-only.** Hooks must not modify the objects they receive:
  collections, `runtime_data`, controls metadata, arrays. Four exceptions.
  `transform_process_collection` and `transform_augmented_process_collection` get
  prepare's own working collection and may change it in place, but must still return
  it. `transform_augmented_child` gets the child it may change and must return, plus
  the parent, which stays read-only.
  `augment_state_values` gets copies of its arrays.
- **`config` is shared within one model, not across models.** The hooks of one `train`
  run receive the same `config` object, so one hook can leave state on `config.custom`
  for a later one. Each LOO fold and each ensemble model gets its own copy, so nothing
  a hook stores there reaches another fold or model. The `hybrax loo` command runs
  `estimate_all_scales` in a separate process from the fold's other hooks, so there
  state it leaves on `config` does not reach them.

## See also

- [Configuration](config.md): how `custom_py` and `custom` are wired in.
- [The Reaction Module](reaction_module.md) · [Scaling](scaling.md) ·
  [The Loss Module](loss_module.md): the hooks that do the work.
- [Silent failures](../troubleshooting/silent_failures.md).
