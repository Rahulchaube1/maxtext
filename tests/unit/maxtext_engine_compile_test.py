# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for `maxtext_engine_compile`."""

import sys
from unittest import mock

from absl.testing import absltest
from flax import nnx
import jax
import jax.numpy as jnp
from maxtext.configs import pyconfig
from maxtext.training_engine import engine_types
from maxtext.training_engine import maxtext_engine_compile
from maxtext.utils import maxtext_utils
from maxtext.utils import model_creation_utils
from maxtext.utils import train_utils
from tests.utils.test_helpers import get_test_config_path
import optax


class _DummyNNXModel(nnx.Module):

  def __init__(self):
    self.weights = nnx.Param(jnp.array([1.0, 2.0]))


class MaxTextEngineCompileTest(absltest.TestCase):
  """Tests `AbstractMaxTextEngine` ahead-of-time kernel compilation."""

  def test_abstract_maxtext_engine_compiles_without_rl_deps(self):
    """`AbstractMaxTextEngine` traces and compiles kernels without loading Tunix or RL modules."""
    config = pyconfig.initialize(
        [None, get_test_config_path()],
        run_name="xaot_compile_test",
        base_output_directory=self.create_tempdir().full_path,
        skip_jax_distributed_system=True,
        enable_checkpointing=False,
    )
    mesh = jax.sharding.Mesh(
        maxtext_utils.create_device_mesh(config),
        config.mesh_axes,
    )
    self.enterContext(
        mock.patch.object(
            train_utils,
            "create_training_optimizer",
            return_value=(lambda step: jnp.array(0.001), optax.sgd(0.01)),
        )
    )
    self.enterContext(
        mock.patch.object(
            model_creation_utils,
            "create_nnx_abstract_model",
            return_value=(None, nnx.eval_shape(_DummyNNXModel)),
        )
    )

    engine = maxtext_engine_compile.AbstractMaxTextEngine(config, mesh)
    engine.with_loss_fn(
        lambda model, *_args, **_kwargs: engine_types.WeightedMetric(
            unreduced_sum=jnp.sum(model.weights[...]),
            denominator=jnp.array(1.0),
        )
    )
    compiled = engine.compile_kernels({"inputs": jax.ShapeDtypeStruct((2, 2), jnp.float32)})
    self.assertEqual(tuple(compiled.keys()), engine_types.KERNEL_NAMES)
    self.assertNotIn("tunix", sys.modules)
    self.assertNotIn("vllm", sys.modules)
    self.assertFalse(any(m.endswith((".rl_engine", ".grpo_engine_compile")) for m in sys.modules))


if __name__ == "__main__":
  absltest.main()
