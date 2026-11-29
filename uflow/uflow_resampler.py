
# coding=utf-8
# Copyright 2026 The Google Research Authors.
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

"""Functions for resampling images."""

import tensorflow as tf


def safe_gather_nd(params, indices):
  """Gather slices from params, returning zeros for out-of-bound indices."""
  params_shape = tf.shape(params)
  indices_shape = tf.shape(indices)
  slice_dimensions = indices_shape[-1]

  max_index = params_shape[:slice_dimensions] - 1
  min_index = tf.zeros_like(max_index, dtype=tf.int32)

  clipped_indices = tf.clip_by_value(indices, min_index, max_index)

  mask = tf.reduce_all(
      tf.logical_and(indices >= min_index, indices <= max_index), -1)
  mask = tf.expand_dims(mask, -1)

  return (tf.cast(mask, dtype=params.dtype) *
          tf.gather_nd(params, clipped_indices))


def resampler(data, warp, name='resampler'):
  """Resamples input data at user defined coordinates."""
  data = tf.convert_to_tensor(data)
  warp = tf.convert_to_tensor(warp)
  with tf.name_scope(name + '/unstack_warp'):
    warp_x, warp_y = tf.unstack(warp, axis=-1)
  return resampler_with_unstacked_warp(data, warp_x, warp_y, name=name)


def resampler_with_unstacked_warp(data,
                                  warp_x,
                                  warp_y,
                                  safe=True,
                                  name='resampler'):
  """Resamples input data at user defined coordinates."""

  with tf.name_scope(name):
    warp_x = tf.convert_to_tensor(warp_x)
    warp_y = tf.convert_to_tensor(warp_y)
    data = tf.convert_to_tensor(data)

    if not warp_x.shape.is_compatible_with(warp_y.shape):
      raise ValueError(
          'warp_x and warp_y are of incompatible shapes: %s vs %s ' %
          (str(warp_x.shape), str(warp_y.shape)))

    # Check batch dimensions at runtime instead of using static shapes.
    batch_check = tf.debugging.assert_equal(
        tf.shape(warp_x)[0],
        tf.shape(data)[0],
        message="warp_x and data must have the same batch size"
    )

    with tf.control_dependencies([batch_check]):
      warp_x = tf.identity(warp_x)
      warp_y = tf.identity(warp_y)
      data = tf.identity(data)

    warp_shape = tf.shape(warp_x)

    # Compute the four points closest to warp with integer value.
    warp_floor_x = tf.math.floor(warp_x)
    warp_floor_y = tf.math.floor(warp_y)

    # Compute the weight for each point.
    right_warp_weight = warp_x - warp_floor_x
    down_warp_weight = warp_y - warp_floor_y

    warp_floor_x = tf.cast(warp_floor_x, tf.int32)
    warp_floor_y = tf.cast(warp_floor_y, tf.int32)
    warp_ceil_x = tf.cast(tf.math.ceil(warp_x), tf.int32)
    warp_ceil_y = tf.cast(tf.math.ceil(warp_y), tf.int32)

    left_warp_weight = tf.subtract(
        tf.convert_to_tensor(1.0, right_warp_weight.dtype),
        right_warp_weight)
    up_warp_weight = tf.subtract(
        tf.convert_to_tensor(1.0, down_warp_weight.dtype),
        down_warp_weight)

    # Extend warps with the batch index.
    warp_batch_shape = tf.concat(
        [warp_shape[0:1], tf.ones_like(warp_shape[1:])], 0)

    warp_batch = tf.reshape(
        tf.range(warp_shape[0], dtype=tf.int32), warp_batch_shape)

    # Broadcast to match shape.
    warp_batch += tf.zeros_like(warp_y, dtype=tf.int32)
    left_warp_weight = tf.expand_dims(left_warp_weight, axis=-1)
    down_warp_weight = tf.expand_dims(down_warp_weight, axis=-1)
    up_warp_weight = tf.expand_dims(up_warp_weight, axis=-1)
    right_warp_weight = tf.expand_dims(right_warp_weight, axis=-1)

    up_left_warp = tf.stack(
        [warp_batch, warp_floor_y, warp_floor_x], axis=-1)
    up_right_warp = tf.stack(
        [warp_batch, warp_floor_y, warp_ceil_x], axis=-1)
    down_left_warp = tf.stack(
        [warp_batch, warp_ceil_y, warp_floor_x], axis=-1)
    down_right_warp = tf.stack(
        [warp_batch, warp_ceil_y, warp_ceil_x], axis=-1)

    def gather_nd(params, indices):
      return (safe_gather_nd if safe else tf.gather_nd)(params, indices)

    # Gather data and take weighted average to get resampled result.
    result = (
        (gather_nd(data, up_left_warp) * left_warp_weight +
         gather_nd(data, up_right_warp) * right_warp_weight) * up_warp_weight +
        (gather_nd(data, down_left_warp) * left_warp_weight +
         gather_nd(data, down_right_warp) * right_warp_weight) *
        down_warp_weight)

    result_shape = (
        warp_x.get_shape().as_list() + data.get_shape().as_list()[-1:])
    result.set_shape(result_shape)
    return result
