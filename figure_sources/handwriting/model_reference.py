"""Illustrative TensorFlow/Keras MDN model; no trained checkpoint is provided.

The repository does not include the historical training data. Syntax can be
checked independently; running training requires a compatible TensorFlow setup.
"""
import math
import tensorflow as tf


def build_model(nmix=2):
    inputs = tf.keras.Input(shape=(None, 3))
    hidden = tf.keras.layers.LSTM(400, return_sequences=True)(inputs)
    hidden = tf.keras.layers.LSTM(400, return_sequences=True)(hidden)
    raw = tf.keras.layers.Dense(6 * nmix + 1)(hidden)
    return tf.keras.Model(inputs, raw)


def mixture_loss(nmix=2):
    def loss(y_true, raw):
        # Both tensors preserve batch and time axes. Targets are [b, dx, dy].
        e_logit = raw[..., 0]
        pi, mux, muy, logsx, logsy, corr = tf.split(raw[..., 1:], 6, axis=-1)
        logsx = tf.clip_by_value(logsx, -7., 7.)
        logsy = tf.clip_by_value(logsy, -7., 7.)
        rho = tf.clip_by_value(tf.tanh(corr), -.999, .999)
        zx = (y_true[..., 1:2] - mux) * tf.exp(-logsx)
        zy = (y_true[..., 2:3] - muy) * tf.exp(-logsy)
        one_minus_rho2 = 1. - tf.square(rho)
        z = (tf.square(zx) + tf.square(zy) - 2. * rho * zx * zy)
        log_normal = (-math.log(2. * math.pi) - logsx - logsy
                      - .5 * tf.math.log(one_minus_rho2)
                      - z / (2. * one_minus_rho2))
        log_xy = tf.reduce_logsumexp(
            tf.nn.log_softmax(pi, axis=-1) + log_normal, axis=-1)
        pen_loss = tf.nn.sigmoid_cross_entropy_with_logits(
            labels=y_true[..., 0], logits=e_logit)
        return -log_xy + pen_loss  # Shape (batch, time); mask padded positions.
    return loss
