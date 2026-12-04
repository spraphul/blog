"""NumPy reference for BiDAF attention flow; no learned weights or results included."""
import numpy as np


def softmax(x, axis=-1):
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def attention_flow(context, query, weights, context_mask, query_mask):
    """Shapes: context (B,T,D), query (B,J,D), weights (3D,).

    Both masks are Boolean. Each example must contain at least one real token
    in both sequences. Returns the merged (B,T,4D) representation.
    """
    if not np.all(context_mask.any(axis=1)) or not np.all(query_mask.any(axis=1)):
        raise ValueError('Each sequence must contain a real token.')
    wc, wq, wi = np.split(weights, 3)
    scores = (
        np.einsum('btd,d->bt', context, wc)[..., None]
        + np.einsum('bjd,d->bj', query, wq)[:, None, :]
        + np.einsum('btd,bjd,d->btj', context, query, wi)
    )
    scores = np.where(query_mask[:, None, :], scores, -np.inf)
    c2q_weights = softmax(scores, axis=-1)
    c2q = np.einsum('btj,bjd->btd', c2q_weights, query)
    context_scores = np.max(scores, axis=-1)
    context_scores = np.where(context_mask, context_scores, -np.inf)
    q2c_weights = softmax(context_scores, axis=-1)
    summary = np.einsum('bt,btd->bd', q2c_weights, context)
    q2c = np.broadcast_to(summary[:, None, :], context.shape)
    merged = np.concatenate(
        [context, c2q, context * c2q, context * q2c], axis=-1
    )
    return np.where(context_mask[..., None], merged, 0)


if __name__ == '__main__':
    # Zero similarity weights have an analytic uniform-attention solution.
    c = np.array([[[1., 2.], [3., 4.], [99., 99.]]])
    q = np.array([[[2., 0.], [4., 2.], [1000., -1000.]]])
    mask = np.array([[True, True, False]])
    output = attention_flow(c, q, np.zeros(6), mask, mask)
    expected = np.concatenate([c[0, :2], np.array([[3., 1.], [3., 1.]]),
                               c[0, :2] * [3., 1.], c[0, :2] * [2., 3.]], axis=-1)
    np.testing.assert_allclose(output[0, :2], expected)
    np.testing.assert_array_equal(output[0, 2], np.zeros(8))
    assert output.shape == (1, 3, 8)
    print('Uniform-attention and padding checks passed.')
