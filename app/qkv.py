"""Qwen projections before rotary position encoding."""


from .quantization import Int8Linear


def project(x, layer):

    if isinstance(layer, Int8Linear):
        return layer(x)
    # Each row of the trained weight matrix produces one output feature.
    output = x @ layer.weight.T
    if layer.bias is not None:
        output = output + layer.bias
    return output
def project_qkv(x, attention):
    query = project(x, attention.q_proj)
    key = project(x, attention.k_proj)
    value = project(x, attention.v_proj)
    return query, key, value

def split_heads(projected, num_heads):
    batch, tokens, width = projected.shape
    if num_heads <= 0 or width % num_heads != 0:
        raise ValueError("Projection width must divide evenly across positive heads")
    head_dim = width // num_heads
    grouped = projected.reshape(batch, tokens, num_heads, head_dim)
    return grouped.transpose(1, 2)
