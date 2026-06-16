# Fuse simple elementwise ops into the producing kernel epilogue:
# ReLU: acc = tl.maximum(acc, 0.0)
# abs: acc = tl.abs(acc)
# clamp min/max: acc = tl.minimum(tl.maximum(acc, min_value), max_value)
# tanh: acc = 2.0 / (1.0 + tl.exp(-2.0 * acc)) - 1.0
