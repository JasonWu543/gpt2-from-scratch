import math

def lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
):
    if it > cosine_cycle_iters:
        return min_learning_rate

    if it < warmup_iters:
        return max_learning_rate / warmup_iters * it

    if warmup_iters <= it <= cosine_cycle_iters:
        cosine_param = math.cos(math.pi / (cosine_cycle_iters - warmup_iters) * (it - warmup_iters))
        return min_learning_rate + 0.5 * (max_learning_rate - min_learning_rate) * (1 + cosine_param)
