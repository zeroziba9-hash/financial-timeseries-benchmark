import math

# RNN one-step example
# h_t = tanh(Wx * x_t + Wh * h_{t-1} + b)
# o_t = Wo * h_t + bo
# We'll compute d(o_t)/d(Wh) with chain rule and compare to numerical gradient.


def tanh(x: float) -> float:
    return math.tanh(x)


def dtanh(x: float) -> float:
    t = math.tanh(x)
    return 1.0 - t * t


# Inputs (toy values)
x_t = 0.8
h_prev = 0.3

# Parameters
Wx = 0.5
Wh = 0.9  # think of this as w22 (recurrent weight)
b = -0.1
Wo = 1.2
bo = 0.05

# Forward
h_in = Wx * x_t + Wh * h_prev + b
h_t = tanh(h_in)
o_t = Wo * h_t + bo

# Chain rule:
# d(o_t)/d(Wh) = d(o_t)/d(h_t) * d(h_t)/d(h_in) * d(h_in)/d(Wh)
do_dht = Wo
dht_dhin = dtanh(h_in)
dhin_dWh = h_prev
chain_grad = do_dht * dht_dhin * dhin_dWh

# Numerical gradient (finite difference)
eps = 1e-6
Wh_plus = Wh + eps
Wh_minus = Wh - eps

h_in_plus = Wx * x_t + Wh_plus * h_prev + b
h_t_plus = tanh(h_in_plus)
o_t_plus = Wo * h_t_plus + bo

h_in_minus = Wx * x_t + Wh_minus * h_prev + b
h_t_minus = tanh(h_in_minus)
o_t_minus = Wo * h_t_minus + bo

num_grad = (o_t_plus - o_t_minus) / (2 * eps)

print("=== RNN one-step chain rule demo ===")
print(f"h_in   = {h_in:.6f}")
print(f"h_t    = {h_t:.6f}")
print(f"o_t    = {o_t:.6f}")
print()
print(f"chain-rule grad d(o_t)/d(Wh) = {chain_grad:.10f}")
print(f"numeric    grad d(o_t)/d(Wh) = {num_grad:.10f}")
print(f"abs diff                      = {abs(chain_grad - num_grad):.10e}")


# Optional: tiny unrolled sequence (3 steps) to show recurrence usage
print("\n=== 3-step unroll (same weights reused) ===")
xs = [0.8, -0.4, 0.2]
h = 0.0
for t, x in enumerate(xs, start=1):
    h_in_t = Wx * x + Wh * h + b
    h = tanh(h_in_t)
    o = Wo * h + bo
    print(f"t={t}: x={x:+.2f}, h={h:+.6f}, o={o:+.6f}")
