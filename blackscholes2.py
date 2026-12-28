import math
import random


def norm_cdf(x):
    # N(x): probability that a standard normal variable is <= x
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def black_scholes(S, K, T, r, sigma, option_type):
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)

    if option_type == "call":
        return S * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)
    return K * math.exp(-r * T) * norm_cdf(-d2) - S * norm_cdf(-d1)


def payoff(ST, K, option_type):
    return max(ST - K, 0) if option_type == "call" else max(K - ST, 0)


def monte_carlo(S, K, T, r, sigma, option_type, n=100000, antithetic=False):
    """Returns (price, standard_error).

    With antithetic=True, each draw z is paired with -z and the two payoffs
    are averaged, so n counts pairs (2n simulated prices in total).
    """
    drift = (r - 0.5 * sigma ** 2) * T
    vol = sigma * math.sqrt(T)
    payoffs = []

    for _ in range(n):
        z = random.gauss(0, 1)
        p = payoff(S * math.exp(drift + vol * z), K, option_type)
        if antithetic:
            p = 0.5 * (p + payoff(S * math.exp(drift - vol * z), K, option_type))
        payoffs.append(p)

    mean = sum(payoffs) / n
    variance = sum((p - mean) ** 2 for p in payoffs) / (n - 1)
    discount = math.exp(-r * T)
    return discount * mean, discount * math.sqrt(variance / n)


def convergence_table(S, K, T, r, sigma, option_type):
    exact = black_scholes(S, K, T, r, sigma, option_type)
    print(f"\nConvergence (exact Black-Scholes = {exact:.4f})")
    print(f"{'n':>10} {'MC price':>10} {'std error':>10} {'abs error':>10}")
    for n in (1_000, 10_000, 100_000, 1_000_000):
        price, se = monte_carlo(S, K, T, r, sigma, option_type, n)
        print(f"{n:>10,} {price:>10.4f} {se:>10.4f} {abs(price - exact):>10.4f}")


def antithetic_comparison(S, K, T, r, sigma, option_type, n=100000):
    # Same number of simulated prices for both: n plain vs n/2 pairs.
    _, se_plain = monte_carlo(S, K, T, r, sigma, option_type, n)
    _, se_anti = monte_carlo(S, K, T, r, sigma, option_type, n // 2, antithetic=True)
    print(f"\nSame {n:,} simulated prices:")
    print(f"  plain      std error: {se_plain:.4f}")
    print(f"  antithetic std error: {se_anti:.4f}  ({se_plain / se_anti:.1f}x smaller)")


def ask_float(prompt):
    return float(input(prompt))


def main():
    S = ask_float("Stock price (S): ")
    K = ask_float("Strike price (K): ")
    T = ask_float("Time to expiry in years (T): ")
    r = ask_float("Risk-free rate, e.g. 0.05 for 5% (r): ")
    sigma = ask_float("Volatility, e.g. 0.2 for 20% (sigma): ")
    option_type = input("call or put: ").strip().lower()

    if option_type not in ("call", "put"):
        raise SystemExit("Option type must be 'call' or 'put'.")
    if min(S, K, T, sigma) <= 0:
        raise SystemExit("S, K, T and sigma must be positive.")

    bs = black_scholes(S, K, T, r, sigma, option_type)
    mc, se = monte_carlo(S, K, T, r, sigma, option_type)
    print(f"\nBlack-Scholes price: {bs:.4f}")
    print(f"Monte Carlo price:   {mc:.4f} +/- {se:.4f}  (1 standard error)")

    convergence_table(S, K, T, r, sigma, option_type)
    antithetic_comparison(S, K, T, r, sigma, option_type)


if __name__ == "__main__":
    main()