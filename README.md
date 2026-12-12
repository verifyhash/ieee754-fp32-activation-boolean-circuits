# IEEE-754 Binary32 (FP32) Neural Activation Zero-NOT Boolean Circuits (`tanh`, `sigmoid`, `SiLU`, Exact `GELU` — Exhaustively Proven `<= 1 ULP` over All `2^32` Inputs)

Eight verified, zero-NOT, zero-dead-gate straight-line Boolean circuits over `{AND, XOR, XNOR}` implementing the four core nonlinear **IEEE-754 binary32 (FP32) neural-network activation functions** for privacy-preserving machine learning (PPML) and secure multi-party computation (MPC):

- **`fp32_tanh(x) = tanh(x)`** (RNNs, LSTMs, attention logit soft-capping)
- **`fp32_sigmoid(x) = 1 / (1 + e^-x)`** (gating, logistic regression, binary classification)
- **`fp32_silu(x) = x / (1 + e^-x)`** (Swish / SiLU — LLaMA, Qwen, Mistral, Gemma FFNs)
- **`fp32_gelu(x) = 0.5 * x * (1 + erf(x / sqrt(2)))`** (exact Gaussian Error Linear Unit — GPT, BERT, ViT; exact `erf` definition, not the `tanh` approximation)

Every circuit in this release has been **exhaustively evaluated across all `2^32 = 4,294,967,296` possible IEEE-754 binary32 bit patterns** (`8 x 2^32 = 34,359,738,368` total evaluations), proving **`max_ULP = 1` (`0` errors `>= 2 ULP`)** across the entire float32 universe including subnormal inputs and negative subnormal tails down to `2^-149`.

## Headline Gains vs Composite Floating-Point Circuits

Because standard MPC circuit libraries (`encryptogroup/ABY`, Demmler et al., ACM CCS 2015) do not ship monolithic netlists for `tanh`, `sigmoid`, `SiLU`, or `GELU`, evaluating them in Boolean MPC typically requires composing separate floating-point primitives (`fp_nostatus_exp_32`: `11,409` NL / `AD=128`; `fp_nostatus_add_32`: `1,857` NL / `AD=59`; `fp_nostatus_mult_32`: `3,016` NL / `AD=47`; `fp_nostatus_div_32`: `5,395` NL / `AD=296`). Direct single-circuit fixed-point evaluation yields massive AND-count and AND-depth savings (and also cuts AND-depth by `2.2x–3.1x` compared to composing our own companion `verifyhash/ieee754-fp32-boolean-circuits` + `verifyhash/ieee754-fp32-transcendental-boolean-circuits` netlists):

- **`fp32_tanh`** (vs ABY composite `exp + 2*add + div` = `20,518` NL / `AD = 483`):
  - `fp32_tanh_min_and`: **`6,043` AND** (**`3.40x` fewer**), `AD = 200`, `0 NOT`.
  - `fp32_tanh_min_ad`: **`7,301` AND** (`2.81x` fewer), **`AD = 102`** (**`4.74x` shallower**), `GD = 234`, `0 NOT`.
- **`fp32_sigmoid`** (vs ABY composite `exp + add + div` = `18,661` NL / `AD = 483`; vs our own `060+073` `min_ad` composition `9,212`A / `AD = 317`):
  - `fp32_sigmoid_min_and`: **`5,372` AND** (**`3.47x` fewer** than ABY comp), `AD = 269`, `0 NOT`.
  - `fp32_sigmoid_min_ad`: **`6,424` AND** (`2.90x` fewer), **`AD = 125`** (**`3.86x` shallower** than ABY comp, `2.54x` shallower than `060+073` comp), `GD = 290`, `0 NOT`.
- **`fp32_silu`** (vs ABY composite `exp + add + div + mult` = `21,677` NL / `AD = 530`):
  - `fp32_silu_min_and`: **`6,671` AND** (**`3.25x` fewer**), `AD = 296`, `0 NOT`.
  - `fp32_silu_min_ad`: **`7,922` AND** (`2.74x` fewer), **`AD = 140`** (**`3.79x` shallower**), `GD = 326`, `0 NOT`.
- **`fp32_gelu`** (exact `0.5 * x * (1 + erf(x / sqrt(2)))` via Mills-ratio Gaussian factorization `H(a) * e^(-a^2 / 2)`):
  - `fp32_gelu_min_and`: **`9,337` AND** (smaller than a single ABY `fp_nostatus_exp_32.aby` `11,409` NL!), `AD = 295`, `0 NOT`.
  - `fp32_gelu_min_ad`: **`11,041` AND**, **`AD = 128`** (matching a single ABY `exp` depth while computing exact `erf`-based GELU including the full subnormal Gaussian tail!), `GD = 303`, `0 NOT`.

## Complete Circuit Table (`32 -> 32` bits, `0` NOT, `0` dead gates)

All metrics below are computed directly from `circuits/index.json` and verified by `verify_exhaustive_fp32_act_2p32.c`:

| Circuit | `#AND` (vs ABY comp) | `AD` (vs ABY comp) | Total Gates | `GD` | Exhaustive `2^32` Proof |
| --- | ---: | ---: | ---: | ---: | :---: |
| `fp32_tanh_min_and` | **`6,043`** (`3.40x` vs `20,518`) | **`200`** (`2.42x` vs `483`) | `20,638` | `619` | **`<= 1 ULP`** (`98.95%` `0-ULP` on all `2^32`) |
| `fp32_tanh_min_ad` | **`7,301`** (`2.81x` vs `20,518`) | **`102`** (`4.74x` vs `483`) | `22,009` | `234` | **`<= 1 ULP`** (`98.95%` `0-ULP` on all `2^32`) |
| `fp32_sigmoid_min_and` | **`5,372`** (`3.47x` vs `18,661`) | **`269`** (`1.80x` vs `483`) | `18,411` | `821` | **`<= 1 ULP`** (`98.50%` `0-ULP` on all `2^32`) |
| `fp32_sigmoid_min_ad` | **`6,424`** (`2.90x` vs `18,661`) | **`125`** (`3.86x` vs `483`) | `19,528` | `290` | **`<= 1 ULP`** (`98.50%` `0-ULP` on all `2^32`) |
| `fp32_silu_min_and` | **`6,671`** (`3.25x` vs `21,677`) | **`296`** (`1.79x` vs `530`) | `22,330` | `911` | **`<= 1 ULP`** (`98.58%` `0-ULP` on all `2^32`) |
| `fp32_silu_min_ad` | **`7,922`** (`2.74x` vs `21,677`) | **`140`** (`3.79x` vs `530`) | `23,713` | `326` | **`<= 1 ULP`** (`98.58%` `0-ULP` on all `2^32`) |
| `fp32_gelu_min_and` | **`9,337`** | **`295`** | `30,868` | `907` | **`<= 1 ULP`** (`98.65%` `0-ULP` on all `2^32`) |
| `fp32_gelu_min_ad` | **`11,041`** | **`128`** | `32,968` | `303` | **`<= 1 ULP`** (`98.65%` `0-ULP` on all `2^32`) |

> **IEEE-754 Semantics & Special-Value Convention:** All inputs and outputs use LSB-first IEEE-754 binary32 layout. Every `NaN` input emits canonical quiet `NaN` (`0x7FC00000`). Asymptotic limits match standard IEEE-754 / PyTorch conventions: `tanh(+-Inf) = +-1.0`, `tanh(+-0) = +-0`, `sigmoid(+Inf) = 1.0`, `sigmoid(-Inf) = +0.0`, `sigmoid(+-0) = 0.5`, `silu(+Inf) = gelu(+Inf) = +Inf`, `silu(-Inf) = gelu(-Inf) = -0.0`, `silu(+-0) = gelu(+-0) = +-0`. Full subnormal input and output support (down to `2^-149`) is included in `sigmoid`, `silu`, and `gelu`.

## Constructions and Attribution

> **Scope and attribution note:** These circuits instantiate established numerical approximation and binary arithmetic techniques—fixed-point range reduction via NAF constant multiplication (`log2(e)` and `log2(e)/2`), piecewise Chebyshev degree-2 and degree-3 table-driven evaluation (Tang 1989; Muller 2016) driven by compact `66`-AND (`k=6`) and `139`-AND (`k=7`) one-hot decoders with zero-AND 4-wire-block shared-XOR ROMs, cancellation-free `tanh(|x|) = |x| * (tanh(|x|)/|x|)` on `[0, 1)` paired with `(1 - u)/(1 + u)` on `u = e^(-2|x|) in [0, 0.25)`, direct `1/(1 + u)` evaluation for `sigmoid` and `SiLU`, unified Mills-ratio Gaussian factorization `Phi(-a) = H(a) * e^(-a^2 / 2)` (`H(a) = 0.5 * erfcx(a / sqrt(2))`) over a `128`-entry dyadic degree-3 table for exact `GELU` on both `x >= 0` (`1 - H(a)*e^(-a^2/2)`) and `x < 0` (`-a*H(a)*e^(-a^2/2)`), truncated upper-half Wallace multipliers (Wallace 1964) with guard columns and mean-bias compensation, and Sklansky (1960) parallel-prefix adders—as concrete, zero-NOT `{AND, XOR, XNOR}` netlists. Related PPML activation protocols (SecureML, SIRNN, SecFloat, PUMA) use interactive secret-sharing / LUT protocols rather than standalone pure Boolean netlists. No claim of global gate-count or depth optimality is made.

## Exhaustive `2^32` Verification (34,359,738,368 Evaluations)

Every single one of the 8 `.slp` circuits in this repository has been **exhaustively evaluated across all `2^32 = 4,294,967,296` IEEE-754 binary32 bit patterns** (`8 x 2^32 = 34,359,738,368` total evaluations, `0` errors `>= 2 ULP`, exact bit-for-bit `min_and === min_ad` equivalence across all `2^32` inputs) via the bundled zero-dependency C/OpenMP verifier:

```bash
# Quick standalone Python check (4,096 targeted + random vectors, stats, filename parity, negative controls):
python3 verify_fp32_activations.py
sha256sum -c SHA256SUMS

# Full exhaustive 2^32 proof across all 8 circuits (34,359,738,368 evaluations):
gcc -O3 -march=native -fopenmp verify_exhaustive_fp32_act_2p32.c -lm -o verify_exhaustive_fp32_act_2p32
./verify_exhaustive_fp32_act_2p32
```

## References

- IEEE, *IEEE Standard for Floating-Point Arithmetic*, IEEE Std 754-2019.
- D. Demmler, G. Dessouky, F. Koushanfar, A.-R. Sadeghi, T. Schneider, and S. Zeitouni, *Automated Synthesis of Optimized Circuits for Secure Computation*, ACM CCS 2015 (`encryptogroup/ABY`).
- P. Mohassel and Y. Zhang, *SecureML: A System for Scalable Privacy-Preserving Machine Learning*, IEEE S&P 2017.
- D. Rathee, M. Rathee, R. K. K. Goli, D. Gupta, R. Sharma, N. Chandran, and A. Rastogi, *SIRNN: A Math Library for Secure RNN Inference*, IEEE S&P 2021.
- D. Rathee, A. Bhattacharya, R. Sharma, D. Gupta, N. Chandran, and A. Rastogi, *SecFloat: Accurate Floating-Point Meets Secure 2-Party Computation*, IEEE S&P 2022 (IACR ePrint 2022/322).
- Y. Dong, W. Lu, Y. Zheng, H. Wu, D. Zhao, J. Tan, Z. Huang, C. Hong, T. Wei, and W. Chen, *PUMA: Secure Inference of LLaMA-7B in Five Minutes*, arXiv:2307.12533, 2023.
- D. Hendrycks and K. Gimpel, *Gaussian Error Linear Units (GELUs)*, arXiv:1606.08415, 2016; P. Ramachandran, B. Zoph, and Q. V. Le, *Searching for Activation Functions* (Swish/SiLU), 2017.
- J.-M. Muller, *Elementary Functions: Algorithms and Implementation*, 3rd ed., Birkhäuser, 2016.
- C. S. Wallace (1964); J. Sklansky (1960).

## License

MIT License — see [LICENSE](LICENSE).
