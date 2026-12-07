# Rate-1/3 polar code vs three-fold repetition: codeword-level plan (DECISIONS.md D90)

Requested by Firdous on 7 Dec 2026. This check works at codeword level only: no images, no test set, and no existing result file is changed. The plan is fixed and committed **before** any comparison is run. Nothing here changes after results are seen; anything added later is labelled exploratory.

## 1. Channel

- The paper's binary symmetric channel: each transmitted bit flips independently with probability
  p_u(γ) = ½ (1 − √(1 − γ)), at λ = 0 (`qmit.qldpc.p_unprotected`, as in Part 1).
- The eight γ values already used: 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10 and 0.12. The flip probabilities are 0.001252, 0.002506, 0.005025, 0.010102, 0.015232, 0.020417, 0.025658 and 0.030958.
- The decoders use the true p_u(γ) in the channel LLRs: LLR = (1 − 2y) ln((1 − p)/p).

## 2. Polar codes

- Rate 1/3: N = 64, 256 and 1024, with K = ⌊N/3⌋ = 21, 85 and 341 information bits. The compared papers do not state a block length or decoder, so all three lengths are reported.
- Extra bits per payload bit, (N − K)/K: 2.048, 2.012 and 2.003. Repetition-3 has 2.000, so the polar codes spend up to 2.4% more redundancy.
- **Generator:** G_N = F^{⊗m} with F = [[1,0],[1,1]], in natural order with no bit reversal. Encoding is non-systematic: x = u G_N, with frozen bits set to 0.
- **Construction:** Bhattacharyya-parameter recursion for a BSC.
  - Start from Z₀ = 2√(p_d(1 − p_d)).
  - Take the bits of the index from most significant to least. A 0 bit applies Z → 2Z − Z², a 1 bit applies Z → Z².
  - The K indices with the smallest Z carry information (ties go to the lower index). For the BSC, the recursion gives upper bounds on each synthetic channel's Bhattacharyya parameter.
- **Design flip probability:** p_d = p_u(0.12) = 0.030958, the paper's primary point. **One frozen set per N is used at all eight γ**, because a deployed code is fixed and not redesigned per channel.
- **Payload order:** information bits in increasing index order. Messages are uniform random bits, so no all-zero codeword is assumed.
- Code: `src/qmit/polar.py`.

## 3. Decoders

- **Shared rules:**
  - The check-node update is exact: f(a, b) = 2 atanh(tanh(a/2) tanh(b/2)). The variable-node update is g = b + (1 − 2s) a.
  - **Ties:** a leaf LLR of exactly 0 counts as a hard decision of 0. On the BSC, g can be exactly 0. Messages are random, so this choice is right half the time on average.
- **SC (successive cancellation):** each information bit takes the hard decision of its LLR. Frozen bits are 0.
- **SCL, list size L = 8:** the Tal–Vardy list decoder with the LLR path metric of Balatsoukas-Stimming et al. (2015), without a CRC. A CRC would take payload bits, and the comparison is at equal cost.
  - A decision that disagrees with the leaf's hard decision adds |LLR| to the path metric.
  - At each information bit, the 2L children are ranked by metric with a stable sort, and the best L are kept.
  - The output is the path with the smallest final metric; ties go to the lowest list index.
  - With L = 1 this is SC exactly. With L ≥ 2^K, nothing is pruned, so it is maximum-likelihood decoding.
- **Paired draws:** SC and SCL decode the same received words.

## 4. Baseline: three-fold repetition, exact

- Majority of 3, giving bit error q = 3p² − 2p³.
- The bits are independent, so the 12-bit group failure is 1 − (1 − q)¹². These are the Part 1 values; for example, at γ = 0.12, q = 2.8159e-03 and the group failure is 3.3273e-02.
- These are computed, not simulated, so they carry no interval.

## 5. Metrics

- **BER after decoding:** the share of payload bits wrong, pooled over all K bits of all codewords.
  - 95% CI from a bootstrap over codewords: the per-codeword error count is the unit, with 2000 resamples and seed 12345. Using codewords as the unit keeps errors within a codeword correlated.
  - If no bit is wrong, the report gives the one-sided 95% upper bound on the codeword error rate, 1 − 0.05^(1/n). The BER can be no larger than that.
- **12-bit group failure, primary:** the probability that a group of 12 payload bits has at least one error. This is the quantity in the paper's codeword table and in Part 1.
  - **How groups are formed for the polar code:** within each codeword, the payload bits in payload order are cut into consecutive groups of 12. That gives ⌊K/12⌋ = 1, 7 and 28 complete groups for N = 64, 256 and 1024. The 9, 1 and 5 leftover bits are not in any group, but they are counted in BER and codeword error.
  - Errors inside a polar codeword are correlated, so groups from the same codeword are not independent.
  - **Primary estimate:** for each codeword, one complete group is chosen uniformly at random (seeded). Its failure is one Bernoulli trial, so there are n independent trials. Its expectation equals the average over all groups. The report gives the 95% Clopper–Pearson interval, or the one-sided 95% upper bound 1 − 0.05^(1/n) when no failure is seen.
  - **Secondary:** the share of all complete groups that fail, as a point estimate only.
- **Codeword error rate:** the share of codewords with at least one payload bit wrong, with a Clopper–Pearson 95% interval.
- **SC/SCL disagreement:** the counts of codewords where only SC is wrong and where only SCL is wrong.

## 6. Sample size and seeds

- **n = 1,000,000 codewords per (N, γ).** That is 100 chunks of 10,000 codewords, and both decoders see the same draws. With no failures, the one-sided bound is 3.0e-06, below every repetition-3 group value (the smallest is 5.6e-05, at γ = 0.005).
- **Seed per chunk:** `default_rng([4401, N, round(10000·γ), chunk])`, drawing in this order:
  1. messages (n × K bits);
  2. channel flips (uniform < p_u);
  3. the group index for each codeword.
- **Speed:** a timing run on noiseless words measured SC at 3, 14 and 66 µs per codeword and SCL-8 at 36, 165 and 790 µs per codeword, for N = 64, 256 and 1024. That run checked only timing and the round trip, not error rates. The total is about 2.4 CPU-hours, which takes under 20 minutes on 12 workers.

## 7. Decision rule (fixed now)

At each γ, for each (N, decoder), the polar group failure (primary estimate and its 95% interval) is compared with the exact repetition-3 value R(γ):

- **"Polar better":** the upper end of the interval is below R(γ). When no failure is seen, the one-sided upper bound is used.
- **"Repetition better":** the lower end of the interval is above R(γ).
- **"No clear difference":** otherwise, when R(γ) lies inside the interval.

**The primary verdict for each (N, decoder) is the verdict at γ = 0.12**, the paper's primary point. That gives six primary verdicts: 3 block lengths × 2 decoders. The verdicts at the other seven γ, and the BER comparison under the same rule with q(γ) and the BER interval, are reported as secondary. All are reported whichever way they come out.

## 7a. Tests before the run (Step 2)

`tests/test_polar.py` must pass before the comparison runs. It covers:
- **Noiseless round trip:** SC and SCL for every N used and several K.
- **Encoder:** G_N is linear and its own inverse.
- **Construction:** the information set has the right size, and the Bhattacharyya values lie in [0, 1].
- **Known behaviour on simple codes:**
  - With K = N (no frozen bits), SC equals the hard decision followed by u = x G_N.
  - N = 4 with only index 3 free is the repetition-4 code, and SC equals the sign of the LLR sum, so majority on the BSC.
  - N = 2 hand-computed decisions.
- **Decoders that must agree:**
  - SCL with L = 1 equals SC on random noisy words.
  - SCL with L ≥ 2^K is maximum likelihood: on small codes, the decoded codeword's Hamming distance to the received word equals the minimum over all codewords, checked by exhaustive search.
  - SC and SCL-8 both return the sent message on noiseless words.

## 8. Outputs (Step 3)

- `scripts/polar_compare.py` writes:
  - `results/classical_compare/polar.md` and `polar.json`;
  - `figures/polar_group_failure_vs_gamma.png` (and PDF): group failure against γ on a log scale, with repetition-3 exact and the six polar curves with 95% intervals. Where nothing failed, the upper bound is drawn as a marker pointing down.
- No existing result file is changed. The paper is not edited.
