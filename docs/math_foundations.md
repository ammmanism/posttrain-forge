# Mathematical Foundations

Notation: policy $\pi_\theta$, reference policy $\pi_{\mathrm{ref}}$, sequence
$y=(y_1,\dots,y_T)$ given prompt $x$.

## 1. Assistant-masked SFT

Labels are $\tilde y_t = y_t$ on assistant tokens and $-100$ (ignore) elsewhere.
Cross-entropy averages only over supervised positions $S$:

$$
\mathcal{L}_{\mathrm{SFT}}(\theta)
= -\frac{1}{|S|}\sum_{t\in S}\log \pi_\theta(y_t \mid x, y_{<t}).
$$

Hence $\nabla_\theta \mathcal{L}$ receives signal **only** from assistant
completions; prompt tokens act purely as conditioning context.

## 2. LoRA gradient flow

For a frozen weight $W\in\mathbb{R}^{d\times k}$, LoRA learns

$$
\Delta W = \frac{\alpha}{r} B A,\quad
A\in\mathbb{R}^{r\times k},\; B\in\mathbb{R}^{d\times r},\; r\ll\min(d,k),
\qquad h = Wx + \frac{\alpha}{r}BAx .
$$

With $B$ zero-initialized, the adapter starts as the identity perturbation.
Writing $g=\partial\mathcal{L}/\partial h$ and $u=Ax$:

$$
\nabla_B \mathcal{L} \propto g\,u^\top,\qquad
\nabla_A \mathcal{L} \propto B^\top g\,x^\top,
$$

so gradients reach $A$ only once $B\neq 0$ (one step of asymmetry, harmless in
practice). Merging is exact: $W' = W + \frac{\alpha}{r}BA$ reproduces the
unmerged forward pass up to floating-point rounding.

## 3. NF4 quantization

Weights in each block of $b$ values share an absmax scale
$s=\max_i |w_i|$. Normalized weights $\hat w_i = w_i/s\in[-1,1]$ are mapped to
the nearest of 16 NormalFloat levels — quantiles of $\mathcal{N}(0,1)$,
normalized to $[-1,1]$ (the exact bitsandbytes table used in
`lora_qlora.NF4_LEVELS`) — storing only the 4-bit index $c_i$. Dequantization
is $\hat w_i = \mathrm{NF4}[c_i]\cdot s$. Double quantization additionally
quantizes the scales $s$ themselves to 8 bits. The maximum representable
error is half the largest level gap ($\approx 0.152$) times the block absmax.

## 4. DPO vs. SimPO

**DPO.** Bradley–Terry preference likelihood with implicit rewards
$r_\theta(x,y)=\beta\big(\log\pi_\theta(y|x)-\log\pi_{\mathrm{ref}}(y|x)\big)$:

$$
\mathcal{L}_{\mathrm{DPO}}
= -\mathbb{E}\!\left[\log\sigma\!\Big(
\beta\log\tfrac{\pi_\theta(y_w|x)}{\pi_{\mathrm{ref}}(y_w|x)}
-\beta\log\tfrac{\pi_\theta(y_l|x)}{\pi_{\mathrm{ref}}(y_l|x)}
\Big)\right].
$$

**SimPO** drops $\pi_{\mathrm{ref}}$ and uses the length-normalized average
log-probability as reward, with a target margin $\gamma$:

$$
\mathcal{L}_{\mathrm{SimPO}}
= -\mathbb{E}\!\left[\log\sigma\!\Big(
\tfrac{\beta}{|y_w|}\log\pi_\theta(y_w|x)
-\tfrac{\beta}{|y_l|}\log\pi_\theta(y_l|x)-\gamma\Big)\right].
$$

DPO's reward is anchored to a reference policy (stable, needs two models);
SimPO is reference-free and control of reward scale is delegated to $\beta,\gamma$.

## 5. GRPO vs. Dr. GRPO / DAPO

For prompt $x$, sample $G$ rollouts $y_1,\dots,y_G$ with verifiable rewards
$r_i$. Group-relative advantages:

$$
\text{GRPO:}\quad \hat A_i=\frac{r_i-\bar r}{\sigma_r+\epsilon},
\qquad
\text{Dr. GRPO / DAPO:}\quad \hat A_i=r_i-\bar r
$$

(removing $\sigma_r$ avoids difficulty/length bias from dividing by a noisy,
sometimes near-zero group std). Token-level clipped surrogate (DAPO
**clip-higher**, asymmetric bounds $\epsilon_{\mathrm{low}}=0.20$,
$\epsilon_{\mathrm{high}}=0.28$):

$$
\mathcal{L}= -\frac{1}{\sum_i |y_i|}\sum_i\sum_{t\in y_i}
\min\!\Big(\rho_{i,t}\hat A_i,\;
\mathrm{clip}(\rho_{i,t},\,1-\epsilon_{\mathrm{low}},\,1+\epsilon_{\mathrm{high}})\,\hat A_i\Big),
\quad
\rho_{i,t}=\frac{\pi_\theta(y_{i,t}\mid\cdot)}{\pi_{\mathrm{old}}(y_{i,t}\mid\cdot)} .
$$

Raising only the upper clip lets low-probability tokens gain probability
faster, counteracting entropy collapse. **Dynamic sampling** (DAPO) drops
groups with zero reward variance ($\sigma_r=0$: all-correct or all-wrong),
which carry no gradient signal but waste compute.

**Schulman $k_3$ KL estimator.** With $r=\log\pi_{\mathrm{ref}}-\log\pi_\theta$ sampled
from $\pi_\theta$,

$$
\widehat{\mathrm{KL}}_{k_3} = e^{r}-r-1 \;\ge\; 0,
$$

since $e^r \ge 1+r$ for all $r\in\mathbb{R}$; it is unbiased for
$\mathrm{KL}(\pi_\theta\,\|\,\pi_{\mathrm{ref}})$, non-negative per sample
(unlike the $k_1$ estimator $-r$), and exactly $0$ when $\pi_\theta=\pi_{\mathrm{ref}}$.

## 6. Rollout–trainer precision drift

Rollouts are served by an inference engine (possibly quantized / different
kernel order) while gradients use the trainer. Per-token drift

$$
\delta_t = \big|\log\pi_{\mathrm{rollout}}(y_t\mid\cdot)-\log\pi_{\mathrm{train}}(y_t\mid\cdot)\big|
$$

enters the importance ratio multiplicatively,
$\rho_t = e^{\pm\delta_t}\rho_t^{\mathrm{exact}}$; monitoring
$\max_t\delta_t$ and $\overline{\delta_t}$ per step detects numerical
divergence before it silently biases every advantage-weighted update. In a
single-engine harness $\delta_t\approx 0$ by construction (our smoke run:
exactly 0); with a separate rollout engine, nonzero drift flags
quantization/kernel mismatch rather than a learning signal.
