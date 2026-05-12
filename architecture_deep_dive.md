# Deep Dive — Every Part of the Diffusion Model Explained

> **Goal**: Understand every module, every class, and the math behind them.

---

## 1. The Big Picture — What Is a Diffusion Model?

A diffusion model works in two phases:

```mermaid
graph LR
    A["Clean Image x₀"] -->|"Forward Process (add noise)"| B["Pure Noise xₜ"]
    B -->|"Reverse Process (remove noise)"| C["Generated Image"]
```

**Training**: Take a clean image → add random noise → train a neural network (UNet) to **predict what noise was added**.

**Sampling**: Start from pure random noise → ask the trained UNet "what noise do you see?" → subtract it → repeat 1000 times → get a clean image.

---

## 2. Configuration — [config.py](file:///c:/Users/Anmol/.gemini/antigravity/playground/quantum-apollo/diffusion/config.py)

### Why a config system?

Every module needs hyperparameters (learning rate, image size, number of timesteps, etc.). Instead of scattering magic numbers across files, we put **everything** in one YAML file and load it into typed Python objects.

### How it works

```mermaid
graph LR
    A["default.yaml"] -->|"load_config()"| B["DiffusionConfig"]
    B --> C["ModelConfig"]
    B --> D["DiffusionScheduleConfig"]
    B --> E["DataConfig"]
    B --> F["TrainingConfig"]
    B --> G["SamplingConfig"]
```

### The code breakdown

```python
@dataclass(frozen=True)     # frozen=True → immutable (can't accidentally change)
class ModelConfig:
    in_channels: int = 1    # 1 = grayscale (MNIST), 3 = RGB (CIFAR)
    base_channels: int = 64 # Width of the first conv layer
    channel_mults: [1,2,4]  # Each level doubles/quadruples channels
    num_res_blocks: int = 2 # How many ResBlocks per resolution level
    attention_resolutions: [2]  # Apply attention at level index 2
    time_emb_dim: int = 256 # Dimension of time embedding vector
```

**Key design choice**: `frozen=True` prevents any module from accidentally modifying the config. Every module receives the *same* config — no globals, no singletons.

### `resolve_device()`

```python
def resolve_device(self):
    if self.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

Simple utility — lets you write `device: "auto"` in YAML and it picks GPU if available.

---

## 3. Noise Scheduler — [noise_scheduler.py](file:///c:/Users/Anmol/.gemini/antigravity/playground/quantum-apollo/diffusion/noise_scheduler.py)

This is the **mathematical heart** of the diffusion model. It implements two core operations:

### 3.1 The Beta Schedule — How much noise to add at each timestep

The diffusion process has `T = 1000` timesteps. At each timestep `t`, we have a noise level `β_t`:

| Schedule | Formula | Character |
|---|---|---|
| **Linear** | `β_t = linspace(0.0001, 0.02, 1000)` | Noise grows linearly |
| **Cosine** | `β_t` derived from a cosine curve | More gradual — better quality |

From β we derive everything else:

```
α_t     = 1 - β_t              ← "how much signal is kept" at step t
ᾱ_t     = α₁ · α₂ · ... · α_t  ← cumulative product: total signal kept after t steps
√ᾱ_t    = sqrt(ᾱ_t)            ← scaling factor for clean image
√(1-ᾱ_t) = sqrt(1 - ᾱ_t)       ← scaling factor for noise
```

### 3.2 `add_noise()` — Forward Process q(x_t | x_0)

This is used **during training**. Given a clean image `x₀` and a timestep `t`, it creates a noisy version:

```
x_t = √ᾱ_t · x₀  +  √(1-ᾱ_t) · ε     where ε ~ N(0, I)
       ↑               ↑
   scaled signal    scaled noise
```

This is the **reparameterisation trick** — we can directly jump to any timestep `t` without iterating, because the math gives us a closed-form formula.

```python
def add_noise(self, x_start, t, noise):
    sqrt_alpha = self._extract(self.sqrt_alpha_cumprod, t, x_start.shape)
    sqrt_one_minus = self._extract(self.sqrt_one_minus_alpha_cumprod, t, x_start.shape)
    return sqrt_alpha * x_start + sqrt_one_minus * noise
```

### 3.3 `step()` — Reverse Process p(x_{t-1} | x_t)

This is used **during sampling** (generation). Given the UNet's noise prediction and the current noisy image, it computes one denoising step:

```
μ_θ = (1/√α_t) · (x_t  -  (β_t / √(1-ᾱ_t)) · ε_θ)
x_{t-1} = μ_θ + √β̃_t · z    where z ~ N(0, I), z = 0 if t = 0
```

Where `β̃_t = β_t · (1 - ᾱ_{t-1}) / (1 - ᾱ_t)` is the posterior variance.

```python
def step(self, model_output, t, x_t):
    mean = sqrt_recip * (x_t - beta_t / sqrt_one_minus * model_output)
    if t == 0:
        return mean          # No noise at the final step
    return mean + sqrt(variance) * noise
```

### 3.4 `_extract()` — Broadcasting helper

The schedule tensors are 1-D `(T,)`, but we need to multiply them against `(B, C, H, W)` images. This helper gathers the right value for each batch element and reshapes for broadcasting:

```python
# schedule = (1000,),  t = (B,),  shape = (B, C, H, W)
out = schedule.gather(-1, t)         # pick values at indices t → (B,)
return out.reshape(B, 1, 1, 1)       # reshape for (B, C, H, W) broadcasting
```

### 3.5 Registered Buffers

```python
self.register_buffer("betas", betas)
```

> [!IMPORTANT]
> `register_buffer` makes tensors part of the module's state but **not trainable parameters**. When you call `scheduler.to("cuda")`, all buffers move to GPU automatically. This is critical — without it, you'd get device mismatch errors.

---

## 4. UNet Building Blocks — [blocks.py](file:///c:/Users/Anmol/.gemini/antigravity/playground/quantum-apollo/diffusion/unet/blocks.py)

### 4.1 `SinusoidalTimeEmbedding` — Telling the UNet "what timestep is it?"

The UNet needs to know **how noisy** the input is. We encode the integer timestep `t` into a rich vector using sinusoidal encoding (same idea as positional encoding in Transformers):

```
Given t = 500, dim = 256:
  frequencies = exp(-log(10000) · [0, 1, 2, ..., 127] / 127)
  raw_emb = [sin(500 · freq₀), sin(500 · freq₁), ..., cos(500 · freq₀), ...]
  → (256,) vector
  → MLP(256 → 1024 → 256) for extra expressiveness
```

```python
half_dim = self.dim // 2                  # 128
emb = math.log(10_000) / (half_dim - 1)  # frequency scaling
emb = torch.exp(torch.arange(half_dim) * -emb)  # 128 frequencies
emb = t[:, None].float() * emb[None, :]  # (B, 128) — each t × each freq
emb = torch.cat([sin(emb), cos(emb)], dim=-1)    # (B, 256)
return self.mlp(emb)                      # (B, 256) — refined
```

**Why sinusoidal?** Different timesteps produce very different patterns, so the UNet can distinguish "slightly noisy" (t=10) from "almost pure noise" (t=990).

### 4.2 `ResidualBlock` — The Workhorse

This is where most computation happens. Every ResidualBlock:

```
Input x (B, C_in, H, W)
  │
  ├─────────────────────────────────────┐ (skip connection)
  ↓                                     │
  GroupNorm → SiLU → Conv3×3            │
  ↓                                     │
  += time_proj(t_emb)   ← inject time  │
  ↓                                     │
  GroupNorm → SiLU → Dropout → Conv3×3  │
  ↓                                     │
  + ←───────────────────────────────────┘ (add skip, 1×1 conv if channels differ)
  ↓
Output (B, C_out, H, W)
```

Key details:

- **GroupNorm** (not BatchNorm): works well with small batch sizes — normalises within groups of 32 channels.
- **SiLU** (Swish): `x · sigmoid(x)` — smoother than ReLU, better gradients.
- **Time injection**: the time embedding is projected to match channel count, then **added** to the feature map after the first conv. This tells each spatial location what timestep it should expect.
- **Skip connection**: if `in_channels ≠ out_channels`, a 1×1 conv adapts the shortcut. This ensures gradients flow easily.

### 4.3 `AttentionBlock` — Global Context

Self-attention lets every pixel look at every other pixel. Applied only at low resolutions (e.g., 7×7) because its cost is O(HW)².

```
Input x (B, C, H, W)
  │
  ├──────────────────────────────┐ (residual)
  ↓                              │
  GroupNorm                      │
  ↓                              │
  1×1 Conv → Q, K, V            │
  ↓                              │
  Attention(Q, K, V)             │
  ↓                              │
  1×1 Conv                       │
  ↓                              │
  + ←────────────────────────────┘
  ↓
Output (B, C, H, W)
```

```python
qkv = self.qkv(h).reshape(B, 3, C, H*W)  # Single conv produces Q, K, V
q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

attn = softmax(q^T · k / √C)              # (B, HW, HW) attention matrix
out = v · attn^T                           # weighted sum of values
return x + proj_out(out)                   # residual connection
```

### 4.4 `Downsample` / `Upsample` — Changing Resolution

| Block | Method | Effect |
|---|---|---|
| `Downsample` | Conv2d with stride=2 | 28×28 → 14×14 (learnable!) |
| `Upsample` | Nearest-neighbour ×2 → Conv2d | 14×14 → 28×28 (smooth) |

---

## 5. Full UNet — [model.py](file:///c:/Users/Anmol/.gemini/antigravity/playground/quantum-apollo/diffusion/unet/model.py)

This file assembles all building blocks into the full noise-prediction network.

### 5.1 Architecture Diagram

```
                    channel_mults = [1, 2, 4]
                    base_channels = 64

                    ┌─────────────────────────────────────┐
                    │           init_conv (1→64)           │
                    └──────────────┬──────────────────────┘
                                   │ push skip
        ┌──────────────────────────┼──────────────────────────┐
        │  ENCODER                 │                DECODER   │
        │                          ↓                          │
Level 0 │  ResBlock(64→64) ──push──┤──pop── ResBlock(128→64)  │
(64ch)  │  ResBlock(64→64) ──push──┤──pop── ResBlock(128→64)  │
        │  Downsample      ──push──┤──pop── ResBlock(128→64)  │
        │                          ↓             ↑ Upsample   │
Level 1 │  ResBlock(64→128) ─push──┤──pop── ResBlock(256→128) │
(128ch) │  ResBlock(128→128)─push──┤──pop── ResBlock(256→128) │
        │  Downsample      ──push──┤──pop── ResBlock(256→128) │
        │                          ↓             ↑ Upsample   │
Level 2 │  ResBlock(128→256)─push──┤──pop── ResBlock(512→256) │
(256ch) │  ResBlock+Attn   ──push──┤──pop── ResBlock+Attn     │
        │    (no downsample)       ↓          (no upsample)   │
        │                    ┌───────────┐                    │
        │                    │ Bottleneck│                    │
        │                    │ Res→Attn  │                    │
        │                    │  →Res     │                    │
        │                    └───────────┘                    │
        └─────────────────────────────────────────────────────┘
                                   │
                    ┌──────────────┴──────────────────────┐
                    │   GroupNorm → SiLU → Conv (64→1)    │
                    └─────────────────────────────────────┘
                              Predicted noise ε_θ
```

### 5.2 Skip Connections — The Key Insight

The encoder saves feature maps at every step onto a **stack**. The decoder **pops** from this stack (LIFO order) and concatenates each popped tensor with its current activation:

```python
# ENCODER: push after every block
skips = [h]              # init_conv output is skip #0
for layers in self.input_blocks:
    h = run(layers, h)
    skips.append(h)      # save for later

# DECODER: pop before every block
for layers in self.output_blocks:
    skip = skips.pop()               # most recent first
    h = torch.cat([h, skip], dim=1)  # double the channels
    h = run(layers, h)               # ResBlock reduces them back
```

**Why?** The encoder's early layers capture fine details (edges, textures) that get lost through downsampling. Skip connections give the decoder direct access to those details.

### 5.3 The "+1 block" Rule

Each decoder level has `n_res + 1` blocks instead of `n_res`:

- The extra block absorbs the **Downsample skip** (which is at the same spatial resolution as the decoder's current level).
- At level 0 (highest resolution), the extra block absorbs the **init_conv skip**.

This is why `skip_channels` starts with `[base_ch]` (for init_conv) and grows as the encoder pushes — the decoder consumes them in exact reverse.

### 5.4 Trace: Forward Pass with `channel_mults=[1,2], n_res=1, image=16×16`

```
init_conv:     (B, 1, 16, 16) → (B, 32, 16, 16)    push → skips=[32@16]

Encoder:
  ResBlock:    (B, 32, 16, 16) → (B, 32, 16, 16)    push → skips=[32@16, 32@16]
  Downsample:  (B, 32, 16, 16) → (B, 32, 8, 8)      push → skips=[..., 32@8]
  ResBlock:    (B, 32, 8, 8)   → (B, 64, 8, 8)       push → skips=[..., 64@8]

Bottleneck:    (B, 64, 8, 8)   → (B, 64, 8, 8)

Decoder:
  pop 64@8:    cat(64+64, 8) → ResBlock → (B, 64, 8, 8)
  pop 32@8:    cat(64+32, 8) → ResBlock → (B, 64, 8, 8)  ← absorbs Downsample skip
               Upsample → (B, 64, 16, 16)
  pop 32@16:   cat(64+32, 16) → ResBlock → (B, 32, 16, 16)
  pop 32@16:   cat(32+32, 16) → ResBlock → (B, 32, 16, 16) ← absorbs init_conv skip

Output:        GroupNorm → SiLU → Conv → (B, 1, 16, 16)
```

---

## 6. Dataset — [dataset.py](file:///c:/Users/Anmol/.gemini/antigravity/playground/quantum-apollo/diffusion/dataset.py)

Simple wrapper around torchvision:

```python
transform = Compose([
    Resize(28),           # Ensure consistent size
    ToTensor(),           # PIL → [0, 1] float tensor
    Normalize([0.5], [0.5])  # [0,1] → [-1, 1]  (important!)
])
```

> [!IMPORTANT]
> **Why [-1, 1]?** The noise schedule assumes the data distribution is centred at 0. Pure Gaussian noise is centred at 0. If the image were in [0, 1], the mean would be 0.5 at t=0 but 0 at t=T, creating an asymmetry the model would have to learn around.

---

## 7. Trainer — [trainer.py](file:///c:/Users/Anmol/.gemini/antigravity/playground/quantum-apollo/diffusion/trainer.py)

### The Training Loop — Step by Step

Each training step does exactly this:

```mermaid
graph TD
    A["Get batch of clean images x₀"] --> B["Sample random t ~ Uniform(0, 999)"]
    B --> C["Sample noise ε ~ N(0, I)"]
    C --> D["Compute x_t = √ᾱ_t · x₀ + √(1-ᾱ_t) · ε"]
    D --> E["Predict ε_θ = UNet(x_t, t)"]
    E --> F["Loss = MSE(ε, ε_θ)"]
    F --> G["Backprop + optimizer.step()"]
```

```python
def _train_step(self, images):
    t = torch.randint(0, T, (B,))       # 1. Random timesteps
    noise = torch.randn_like(images)      # 2. Random noise
    x_noisy = scheduler.add_noise(images, t, noise)  # 3. Make noisy
    noise_pred = model(x_noisy, t)        # 4. UNet predicts noise
    loss = MSE(noise_pred, noise)         # 5. Compare with real noise
    loss.backward()                       # 6. Update weights
```

**The insight**: the model never sees "denoise this image". It learns to **predict what noise was added**, which turns out to be mathematically equivalent and much easier to train.

### Checkpointing

Saves both model weights and optimiser state so you can resume training:

```python
torch.save({
    "epoch": epoch,
    "model_state_dict": self.model.state_dict(),
    "optimizer_state_dict": self.optimizer.state_dict(),
}, path)
```

---

## 8. Sampler — [sampler.py](file:///c:/Users/Anmol/.gemini/antigravity/playground/quantum-apollo/diffusion/sampler.py)

### The Sampling Loop — Generating Images

```mermaid
graph LR
    A["x_T ~ N(0,I)<br/>Pure noise"] -->|"t=999"| B["x_999"]
    B -->|"t=998"| C["x_998"]
    C -->|"..."| D["x_1"]
    D -->|"t=0"| E["x_0<br/>Clean image!"]
```

At each step:

```python
for t in reversed(range(1000)):  # 999, 998, ..., 1, 0
    noise_pred = model(x, t)              # "What noise do you see?"
    x = noise_scheduler.step(noise_pred, t, x)  # Remove predicted noise
```

The `step()` function computes:
```
x_{t-1} = (1/√α_t) · (x_t − (β_t/√(1−ᾱ_t)) · ε_θ)  +  √β̃_t · z
           \_______________________________________/     \________/
                    predicted mean                      stochastic noise
                                                        (zero at t=0)
```

This iterates 1000 times — that's why diffusion models are slow at sampling (but there are faster methods like DDIM which we didn't implement to keep things clean).

---

## 9. How Everything Connects

```mermaid
graph TB
    subgraph "Training"
        YAML["default.yaml"] -->|load_config| CFG["DiffusionConfig"]
        CFG --> UNET["UNet(config.model)"]
        CFG --> NS["NoiseScheduler(config.diffusion)"]
        CFG --> DL["get_dataloader(config.data)"]
        UNET --> TR["Trainer"]
        NS --> TR
        DL --> TR
        TR -->|"MSE(ε, ε_θ)"| CKPT["Checkpoint .pt"]
    end

    subgraph "Sampling"
        CKPT -->|load weights| UNET2["UNet"]
        UNET2 --> SAM["DDPMSampler"]
        NS2["NoiseScheduler"] --> SAM
        SAM -->|"T→0 loop"| IMG["Generated Images"]
    end
```

---

## Summary Table

| Module | File | What It Does | Key Math |
|---|---|---|---|
| Config | `config.py` | Loads YAML → typed Python objects | — |
| NoiseScheduler | `noise_scheduler.py` | Adds/removes noise | q(x_t\|x_0), p(x_{t-1}\|x_t) |
| SinusoidalTimeEmb | `blocks.py` | Encodes timestep → vector | sin/cos positional encoding |
| ResidualBlock | `blocks.py` | Feature extraction + time injection | Conv + GroupNorm + skip |
| AttentionBlock | `blocks.py` | Global spatial context | Scaled dot-product attention |
| Downsample/Upsample | `blocks.py` | Change spatial resolution | Strided conv / NN upsample |
| UNet | `model.py` | Assembles blocks into encoder→decoder | Skip connections (LIFO stack) |
| Dataset | `dataset.py` | Loads MNIST/CIFAR, normalises to [-1,1] | — |
| Trainer | `trainer.py` | Training loop: noise → predict → MSE | ε-prediction objective |
| Sampler | `sampler.py` | Reverse process: noise → clean images | 1000-step denoising loop |
