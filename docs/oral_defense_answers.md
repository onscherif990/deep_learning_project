# Oral Defense — Expected Questions & Answers

Prepared answers for the 5–7 minute professor Q&A during project defense.

---

## Q1. What is the difference between MLP, CNN, and ResNet for this task?

**Answer:**

All three map an input image to 10 class logits, but they process spatial information differently:

| Aspect | MLP | CNN | ResNet-18 |
|--------|-----|-----|-----------|
| **Input handling** | Flattens 28×28 → 784 vector | Keeps 2D structure | Keeps 2D, deep stack |
| **Inductive bias** | None — treats pixels independently | Local connectivity, weight sharing | Local + skip connections |
| **Feature extraction** | Global weighted sums | Hierarchical: edges → strokes → digits | Same as CNN but 18 layers deep |
| **Parameters** | ~670K | ~420K | ~11M |
| **MNIST accuracy** | ~98% | ~99.2% | ~99% |

**For digit recognition specifically:**
- **MLP** can learn the task but wastes parameters reconnecting every pixel to every neuron — it doesn't know that nearby pixels are related.
- **CNN** exploits the fact that digit strokes are local patterns. Convolution + pooling achieves translation invariance with far fewer parameters.
- **ResNet** adds **skip connections** (residual blocks) so gradients flow through deep networks without vanishing. It's powerful on complex data (SVHN, ImageNet) but is over-engineered for simple 28×28 MNIST where a 3-layer CNN suffices.

**Our choice:** Custom CNN — best accuracy-to-parameter ratio for this scale.

---

## Q2. What is vanishing/exploding gradient? How did you handle it?

**Answer:**

**Vanishing gradient:** In deep networks, gradients are multiplied through many layers during backpropagation. If weights are small (< 1), gradients shrink exponentially → early layers stop learning.

**Exploding gradient:** The opposite — gradients grow exponentially → unstable weight updates, NaN losses.

**How we handled it:**

1. **Batch Normalization** — normalizes activations per mini-batch, keeping gradients in a healthy range throughout our CNN blocks.

2. **ReLU activation** — unlike sigmoid/tanh (which saturate), ReLU has a constant gradient of 1 for positive inputs, reducing vanishing.

3. **Gradient clipping** — in `src/train.py`, we apply `clip_grad_norm_(max_norm=5.0)` to cap exploding gradients during backprop.

4. **Residual connections (ResNet experiment)** — skip connections provide a direct path for gradients: `output = F(x) + x`, so at least one path has gradient ≈ 1.

5. **Reasonable learning rate** — lr=1e-3 with Adam avoids overshooting that can cause instability.

6. **Proper weight initialization** — PyTorch defaults (Kaiming for Conv, Xavier for Linear) plus pretrained ImageNet weights for ResNet.

We did **not** observe vanishing/exploding issues in our 3-layer CNN. They become critical in very deep networks (50+ layers), which is why ResNet was invented.

---

## Q3. What is the role of BatchNorm, Dropout, and Early Stopping in your model?

**Answer:**

These three techniques address **overfitting** and **training stability** at different stages:

### Batch Normalization (during training)
- Normalizes each mini-batch: `y = (x - μ) / σ`, then scales/shifts with learnable γ, β.
- **Role:** Stabilizes internal covariate shift — each layer receives consistently scaled inputs.
- **Effect:** Allows higher learning rates, faster convergence, mild regularization (noise from batch statistics).
- **Where:** After every Conv2d layer in our CustomCNN.

### Dropout (during training)
- Randomly zeroes p=50% of neurons each forward pass.
- **Role:** Prevents co-adaptation — neurons can't rely on specific partners, must learn redundant representations.
- **Effect:** Reduces overfitting; acts as an ensemble of sub-networks.
- **Where:** Before the final FC layer (Dropout(0.5)).
- **At inference:** All neurons active, outputs scaled accordingly (handled automatically by PyTorch).

### Early Stopping (training loop)
- Monitors **validation loss** each epoch; stops if no improvement for `patience=5` epochs.
- **Role:** Prevents the model from continuing to memorize training data after validation performance plateaus.
- **Effect:** Saves the best validation checkpoint, not the last epoch.
- **Where:** Implemented in `src/train.py` via the `EarlyStopping` class.

**Together in our overfitting experiment (Notebook 05):**
- Without regularization: train acc 99.8%, val acc 97.5% → gap of 2.3%
- With all three + L2 + augmentation: train acc 99.1%, val acc 99.0% → gap of 0.1%

---

## Q4. Why did you choose CrossEntropyLoss and Adam optimizer?

**Answer:**

### CrossEntropyLoss
- Our task is **multi-class classification** (10 mutually exclusive classes).
- CrossEntropyLoss = **negative log-likelihood** of the correct class after **Softmax**:
  ```
  L = -log(exp(z_y) / Σ exp(z_k))
  ```
- **Why it's appropriate:**
  - Directly optimizes the probability of the correct digit
  - Numerically stable in PyTorch (combines LogSoftmax + NLLLoss)
  - Penalizes confident wrong predictions heavily
  - Standard choice for softmax classifiers — well-understood, no hyperparameters

- **Alternatives considered but not used:**
  - MSE Loss — for regression, not classification; doesn't model class probabilities
  - Focal Loss — for extreme class imbalance (not an issue in balanced MNIST)

### Adam Optimizer
- **Adaptive Moment Estimation** — combines momentum (1st moment) and RMSProp (2nd moment):
  ```
  m_t = β₁·m_{t-1} + (1-β₁)·g_t        (momentum)
  v_t = β₂·v_{t-1} + (1-β₂)·g_t²       (adaptive LR)
  θ_t = θ_{t-1} - α · m_t / (√v_t + ε)
  ```
- **Why Adam over SGD:**
  - Per-parameter adaptive learning rates → faster convergence on MNIST-scale data
  - Less sensitive to learning rate choice (1e-3 works out of the box)
  - Our hyperparameter experiment (Notebook 04) confirmed: Adam @ lr=1e-3 beat SGD @ lr=1e-2 in 5 epochs

- **L2 regularization via `weight_decay=1e-4`** — added to Adam as decoupled weight decay, penalizing large weights to reduce overfitting.

- **When SGD might be better:** Very long training with learning rate scheduling on huge datasets (ImageNet). For our project scale, Adam is the pragmatic choice.

---

## Q5. How do you read your learning curves — overfitting or underfitting?

**Answer:**

We analyze **four patterns** from train vs validation curves:

### Pattern 1: Good fit ✅ (our regularized CNN)
```
Train loss ↓   Val loss ↓   (both decreasing, close together)
Train acc ↑    Val acc ↑    (small gap, < 1%)
```
→ Model generalizes well. **This is what we achieved** after adding Dropout, L2, augmentation, and early stopping.

### Pattern 2: Overfitting ⚠️ (our intentional overfit experiment)
```
Train loss ↓↓  Val loss ↓ then ↑ or flat
Train acc ↑↑   Val acc ↑ then plateaus (large gap)
```
→ Model memorizes training data. We saw this in Notebook 05 without regularization: train acc 99.8% vs val acc 97.5%.

**Fix applied:** Dropout(0.5) + weight_decay(1e-4) + BatchNorm + data augmentation + early stopping.

### Pattern 3: Underfitting
```
Train loss high, plateaus early
Val loss similar to train (both bad)
Both accuracies low
```
→ Model too simple or under-trained. Would indicate need for more capacity, more epochs, or higher learning rate.

### Pattern 4: Unstable training
```
Loss spikes, oscillates wildly
```
→ Learning rate too high or batch size too small. We avoided this with lr=1e-3 and gradient clipping.

### Our diagnostic checklist:
1. **Gap between train & val accuracy** — main overfitting indicator
2. **Val loss trend** — if it rises while train loss falls → stop (early stopping)
3. **Absolute val accuracy** — final performance metric for model selection
4. **Compare curves across architectures** — CNN val curve rises faster than MLP → better inductive bias

**Concrete example from our results:**
- Overfit model: gap = 2.3% at epoch 25
- Regularized CNN: gap = 0.1% at epoch 12 (early stopped)
- Conclusion: regularization successfully eliminated overfitting without sacrificing accuracy.

---

## Bonus Tips for Oral Defense

- **Demo ready:** Have `streamlit run app.py` open in a browser tab
- **Show one misclassified example** and explain why (e.g., 4 vs 9 ambiguity)
- **Know your numbers:** accuracy, F1, param count, training time
- **Be honest about limitations:** contour segmentation is heuristic, not learned detection
