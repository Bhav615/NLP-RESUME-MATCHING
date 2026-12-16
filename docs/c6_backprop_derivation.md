# C6 — Back-propagation derivation for the MLP

Network for one (JD, CV) pair, input $x \in \mathbb{R}^{304}$, label $y \in \{0,1\}$:

$$z_1 = W_1 x + b_1 \quad (W_1 \in \mathbb{R}^{64\times 304})$$
$$h = \text{ReLU}(z_1) \odot m \quad (m = \text{dropout mask}, \text{entries } 0 \text{ or } \tfrac{1}{1-p})$$
$$z_2 = w_2^\top h + b_2 \quad (w_2 \in \mathbb{R}^{64},\ z_2 \text{ is a scalar logit})$$
$$\hat y = \sigma(z_2) = \frac{1}{1+e^{-z_2}}$$

Weighted binary cross-entropy ($\omega$ = `pos_weight` $= n_{neg}/n_{pos}$ for the class imbalance):

$$L = -\big[\omega\, y \log \hat y + (1-y)\log(1-\hat y)\big]$$

## Step 1 — output layer

$$\frac{\partial L}{\partial \hat y} = -\frac{\omega y}{\hat y} + \frac{1-y}{1-\hat y}, \qquad
\frac{\partial \hat y}{\partial z_2} = \hat y(1-\hat y)$$

$$\delta_2 := \frac{\partial L}{\partial z_2}
= -\omega y (1-\hat y) + (1-y)\hat y$$

(for $\omega = 1$ this simplifies to the well-known $\delta_2 = \hat y - y$).

$$\frac{\partial L}{\partial w_2} = \delta_2\, h, \qquad \frac{\partial L}{\partial b_2} = \delta_2$$

## Step 2 — back into the hidden layer

$$\frac{\partial L}{\partial h} = \delta_2\, w_2$$

ReLU derivative: $\text{ReLU}'(z) = \mathbb{1}[z > 0]$, dropout multiplies by the same mask $m$:

$$\delta_1 := \frac{\partial L}{\partial z_1} = (\delta_2\, w_2) \odot \mathbb{1}[z_1 > 0] \odot m$$

## Step 3 — first layer

$$\frac{\partial L}{\partial W_1} = \delta_1\, x^\top \in \mathbb{R}^{64 \times 304}, \qquad
\frac{\partial L}{\partial b_1} = \delta_1$$

## Step 4 — mini-batch + Adam

For a mini-batch $B$ the gradients are averaged: $g = \frac{1}{|B|}\sum_{i\in B} \nabla_\theta L_i$.
Adam then updates every parameter $\theta$:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g,\quad v_t = \beta_2 v_{t-1} + (1-\beta_2) g^2$$
$$\theta \leftarrow \theta - \eta\, \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon},\quad
\hat m_t = \frac{m_t}{1-\beta_1^t},\ \hat v_t = \frac{v_t}{1-\beta_2^t}$$

with $\eta = 10^{-3}, \beta_1 = 0.9, \beta_2 = 0.999$.

## Remarks (useful for the viva)

* A hidden unit with $z_1 < 0$ passes **zero gradient** ("dead ReLU" if this holds for all inputs).
* PyTorch's `loss.backward()` computes exactly these quantities with automatic differentiation;
  `BCEWithLogitsLoss` combines the sigmoid and the loss for numerical stability
  (it never computes $\log \sigma(z)$ directly for large $|z|$).
* Comparison with the SVM: the SVM sub-gradient is non-zero only for points inside the margin
  ($y f(x) < 1$); the BCE gradient is non-zero for **every** point, but small for confidently
  correct ones ($\hat y \approx y$).