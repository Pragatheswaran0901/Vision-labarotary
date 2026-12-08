import { useState } from "react";
import { BookOpen, X } from "lucide-react";
import { cn } from "@/lib/utils";

interface Topic {
  id: number;
  title: string;
  formula: string;
  summary: string;
  networkContext: string;
}

const TOPICS: Topic[] = [
  {
    id: 1,
    title: "Convolutional Neural Networks (CNNs)",
    formula: "f(X) = sigma(W_out * phi_CNN(X) + b_out)",
    summary:
      "CNNs exploit spatial locality and weight sharing to learn hierarchical visual features directly from raw pixel grids without manual feature engineering.",
    networkContext: "Our platform builds a pure 3-Conv2D CNN from scratch with 4,287,809 parameters.",
  },
  {
    id: 2,
    title: "Image Tensors & RGB Channels",
    formula: "X in [0, 1]^{128 x 128 x 3},  X_norm = X_uint8 / 255.0",
    summary:
      "Digital color images are rank-3 tensors (Height x Width x Channels). Scaling uint8 pixels from [0,255] to [0,1] stabilizes gradient magnitudes.",
    networkContext: "Every Cat/Dog image enters as a float32 (128, 128, 3) RGB tensor.",
  },
  {
    id: 3,
    title: "Convolution Operation",
    formula: "(I * K)[i, j] = sum_c sum_{u=0}^2 sum_{v=0}^2 I[i+u, j+v, c] * K[u, v, c] + b",
    summary:
      "A learnable kernel slides across spatial locations, computing element-wise products and summing across channels to measure local pattern responses.",
    networkContext: "Implemented identically in Conv2D layers and the interactive 3x3 simulator.",
  },
  {
    id: 4,
    title: "Filters & Kernels",
    formula: "Params = (K_h * K_w * C_in + 1) * C_out",
    summary:
      "Each filter in a Conv2D layer consists of C_in 3x3 kernels plus 1 scalar bias, enabling each filter to specialize in a distinct visual motif.",
    networkContext: "Layer 1 has 32 filters (896 params), Layer 2 has 64 (18,496), Layer 3 has 128 (73,856).",
  },
  {
    id: 5,
    title: "Feature Maps",
    formula: "A^{(l)}_k = ReLU(W^{(l)}_k * A^{(l-1)} + b^{(l)}_k)",
    summary:
      "Each filter produces a 2D spatial activation grid indicating where that learned pattern occurs in the input.",
    networkContext: "Visualized directly from real layer activations in Module 7.",
  },
  {
    id: 6,
    title: "Stride & Same Padding",
    formula: "H_out = ceil(H_in / stride)",
    summary:
      "Padding='same' pads image borders with zeros so stride=1 preserves spatial dimensions (128x128 -> 128x128) across every Conv2D layer.",
    networkContext: "All three Conv2D layers use kernel=3x3, stride=1, padding='same'.",
  },
  {
    id: 7,
    title: "ReLU Activation",
    formula: "ReLU(z) = max(0, z)",
    summary:
      "Rectified Linear Unit introduces non-linearity while keeping positive gradients equal to 1, mitigating vanishing gradients in deep networks.",
    networkContext: "Applied after all three Conv2D layers and the 128-unit Dense layer.",
  },
  {
    id: 8,
    title: "Max Pooling",
    formula: "P[i, j, k] = max_{u,v in {0,1}} A[2i+u, 2j+v, k]",
    summary:
      "2x2 MaxPooling halves spatial width and height, reduces computation by 4x per block, and provides local translation invariance.",
    networkContext: "Spatial dims progress: 128x128 -> 64x64 -> 32x32 -> 16x16.",
  },
  {
    id: 9,
    title: "Flattening",
    formula: "f = vec(P_3) in R^{16 x 16 x 128} = R^{32768}",
    summary:
      "Reshapes the final 3D spatial tensor into a 1D feature vector for dense classification.",
    networkContext: "16 * 16 * 128 = 32,768 features enter the Dense(128) layer.",
  },
  {
    id: 10,
    title: "Fully Connected (Dense) Layers",
    formula: "h = ReLU(W_d f + b_d),  Params = (32768 + 1) * 128 = 4,194,432",
    summary:
      "Connects every flattened spatial feature to 128 hidden neurons, accounting for ~97.8% of all trainable parameters.",
    networkContext: "Bridges spatial convolutional representations to the final binary logit.",
  },
  {
    id: 11,
    title: "Dropout Regularization",
    formula: "h_drop = (m * h) / (1 - p),  m ~ Bernoulli(1 - p),  p = 0.5",
    summary:
      "Randomly zeroes 50% of hidden units during training only (disabled during validation/inference) to prevent co-adaptation and overfitting.",
    networkContext: "Dropout(0.5) sits between Dense(128) and the Sigmoid output.",
  },
  {
    id: 12,
    title: "Sigmoid Activation",
    formula: "sigma(z) = 1 / (1 + e^{-z}) in (0, 1)",
    summary:
      "Maps the scalar logit z = w^T h + b to a valid probability P(Dog | image). Threshold 0.5 assigns Dog (>=0.5) or Cat (<0.5).",
    networkContext: "Output Dense(1, sigmoid) adds (128 + 1) * 1 = 129 parameters.",
  },
  {
    id: 13,
    title: "Binary Cross-Entropy Loss",
    formula: "L(y, p) = -[y * log(p) + (1 - y) * log(1 - p)]",
    summary:
      "Measures KL divergence between ground-truth binary label y in {0,1} and predicted probability p, strongly penalizing confident mistakes.",
    networkContext: "Minimized across epochs and monitored on validation loss for checkpointing.",
  },
  {
    id: 14,
    title: "Backpropagation",
    formula: "dL/dW^{(l)} = (dL/dZ^{(l)}) * (dZ^{(l)}/dW^{(l)})",
    summary:
      "Applies the chain rule backward from Binary Cross-Entropy through Dense and Conv2D layers to compute exact parameter gradients.",
    networkContext: "TensorFlow's automatic differentiation computes gradients for all 4,287,809 weights.",
  },
  {
    id: 15,
    title: "Gradient Descent",
    formula: "theta_{t+1} = theta_t - eta * grad_theta L(theta_t)",
    summary:
      "Iteratively updates weights in the opposite direction of the loss gradient scaled by learning rate eta.",
    networkContext: "Evaluated per mini-batch (batch_size) across each training epoch.",
  },
  {
    id: 16,
    title: "Adam Optimizer",
    formula: "m_t = b1*m_{t-1} + (1-b1)*g_t;  v_t = b2*v_{t-1} + (1-b2)*g_t^2",
    summary:
      "Combines momentum (first moment) and RMSProp adaptive scaling (second moment) with bias correction for fast, stable convergence.",
    networkContext: "Configured with user-selected learning rate (default 0.001).",
  },
  {
    id: 17,
    title: "Overfitting & Regularization",
    formula: "Generalization Gap = Loss_val - Loss_train",
    summary:
      "Overfitting occurs when training loss falls while validation loss rises. Dropout(0.5), EarlyStopping, and best-checkpoint saving control it.",
    networkContext: "Untouched test split (10%) verifies true out-of-sample generalization.",
  },
  {
    id: 18,
    title: "Data Augmentation",
    formula: "X_aug = T_rand(X_train),  val & test remain untransformed",
    summary:
      "Applies label-preserving horizontal flips and mild brightness/contrast perturbations strictly to training batches to expand effective diversity.",
    networkContext: "Never applied to validation or test splits to maintain zero data leakage.",
  },
  {
    id: 19,
    title: "Grad-CAM Explainability",
    formula: "alpha_k^c = (1/Z) sum_{i,j} d(score_c)/dA_{ij}^k;  L^c = ReLU(sum_k alpha_k^c A^k)",
    summary:
      "Weights final Conv2D feature maps by global-average-pooled class gradients. Using pre-sigmoid logits (+/- z) avoids sigmoid saturation.",
    networkContext: "Computed on conv2d_3 (32x32x128) and upsampled to the original image.",
  },
];

export function MathHandbookModal({ open, onClose }: { open: boolean; onClose: () => void }) {
  const [selectedId, setSelectedId] = useState<number>(1);
  if (!open) return null;

  const activeTopic = TOPICS.find((t) => t.id === selectedId) ?? TOPICS[0];

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
      <div className="lab-panel flex max-h-[88vh] w-full max-w-5xl flex-col overflow-hidden rounded-2xl shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-800 px-6 py-4">
          <div className="flex items-center gap-2.5">
            <BookOpen className="h-5 w-5 text-violet-400" />
            <div>
              <h2 className="text-base font-semibold text-slate-100">
                CNN Mathematical Learning Handbook
              </h2>
              <p className="text-xs text-slate-400">
                19 foundational topics mapped directly to the 3-Conv2D Vision AI Laboratory network
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="grid min-h-0 flex-1 grid-cols-1 md:grid-cols-3">
          <div className="overflow-y-auto border-b border-slate-800 p-3 md:border-b-0 md:border-r">
            <div className="space-y-1">
              {TOPICS.map((t) => (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setSelectedId(t.id)}
                  className={cn(
                    "w-full rounded-lg px-3 py-2 text-left text-xs transition",
                    t.id === activeTopic.id
                      ? "bg-violet-500/20 text-violet-200 border border-violet-500/30 font-medium"
                      : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
                  )}
                >
                  <span className="mr-1.5 font-mono text-slate-500">
                    {String(t.id).padStart(2, "0")}.
                  </span>
                  {t.title}
                </button>
              ))}
            </div>
          </div>

          <div className="overflow-y-auto p-6 md:col-span-2">
            <div className="text-xs font-mono uppercase tracking-wider text-violet-400">
              Topic {activeTopic.id} of {TOPICS.length}
            </div>
            <h3 className="mt-1 text-xl font-bold text-slate-100">{activeTopic.title}</h3>

            <div className="mt-4 rounded-xl border border-cyan-500/30 bg-slate-950/80 p-4 font-mono text-sm text-cyan-300">
              {activeTopic.formula}
            </div>

            <div className="mt-5 space-y-4 text-sm leading-relaxed text-slate-300">
              <div>
                <h4 className="mb-1 text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Mathematical Intuition
                </h4>
                <p>{activeTopic.summary}</p>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
                <h4 className="mb-1 text-xs font-semibold uppercase tracking-wider text-emerald-400">
                  In Vision AI Laboratory
                </h4>
                <p className="text-slate-200">{activeTopic.networkContext}</p>
              </div>

              <div>
                <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Network Tensor Progression
                </h4>
                <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px]">
                  {[
                    "128×128×3",
                    "Conv32: 128×128×32",
                    "Pool: 64×64×32",
                    "Conv64: 64×64×64",
                    "Pool: 32×32×64",
                    "Conv128: 32×32×128",
                    "Pool: 16×16×128",
                    "Flat: 32,768",
                    "Dense: 128",
                    "Drop: 0.5",
                    "Sigmoid: 1",
                  ].map((step, idx) => (
                    <span
                      key={step}
                      className="rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-slate-300"
                    >
                      {idx > 0 ? "→ " : ""}
                      {step}
                    </span>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
