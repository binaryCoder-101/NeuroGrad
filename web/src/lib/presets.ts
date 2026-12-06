export interface Preset {
  /** Unique, used as the key and for "try this next" links. */
  name: string;
  group: string;
  blurb: string;
  src: string;
  values: Record<string, number>;
  /** Shown when the backward pass finishes: what to look at in the result. */
  notice: string;
  /** Name of another preset worth trying right after this one. */
  next?: { name: string; reason: string };
}

const NEURON_VALUES = { x1: 2, x2: 0, w1: -3, w2: 1, b: 6.8813735870195432 };

export const PRESETS: Preset[] = [
  {
    name: "Single neuron",
    group: "Basics",
    blurb: "tanh(x·w + b) with two inputs: the neuron from micrograd.",
    src: "n = x1*w1 + x2*w2 + b\no = tanh(n)",
    values: NEURON_VALUES,
    notice:
      "x2 has gradient 0.5 but w2 has exactly 0. A multiplication's gradient for one input is the other input's value, and x2 = 0, so changing w2 changes nothing. Set x2 to 1 and watch w2 wake up.",
  },

  {
    name: "Next-token loss",
    group: "Inside an LLM",
    blurb: "Softmax + cross-entropy over three candidate tokens: the loss language models train on.",
    src: "e1 = exp(z1)\ne2 = exp(z2)\ne3 = exp(z3)\np = e1 / (e1 + e2 + e3)\nloss = -log(p)",
    values: { z1: 2, z2: 1, z3: 0.1 },
    notice:
      "The gradients are probability minus target. Token 1 is correct, so z1.grad = 0.659 − 1 = −0.341, while the wrong tokens get their own probabilities (0.242 and 0.099). Gradient descent raises the right score and lowers the others, in proportion to how likely they were. Also note e1 feeds both the numerator and the denominator, so its gradient accumulates.",
  },
  {
    name: "Attention",
    group: "Inside an LLM",
    blurb: "One query attending to two tokens: the core operation of a transformer, in scalars.",
    src: "s1 = q*k1\ns2 = q*k2\ne1 = exp(s1)\ne2 = exp(s2)\na1 = e1 / (e1 + e2)\na2 = e2 / (e1 + e2)\nout = a1*v1 + a2*v2",
    values: { q: 1, k1: 2, k2: -1, v1: 3, v2: -2 },
    notice:
      "v1.grad = 0.953 and v2.grad = 0.047: exactly the attention weights a1 and a2. The token the query attends to receives almost all of the learning signal. Drag k2 up toward 2 and the weights, and the gradients, even out.",
  },

  {
    name: "Vanishing gradients",
    group: "Training problems",
    blurb: "Four saturated tanh layers in a row. The gradient fades before it reaches the start.",
    src: "h1 = tanh(w1*x)\nh2 = tanh(w2*h1)\nh3 = tanh(w3*h2)\nout = tanh(w4*h3)",
    values: { x: 1, w1: 3, w2: 3, w3: 3, w4: 3 },
    notice:
      "Look at the weights from the last layer back: w4 gets 0.0101, w3 0.0003, w2 0.00001, w1 0.0000003. Each saturated tanh multiplies the gradient by about 0.03, so early layers barely learn. Set every weight to 0.5 to see a healthy network.",
    next: {
      name: "Residual connection",
      reason: "Same weights, but with a + x shortcut around each layer.",
    },
  },
  {
    name: "Residual connection",
    group: "Training problems",
    blurb: "The same network with a shortcut around each layer, as in every transformer block.",
    src: "h1 = x + tanh(w1*x)\nh2 = h1 + tanh(w2*h1)\nout = h2 + tanh(w3*h2)",
    values: { x: 1, w1: 3, w2: 3, w3: 3 },
    notice:
      "x.grad is 1.03 instead of about 0. The + shortcut hands the gradient straight back through the saturated layers, unattenuated, so the signal reaches the input intact. (The weights inside the saturated tanh units still learn slowly.) This is why transformers wrap every block in a residual connection.",
    next: {
      name: "Vanishing gradients",
      reason: "Compare with the same network without shortcuts.",
    },
  },
  {
    name: "Dead ReLU",
    group: "Training problems",
    blurb: "A neuron whose input is negative passes no gradient, so it can't recover.",
    src: "h = relu(w*x + b)\nloss = (h - y)**2",
    values: { w: 0.5, x: 2, b: -3, y: 1 },
    notice:
      "w, x and b all have exactly 0 gradient: the ReLU's input is negative, so it blocks everything behind it. Only y (the target) still gets a gradient. Drag b above −1 and the neuron comes back to life.",
  },
];

export const GROUPS = [...new Set(PRESETS.map((p) => p.group))];

export function findPreset(name: string): Preset | undefined {
  return PRESETS.find((p) => p.name === name);
}

/** The preset whose formula is currently in the editor, if any. */
export function presetForSource(src: string): Preset | undefined {
  return PRESETS.find((p) => p.src === src);
}

/** True when ``values`` still equals the preset's starting values (notice numbers apply). */
export function atStartingValues(preset: Preset, values: Record<string, number>): boolean {
  const keys = Object.keys(preset.values);
  return keys.length === Object.keys(values).length && keys.every((k) => values[k] === preset.values[k]);
}
