// Class colours, shared by the decision boundary, the data points and the legend.
// Chosen to stay distinct from each other in both themes.

export const CLASS_COLORS: [number, number, number][] = [
  [99, 102, 241], // indigo-500
  [16, 185, 129], // emerald-500
  [245, 158, 11], // amber-500
  [244, 63, 94], // rose-500
  [14, 165, 233], // sky-500
];

export const classColor = (k: number) => `rgb(${CLASS_COLORS[k % CLASS_COLORS.length].join(" ")})`;
