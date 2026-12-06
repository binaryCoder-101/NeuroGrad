// Encode the current formula and input values into the URL hash so a link
// reproduces exactly what you were looking at.

export interface Shared {
  src: string;
  values: Record<string, number>;
}

export function encodeShare(shared: Shared): string {
  const bytes = new TextEncoder().encode(JSON.stringify(shared));
  let binary = "";
  for (const b of bytes) binary += String.fromCharCode(b);
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

export function decodeShare(hash: string): Shared | null {
  const match = /^#e=([A-Za-z0-9_-]+)$/.exec(hash);
  if (!match) return null;
  try {
    const binary = atob(match[1].replace(/-/g, "+").replace(/_/g, "/"));
    const bytes = Uint8Array.from(binary, (c) => c.charCodeAt(0));
    const parsed = JSON.parse(new TextDecoder().decode(bytes));
    if (typeof parsed?.src !== "string" || typeof parsed?.values !== "object") return null;
    const values: Record<string, number> = {};
    for (const [k, v] of Object.entries(parsed.values)) {
      if (typeof v === "number" && Number.isFinite(v)) values[k] = v;
    }
    return { src: parsed.src, values };
  } catch {
    return null;
  }
}
