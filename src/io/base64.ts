// Bytes as base64 for the page's API (ui/api.ts), which hands large arrays to a caller driving
// the browser through its debugging protocol.

const B64 = new TextEncoder().encode('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/');
/**
 * Bytes as base64, worked out here: not through a Blob and FileReader, which lean on the
 * browser's blob storage. On a GPU node a run's checkpoint found that storage broken
 * (NotReadableError) after a large download (snapshotDownload) failed, and the run died.
 */
export async function toBase64(bytes: Uint8Array): Promise<string> {
  const n = bytes.length;
  const out = new Uint8Array(Math.ceil(n / 3) * 4);
  let o = 0;
  let i = 0;
  for (; i + 2 < n; i += 3) {
    const v = (bytes[i] << 16) | (bytes[i + 1] << 8) | bytes[i + 2];
    out[o++] = B64[v >> 18];
    out[o++] = B64[(v >> 12) & 63];
    out[o++] = B64[(v >> 6) & 63];
    out[o++] = B64[v & 63];
  }
  if (i < n) {
    const v = (bytes[i] << 16) | ((i + 1 < n ? bytes[i + 1] : 0) << 8);
    out[o++] = B64[v >> 18];
    out[o++] = B64[(v >> 12) & 63];
    out[o++] = i + 1 < n ? B64[(v >> 6) & 63] : 61;
    out[o++] = 61;
  }
  return new TextDecoder('latin1').decode(out);
}
