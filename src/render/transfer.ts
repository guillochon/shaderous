// Transfer function: a color map plus a piecewise-linear opacity curve, baked to 256 RGBA texels.

type RGB = [number, number, number];

// Control points (0-255), spaced evenly and interpolated linearly. The maps beyond the first
// few are sampled from matplotlib's: 17 points for the smooth ones, 33 where the hue turns
// quickly (turbo, cubehelix, twilight).
export const COLORMAPS: Record<string, RGB[]> = {
  // Sequential
  inferno: [
    [0, 0, 4], [31, 12, 72], [85, 15, 109], [136, 34, 106], [186, 54, 85],
    [227, 89, 51], [249, 140, 10], [249, 201, 50], [252, 255, 164],
  ],
  magma: [
    [0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129], [181, 54, 122],
    [229, 80, 100], [251, 135, 97], [254, 194, 135], [252, 253, 191],
  ],
  plasma: [
    [13, 8, 135], [49, 5, 151], [76, 2, 161], [102, 0, 167], [126, 3, 168], [149, 17, 161],
    [170, 35, 149], [188, 53, 135], [204, 71, 120], [218, 90, 106], [230, 108, 92], [240, 128, 78],
    [248, 149, 64], [253, 172, 51], [253, 197, 39], [248, 223, 37], [240, 249, 33],
  ],
  viridis: [
    [68, 1, 84], [71, 44, 122], [59, 81, 139], [44, 113, 142], [33, 144, 141],
    [39, 173, 129], [92, 200, 99], [170, 220, 50], [253, 231, 37],
  ],
  cividis: [
    [0, 34, 78], [0, 46, 106], [26, 56, 111], [50, 67, 109], [67, 78, 108], [83, 90, 109],
    [97, 101, 111], [111, 112, 115], [125, 124, 120], [140, 136, 120], [155, 148, 118], [171, 160, 114],
    [188, 174, 108], [205, 187, 99], [222, 201, 88], [240, 216, 70], [254, 232, 56],
  ],
  turbo: [
    [48, 18, 59], [57, 42, 115], [64, 64, 162], [68, 86, 199], [70, 107, 227], [70, 128, 246],
    [66, 148, 255], [55, 168, 250], [40, 188, 235], [28, 205, 216], [24, 221, 194], [31, 233, 175],
    [50, 242, 152], [78, 249, 125], [109, 254, 98], [139, 255, 75], [164, 252, 60], [185, 246, 53],
    [205, 236, 52], [223, 223, 55], [238, 207, 58], [248, 190, 57], [253, 172, 52], [254, 150, 43],
    [251, 126, 33], [244, 102, 23], [235, 80, 14], [223, 63, 8], [208, 47, 5], [190, 33, 2],
    [169, 22, 1], [146, 11, 1], [122, 4, 3],
  ],
  cubehelix: [
    [0, 0, 0], [12, 5, 14], [21, 11, 29], [25, 19, 45], [27, 30, 59], [25, 42, 70],
    [23, 55, 77], [21, 70, 78], [22, 83, 76], [26, 96, 70], [35, 106, 62], [49, 114, 54],
    [68, 119, 49], [90, 122, 47], [114, 123, 50], [138, 122, 59], [161, 121, 74], [181, 121, 94],
    [197, 122, 118], [207, 126, 143], [212, 132, 169], [212, 141, 193], [209, 152, 212], [204, 166, 228],
    [198, 180, 238], [194, 195, 242], [193, 209, 243], [196, 221, 242], [203, 232, 240], [214, 240, 239],
    [227, 246, 240], [242, 251, 246], [255, 255, 255],
  ],
  hot: [
    [0, 0, 0], [32, 0, 0], [64, 0, 0], [96, 0, 0], [128, 0, 0], [160, 32, 0],
    [192, 64, 0], [224, 96, 0], [255, 128, 1], [255, 160, 33], [255, 192, 65], [255, 224, 97],
    [255, 255, 129], [255, 255, 161], [255, 255, 193], [255, 255, 225], [255, 255, 255],
  ],
  // Diverging: two hues meeting at a light center, for signed fields
  coolwarm: [
    [59, 76, 192], [78, 104, 216], [98, 130, 234], [119, 154, 247], [141, 176, 254], [163, 194, 254],
    [185, 208, 249], [204, 217, 237], [221, 220, 220], [236, 211, 197], [245, 196, 172], [247, 176, 147],
    [244, 152, 122], [235, 125, 98], [221, 95, 75], [202, 59, 55], [180, 4, 38],
  ],
  'blue-red': [
    [33, 60, 130], [70, 120, 190], [140, 180, 225], [215, 228, 238], [245, 245, 245],
    [244, 215, 195], [233, 150, 115], [200, 80, 65], [150, 25, 35],
  ],
  spectral: [
    [94, 79, 162], [66, 115, 179], [63, 151, 183], [96, 187, 168], [137, 208, 164], [179, 224, 162],
    [216, 239, 155], [240, 249, 167], [255, 254, 190], [254, 235, 157], [254, 210, 127], [253, 179, 101],
    [248, 140, 81], [239, 102, 69], [220, 72, 76], [190, 37, 74], [158, 1, 66],
  ],
  // Cyclic: the two ends meet, for angles and phases. hue: the color wheel at full saturation
  // (the hypervolume's place along w, src/hyper/sim_n.ts)
  hue: [[255, 0, 0], [255, 255, 0], [0, 255, 0], [0, 255, 255], [0, 0, 255], [255, 0, 255], [255, 0, 0]],
  twilight: [
    [226, 217, 226], [215, 215, 221], [196, 206, 212], [172, 194, 204], [149, 181, 199], [129, 166, 195],
    [114, 151, 193], [104, 135, 190], [98, 118, 186], [95, 100, 181], [94, 81, 173], [93, 61, 161],
    [89, 42, 143], [81, 27, 119], [69, 19, 92], [56, 17, 69], [47, 20, 54], [58, 17, 58],
    [74, 19, 66], [95, 23, 74], [116, 30, 79], [135, 39, 80], [152, 53, 80], [166, 69, 80],
    [178, 86, 82], [187, 105, 88], [194, 124, 99], [200, 144, 115], [204, 163, 137], [209, 182, 163],
    [216, 199, 190], [223, 212, 214], [226, 217, 226],
  ],
  // More of matplotlib's (sampled the same way), the rainbows, the single hues and the ColorBrewer diverging maps
  jet: [
    [0, 0, 128], [0, 0, 164], [0, 0, 200], [0, 0, 237], [0, 0, 255], [0, 32, 255],
    [0, 64, 255], [0, 96, 255], [0, 128, 255], [0, 160, 255], [0, 192, 255], [0, 224, 251],
    [22, 255, 225], [48, 255, 199], [73, 255, 173], [99, 255, 148], [125, 255, 122], [151, 255, 96],
    [177, 255, 70], [202, 255, 44], [228, 255, 19], [254, 237, 0], [255, 208, 0], [255, 178, 0],
    [255, 148, 0], [255, 119, 0], [255, 89, 0], [255, 59, 0], [255, 30, 0], [232, 0, 0],
    [196, 0, 0], [159, 0, 0], [128, 0, 0],
  ],
  rainbow: [
    [128, 0, 255], [112, 25, 255], [96, 50, 254], [80, 74, 252], [64, 98, 250], [48, 121, 247],
    [32, 142, 244], [16, 162, 240], [0, 181, 235], [16, 198, 230], [32, 213, 225], [48, 225, 218],
    [64, 236, 212], [80, 244, 204], [96, 250, 197], [112, 254, 188], [128, 255, 180], [144, 254, 171],
    [160, 250, 161], [176, 243, 151], [192, 235, 141], [208, 224, 130], [224, 211, 119], [240, 196, 108],
    [255, 179, 96], [255, 160, 85], [255, 140, 73], [255, 118, 61], [255, 95, 48], [255, 71, 36],
    [255, 47, 24], [255, 22, 11], [255, 0, 0],
  ],
  bone: [
    [0, 0, 0], [14, 14, 19], [28, 28, 39], [42, 42, 58], [56, 56, 78], [70, 70, 97],
    [84, 85, 116], [98, 104, 130], [112, 123, 144], [126, 143, 158], [140, 162, 172], [154, 181, 186],
    [169, 200, 200], [191, 214, 214], [213, 228, 228], [234, 242, 242], [255, 255, 255],
  ],
  copper: [
    [0, 0, 0], [20, 12, 8], [40, 25, 16], [59, 37, 24], [79, 50, 32], [99, 62, 40],
    [119, 75, 48], [138, 87, 56], [158, 100, 64], [178, 112, 72], [198, 125, 80], [217, 137, 88],
    [237, 150, 96], [255, 162, 103], [255, 175, 111], [255, 187, 119], [255, 199, 127],
  ],
  rdbu: [
    [103, 0, 31], [150, 15, 39], [187, 42, 52], [210, 88, 73], [229, 131, 104], [245, 172, 139],
    [251, 206, 183], [251, 230, 218], [246, 247, 247], [222, 235, 242], [192, 220, 235], [152, 200, 224],
    [104, 171, 208], [62, 140, 191], [40, 112, 177], [21, 80, 141], [5, 48, 97],
  ],
  rdylbu: [
    [165, 0, 38], [196, 30, 39], [222, 64, 46], [241, 102, 64], [249, 142, 82], [253, 181, 103],
    [254, 212, 133], [254, 236, 162], [254, 255, 192], [235, 247, 228], [209, 236, 244], [176, 220, 234],
    [142, 194, 220], [109, 164, 204], [79, 129, 186], [61, 91, 167], [49, 54, 149],
  ],
  blues: [
    [247, 251, 255], [234, 243, 251], [222, 235, 247], [210, 227, 243], [198, 219, 239], [178, 210, 232],
    [157, 202, 225], [132, 188, 219], [106, 174, 214], [86, 160, 206], [65, 145, 198], [49, 129, 189],
    [32, 112, 180], [20, 96, 168], [8, 80, 155], [8, 64, 130], [8, 48, 107],
  ],
  ylgnbu: [
    [255, 255, 217], [246, 251, 197], [237, 248, 177], [218, 240, 179], [198, 233, 180], [162, 219, 184],
    [126, 205, 187], [95, 193, 192], [64, 181, 196], [46, 163, 194], [29, 144, 192], [32, 118, 179],
    [34, 93, 168], [36, 72, 157], [36, 51, 146], [22, 40, 116], [8, 29, 88],
  ],
  ylorrd: [
    [255, 255, 204], [255, 246, 182], [255, 237, 160], [254, 227, 139], [254, 217, 118], [254, 197, 97],
    [254, 178, 76], [253, 159, 68], [253, 140, 60], [252, 108, 51], [252, 77, 42], [239, 51, 35],
    [226, 25, 28], [207, 12, 33], [187, 0, 38], [157, 0, 38], [128, 0, 38],
  ],
  greens: [
    [247, 252, 245], [238, 248, 234], [229, 245, 224], [214, 239, 208], [199, 233, 192], [180, 225, 173],
    [160, 217, 155], [138, 206, 136], [115, 196, 118], [90, 183, 105], [64, 170, 93], [49, 154, 80],
    [34, 138, 68], [17, 123, 56], [0, 108, 44], [0, 87, 35], [0, 68, 27],
  ],
  puor: [
    [127, 59, 8], [160, 77, 7], [190, 99, 10], [219, 125, 18], [239, 158, 60], [253, 189, 110],
    [254, 215, 162], [251, 233, 207], [246, 246, 247], [227, 228, 239], [206, 205, 228], [182, 176, 212],
    [152, 141, 190], [121, 103, 166], [93, 55, 144], [68, 23, 111], [45, 0, 75],
  ],
  seismic: [
    [0, 0, 76], [0, 0, 121], [0, 0, 166], [0, 0, 211], [1, 1, 255], [65, 65, 255],
    [129, 129, 255], [193, 193, 255], [255, 253, 253], [255, 189, 189], [255, 125, 125], [255, 61, 61],
    [254, 0, 0], [222, 0, 0], [190, 0, 0], [158, 0, 0], [128, 0, 0],
  ],
  piyg: [
    [142, 1, 82], [177, 17, 109], [203, 50, 137], [219, 108, 168], [232, 151, 196], [243, 188, 221],
    [250, 214, 234], [251, 233, 242], [247, 247, 246], [236, 246, 222], [217, 240, 188], [189, 227, 141],
    [154, 205, 97], [119, 181, 60], [88, 155, 40], [61, 127, 30], [39, 100, 25],
  ],

  gray: [[0, 0, 0], [255, 255, 255]],
};

export function sampleColormap(name: string, t: number, invert = false): RGB {
  const a = COLORMAPS[name] ?? COLORMAPS.inferno;
  const x = Math.min(1, Math.max(0, invert ? 1 - t : t)) * (a.length - 1);
  const i = Math.min(a.length - 2, Math.floor(x));
  const f = x - i;
  return [0, 1, 2].map((c) => a[i][c] + (a[i + 1][c] - a[i][c]) * f) as RGB;
}

/** A CSS gradient of a color map, left to right (the preview beside its name in a menu). */
export function cmapGradient(name: string, invert = false): string {
  const stops = Array.from({ length: 9 }, (_, i) => {
    const [r, g, b] = sampleColormap(name, i / 8, invert);
    return `rgb(${r | 0}, ${g | 0}, ${b | 0})`;
  });
  return `linear-gradient(90deg, ${stops.join(', ')})`;
}

export interface OpacityPoint {
  x: number; // field value in [0, 1]
  a: number; // opacity in [0, 1]
}

export const defaultOpacity = (): OpacityPoint[] => [
  { x: 0, a: 0 },
  { x: 0.25, a: 0.02 },
  { x: 0.6, a: 0.25 },
  { x: 1, a: 0.9 },
];

export function sampleOpacity(pts: OpacityPoint[], t: number): number {
  if (t <= pts[0].x) return pts[0].a;
  for (let i = 1; i < pts.length; i++) {
    if (t <= pts[i].x) {
      const w = (t - pts[i - 1].x) / Math.max(pts[i].x - pts[i - 1].x, 1e-9);
      return pts[i - 1].a + (pts[i].a - pts[i - 1].a) * w;
    }
  }
  return pts[pts.length - 1].a;
}

export function bakeTransfer(colormap: string, pts: OpacityPoint[], invert = false): Uint8Array<ArrayBuffer> {
  const out = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    const [r, g, b] = sampleColormap(colormap, t, invert);
    // Squaring gives finer control over faint, extended gas.
    const a = sampleOpacity(pts, t) ** 2;
    out.set([r, g, b, Math.round(255 * a)], i * 4);
  }
  return out;
}

/**
 * Small canvas editor for the opacity curve: drag points, double-click to add or remove.
 * Horizontal, the field value runs left to right and opacity upward; vertical (a color bar),
 * the value runs upward and opacity to the right.
 */
export class OpacityEditor {
  points = defaultOpacity();
  colormap = 'inferno';
  /** The ramp runs from its top to its bottom. */
  invert = false;
  /** The curve is drawn and can be edited (it matters only where the gas is drawn translucent). */
  editable = true;
  /**
   * Vertical, two bars side by side (a box past three dimensions' hypervolume): the field's value
   * in gray on the left, under the curve, and the color map on the right, for the place along w.
   */
  split = false;
  private drag = -1;

  constructor(
    private canvas: HTMLCanvasElement,
    private onChange: () => void,
    private vertical = false,
  ) {
    canvas.addEventListener('pointerdown', (e) => {
      if (!this.editable) return;
      this.drag = this.hit(e);
      if (this.drag >= 0) canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener('pointermove', (e) => {
      if (this.drag < 0) return;
      const [x, a] = this.toCurve(e);
      const p = this.points[this.drag];
      const lo = this.drag === 0 ? 0 : this.points[this.drag - 1].x + 0.01;
      const hi = this.drag === this.points.length - 1 ? 1 : this.points[this.drag + 1].x - 0.01;
      // End points stay pinned to the ends of the range.
      p.x = this.drag === 0 ? 0 : this.drag === this.points.length - 1 ? 1 : Math.min(hi, Math.max(lo, x));
      p.a = a;
      this.changed();
    });
    canvas.addEventListener('pointerup', () => (this.drag = -1));
    canvas.addEventListener('dblclick', (e) => {
      if (!this.editable) return;
      const i = this.hit(e);
      if (i > 0 && i < this.points.length - 1) {
        this.points.splice(i, 1);
      } else if (i < 0) {
        const [x, a] = this.toCurve(e);
        this.points.push({ x, a });
        this.points.sort((p, q) => p.x - q.x);
      }
      this.changed();
    });
    this.draw();
  }

  setEditable(on: boolean) {
    if (on === this.editable) return;
    this.editable = on;
    this.drag = -1;
    this.draw();
  }

  set(points: OpacityPoint[], colormap: string, invert = this.invert) {
    this.points = points;
    this.colormap = colormap;
    this.invert = invert;
    this.draw();
  }

  private changed() {
    this.draw();
    this.onChange();
  }

  private toCurve(e: PointerEvent | MouseEvent): [number, number] {
    const r = this.canvas.getBoundingClientRect();
    const u = (e.clientX - r.left) / r.width;
    const v = 1 - (e.clientY - r.top) / r.height;
    const [x, a] = this.vertical ? [v, u / this.curveShare] : [u, v];
    return [Math.min(1, Math.max(0, x)), Math.min(1, Math.max(0, a))];
  }

  /** The share of the width the curve spans: the gray bar's, when split. */
  private get curveShare(): number {
    return this.vertical && this.split ? 0.5 : 1;
  }

  /** A point of the curve in pixels from the canvas corner. */
  private at(p: OpacityPoint, w: number, h: number): [number, number] {
    return this.vertical ? [p.a * w * this.curveShare, (1 - p.x) * h] : [p.x * w, (1 - p.a) * h];
  }

  private hit(e: PointerEvent | MouseEvent): number {
    const r = this.canvas.getBoundingClientRect();
    return this.points.findIndex((p) => {
      const [px, py] = this.at(p, r.width, r.height);
      return Math.hypot(px - (e.clientX - r.left), py - (e.clientY - r.top)) < 9;
    });
  }

  draw() {
    const c = this.canvas;
    const dpr = Math.min(3, window.devicePixelRatio || 1);
    const w = c.clientWidth || (this.vertical ? 72 : 276);
    const h = c.clientHeight || (this.vertical ? 200 : 70);
    c.width = Math.round(w * dpr);
    c.height = Math.round(h * dpr);
    c.style.cursor = this.editable ? 'crosshair' : 'default';
    const g = c.getContext('2d')!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const len = this.vertical ? h : w;
    const split = this.vertical && this.split;
    // (Split: the gray bar, a gap, the color map's bar.)
    const half = Math.floor(w / 2);
    for (let i = 0; i < len; i++) {
      const t = i / Math.max(len - 1, 1);
      const [r, gg, b] = sampleColormap(this.colormap, this.vertical ? 1 - t : t, this.invert);
      g.fillStyle = `rgb(${r | 0},${gg | 0},${b | 0})`;
      if (split) {
        g.fillRect(half + 1, i, w - half - 1, 1);
        const k = Math.round(255 * (1 - t));
        g.fillStyle = `rgb(${k},${k},${k})`;
        g.fillRect(0, i, half - 1, 1);
      } else if (this.vertical) g.fillRect(0, i, w, 1);
      else g.fillRect(i, 0, 1, h);
    }
    if (split) {
      g.clearRect(half - 1, 0, 2, h);
      g.font = '600 11px system-ui, sans-serif';
      g.textAlign = 'center';
      g.textBaseline = 'middle';
      g.lineWidth = 3;
      g.strokeStyle = 'rgba(0,0,0,0.7)';
      g.fillStyle = '#fff';
      for (const [text, y] of [['w', h / 2], ['1', 8], ['0', h - 8]] as const) {
        g.strokeText(text, half + (w - half) / 2, y);
        g.fillText(text, half + (w - half) / 2, y);
      }
    }
    if (!this.editable) return;
    if (!this.vertical) {
      g.fillStyle = 'rgba(10,12,18,0.55)';
      g.fillRect(0, 0, w, h);
    }
    const pts = this.points.map((p) => this.at(p, w, h));
    // A dark edge keeps the curve visible over the bright end of a color map.
    for (const [style, width] of [['rgba(0,0,0,0.6)', 3.5], ['#fff', 1.5]] as const) {
      g.strokeStyle = style;
      g.lineWidth = width;
      g.beginPath();
      pts.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y)));
      g.stroke();
    }
    for (const [x, y] of pts) {
      g.beginPath();
      g.arc(x, y, 4, 0, 2 * Math.PI);
      g.fillStyle = '#fff';
      g.fill();
      g.strokeStyle = 'rgba(0,0,0,0.6)';
      g.lineWidth = 1;
      g.stroke();
    }
  }
}
