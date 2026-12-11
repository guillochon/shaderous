// Makes the shaders of the evolving metric from its reference kernel (src/reference/z4c_kernel.ts):
// the kernel's per-cell functions are run once on symbols instead of numbers, with every loop
// unrolled as it runs, and the record of what was computed is written out as straight-line WGSL.
// The shader's arithmetic is then the reference's, operation for operation, and nothing in it
// indexes an array at run time (function-local arrays are slow, and crash some drivers).
//
// The kernel's convention (see its head) says which arithmetic is real: everything outside
// [index] brackets, for-loop headers and "(...) | 0". That arithmetic, the comparisons, the
// conditional expressions and Math.sqrt/Math.cbrt are rewritten to calls on a recorder; what is
// left runs as plain JavaScript. Choices on the stencils (order, upwind, koOrder) are made here;
// the coefficients and the gauge are symbols and reach the shader as uniforms.

/* eslint-disable @typescript-eslint/no-explicit-any */

/** The fields of the six textures, four a texture (the last holds two). */
const NF = 22;
const S = 64; // the side of the pretend grid the kernel indexes (with its 3 ghost layers)

interface Node {
  id: number;
  op: string;
  args: (Node | number)[];
  text?: string; // leaves: the WGSL that names them
  bool?: boolean;
}
type Val = Node | number;
type Cond = Node | boolean;

class Recorder {
  nodes = new Map<string, Node>();
  next = 0;
  private key(v: Val | Cond): string {
    return typeof v === 'object' ? `#${v.id}` : String(v);
  }
  node(op: string, args: Val[], bool = false, text?: string): Node {
    const k = `${op}(${args.map((a) => this.key(a)).join(',')})${text ?? ''}`;
    let n = this.nodes.get(k);
    if (!n) this.nodes.set(k, (n = { id: this.next++, op, args, bool, text }));
    return n;
  }
  leaf(text: string, bool = false): Node {
    return this.node('leaf', [], bool, text);
  }
  private num(a: Val, b: Val): boolean {
    return typeof a === 'number' && typeof b === 'number';
  }
  // Numbers fold as the float32 reference computes them. x + 0, x * 1 and x * 0 are exact.
  add(a: Val, b: Val): Val {
    if (this.num(a, b)) return Math.fround((a as number) + (b as number));
    if (a === 0) return b;
    if (b === 0) return a;
    return this.node('+', [a, b]);
  }
  sub(a: Val, b: Val): Val {
    if (this.num(a, b)) return Math.fround((a as number) - (b as number));
    if (b === 0) return a;
    if (a === 0) return this.neg(b);
    return this.node('-', [a, b]);
  }
  mul(a: Val, b: Val): Val {
    if (this.num(a, b)) return Math.fround((a as number) * (b as number));
    if (a === 0 || b === 0) return 0;
    if (a === 1) return b;
    if (b === 1) return a;
    return this.node('*', [a, b]);
  }
  div(a: Val, b: Val): Val {
    if (this.num(a, b)) return Math.fround((a as number) / (b as number));
    if (a === 0) return 0;
    if (b === 1) return a;
    return this.node('/', [a, b]);
  }
  neg(a: Val): Val {
    return typeof a === 'number' ? -a : this.node('neg', [a]);
  }
  sqrt(a: Val): Val {
    return typeof a === 'number' ? Math.fround(Math.sqrt(a)) : this.node('sqrt', [a]);
  }
  cbrt(a: Val): Val {
    return typeof a === 'number' ? Math.fround(Math.cbrt(a)) : this.node('cbrt', [a]);
  }
  cmp(op: string, a: any, b: any): Cond {
    const sym = (v: any) => typeof v === 'object' && v !== null && 'op' in v;
    if (!sym(a) && !sym(b)) {
      return op === '==' ? a === b : op === '!=' ? a !== b : op === '>' ? a > b : op === '<' ? a < b : op === '>=' ? a >= b : a <= b;
    }
    return this.node(op, [a, b], true);
  }
  sel(c: Cond, a: () => Val, b: () => Val): Val {
    if (typeof c === 'boolean') return c ? a() : b();
    const x = a();
    const y = b();
    if (x === y) return x;
    return this.node('sel', [c, x, y]);
  }
  arr(n: number): number[] {
    return new Array(n).fill(0);
  }
}

/** The kernel's source with its real arithmetic turned into calls on `$`, as JavaScript. */
async function instrument(source: string): Promise<string> {
  const mod: any = await import(/* @vite-ignore */ 'typescript' as string);
  const ts: any = mod.default ?? mod;
  const K = ts.SyntaxKind;
  const f = ts.factory;
  const call = (name: string, args: any[]) => f.createCallExpression(f.createPropertyAccessExpression(f.createIdentifier('$'), name), undefined, args);
  const arith = new Map([[K.PlusToken, 'add'], [K.MinusToken, 'sub'], [K.AsteriskToken, 'mul'], [K.SlashToken, 'div']]);
  const compound = new Map([[K.PlusEqualsToken, 'add'], [K.MinusEqualsToken, 'sub'], [K.AsteriskEqualsToken, 'mul'], [K.SlashEqualsToken, 'div']]);
  const compare = new Map([[K.EqualsEqualsEqualsToken, '=='], [K.ExclamationEqualsEqualsToken, '!='], [K.GreaterThanToken, '>'], [K.LessThanToken, '<'], [K.GreaterThanEqualsToken, '>='], [K.LessThanEqualsToken, '<=']]);
  const arrow = (e: any) => f.createArrowFunction(undefined, undefined, [], undefined, undefined, e);
  const transformer = (ctx: any) => {
    const visit = (node: any): any => {
      if (ts.isElementAccessExpression(node)) return f.updateElementAccessExpression(node, visit(node.expression), node.argumentExpression);
      if (ts.isForStatement(node)) return f.updateForStatement(node, node.initializer, node.condition, node.incrementor, visit(node.statement));
      if (ts.isBinaryExpression(node)) {
        const op = node.operatorToken.kind;
        if (op === K.BarToken && ts.isNumericLiteral(node.right) && node.right.text === '0') return node;
        if (arith.has(op)) return call(arith.get(op)!, [visit(node.left), visit(node.right)]);
        if (compare.has(op)) return call('cmp', [f.createStringLiteral(compare.get(op)!), visit(node.left), visit(node.right)]);
        if (compound.has(op)) {
          const left = visit(node.left);
          return f.createBinaryExpression(left, K.EqualsToken, call(compound.get(op)!, [left, visit(node.right)]));
        }
      }
      if (ts.isConditionalExpression(node)) return call('sel', [visit(node.condition), arrow(visit(node.whenTrue)), arrow(visit(node.whenFalse))]);
      if (ts.isPrefixUnaryExpression(node) && node.operator === K.MinusToken && !ts.isNumericLiteral(node.operand)) return call('neg', [visit(node.operand)]);
      if (ts.isCallExpression(node) && ts.isPropertyAccessExpression(node.expression) && ts.isIdentifier(node.expression.expression) && node.expression.expression.text === 'Math') {
        const name = node.expression.name.text;
        if (name === 'sqrt' || name === 'cbrt') return call(name, [visit(node.arguments[0])]);
      }
      if (ts.isNewExpression(node) && ts.isIdentifier(node.expression) && node.expression.text === 'Float64Array') return call('arr', [node.arguments[0]]);
      return ts.visitEachChild(node, visit, ctx);
    };
    return (sf: any) => ts.visitNode(sf, visit);
  };
  const sf = ts.createSourceFile('kernel.ts', source, ts.ScriptTarget.ES2022, true, ts.ScriptKind.TS);
  const out = ts.transform(sf, [transformer]);
  const text = ts.createPrinter({ removeComments: true }).printFile(out.transformed[0]);
  out.dispose();
  return ts.transpileModule(text, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 } }).outputText;
}

const lit = (v: number) => {
  const s = String(v);
  const t = /[.e]/.test(s) || !Number.isFinite(v) ? s : `${s}.0`;
  return v < 0 ? `(${t})` : t;
};
const XYZW = 'xyzw';

/** The WGSL statements that compute `outs`, and the expression of each. */
function emit(outs: Val[]): { body: string; exprs: string[] } {
  const lines: string[] = [];
  const done = new Map<number, string>();
  const ex = (v: Val): string => {
    if (typeof v === 'number') return lit(v);
    const have = done.get(v.id);
    if (have) return have;
    let name: string;
    if (v.op === 'leaf') name = v.text!;
    else {
      const a = v.args.map(ex);
      const rhs =
        v.op === 'neg' ? `-${a[0]}`
        : v.op === 'sqrt' ? `sqrt(${a[0]})`
        : v.op === 'cbrt' ? `pow(${a[0]}, 1.0 / 3.0)`
        : v.op === 'sel' ? `select(${a[2]}, ${a[1]}, ${a[0]})`
        : `${a[0]} ${v.op} ${a[1]}`;
      name = `t${v.id}`;
      lines.push(`  let ${name} = ${rhs};`);
    }
    done.set(v.id, name);
    return name;
  };
  // Built without recursion past the stack: operands are visited before their users by id order.
  const exprs = outs.map(ex);
  return { body: lines.join('\n'), exprs };
}

const pack = (exprs: string[], n: number) => {
  const groups: string[] = [];
  for (let q = 0; q < n; q += 4) groups.push(`vec4f(${[0, 1, 2, 3].map((c) => exprs[q + c] ?? '0.0').join(', ')})`);
  return groups.join(', ');
};

/**
 * The generated shader files of the evolving metric, by registry path: the rate of a cell, its
 * constraints, the algebraic constraints, and how each texture's fields change sign in a mirror.
 */
export async function z4cShaders(source: string, from: string): Promise<Record<string, string>> {
  const js = await instrument(source);
  const load = (): { $: Recorder; k: any } => {
    const $ = new Recorder();
    const k: any = {};
    new Function('exports', '$', js)(k, $);
    k.strides({ nx: S - 6, ny: S - 6, nz: S - 6 });
    return { $, k };
  };
  const N = S * S * S;
  const center = S / 2 + S * (S / 2) + S * S * (S / 2);
  // The uniform's members (gr/z4c.wgsl), and the stencils chosen in plans/evolving-metric.md section 4.
  const params = ($: Recorder) => ({
    order: 4, upwind: 0, koOrder: 4,
    sigma: $.leaf('ZP.sigma'), kappa1: $.leaf('ZP.kappa1'), kappa2: $.leaf('ZP.kappa2'), eta: $.leaf('ZP.eta'),
    z4: $.leaf('ZP.z4'), slicing: $.leaf('ZP.slicing'), shift: $.leaf('ZP.shift'),
  });
  const head = (what: string) => `// Generated from ${from} by npm run gen (tests/unit/trace_wgsl.ts): ${what}.\n// Do not edit.\n`;

  // A cell's neighbours, read through z4c_src and z4c_tex* (gr/z4c.wgsl), one line a texel.
  const stencil = ($: Recorder) => {
    const texels = new Map<string, string>();
    const u = new Proxy({}, {
      get: (_t, prop) => {
        const key = Number(prop);
        const f = Math.floor(key / N);
        let rem = key - f * N - center;
        const dk = Math.round(rem / (S * S));
        rem -= dk * S * S;
        const dj = Math.round(rem / S);
        const di = rem - dj * S;
        const tex = f >> 2;
        const id = `${tex}:${di},${dj},${dk}`;
        if (!texels.has(id)) texels.set(id, `u${tex}_${texels.size}`);
        return $.leaf(`${texels.get(id)}.${XYZW[f & 3]}`);
      },
    });
    // Where each neighbour is read from (the box's edges folded in) is worked out once for the six textures.
    const lets = () => {
      const srcs = new Map<string, string>();
      const lines: string[] = [];
      for (const [id, name] of texels) {
        const [tex, off] = id.split(':');
        if (!srcs.has(off)) {
          srcs.set(off, `s${srcs.size}`);
          lines.push(`  let ${srcs.get(off)} = z4c_src(c + vec3i(${off}));`);
        }
        lines.push(`  let ${name} = z4c_tex${tex}(${srcs.get(off)});`);
      }
      return lines.join('\n');
    };
    return { u, lets };
  };

  const files: Record<string, string> = {};
  {
    const { $, k } = load();
    const st = stencil($);
    k.rate(st.u, N, center, $.leaf('dx'), params($), $.leaf('x'), $.leaf('y'), $.leaf('z'), $.leaf('edge', true));
    const { body, exprs } = emit(k.OUT);
    files['gr/z4c_rate.wgsl'] =
      head('the rate of change of the 22 fields of one cell') +
      `fn z4c_rate(c: vec3i, dx: f32, x: f32, y: f32, z: f32, edge: bool) -> Z4cSet {\n${st.lets()}\n${body}\n  return Z4cSet(${pack(exprs, NF)});\n}\n`;
  }
  {
    const { $, k } = load();
    const st = stencil($);
    k.cell(st.u, N, center, $.leaf('dx'), params($));
    const { body, exprs } = emit(k.CON);
    files['gr/z4c_con.wgsl'] =
      head('the constraints of one cell (Hamiltonian, momentum, Gamma~ - Gamma~(metric), Theta)') +
      `fn z4c_con(c: vec3i, dx: f32) -> array<vec4f, 2> {\n${st.lets()}\n${body}\n  return array<vec4f, 2>(${pack(exprs, 8)});\n}\n`;
  }
  {
    const { $, k } = load();
    const st = stencil($);
    k.weyl(st.u, N, center, $.leaf('dx'), params($));
    const { body, exprs } = emit(k.WEYL);
    files['gr/z4c_weyl.wgsl'] =
      head('the electric and magnetic parts of the Weyl tensor of one cell') +
      `fn z4c_weyl(c: vec3i, dx: f32) -> array<vec4f, 3> {\n${st.lets()}\n${body}\n  return array<vec4f, 3>(${pack(exprs, 12)});\n}\n`;
  }
  {
    const { $, k } = load();
    const written = new Map<number, Val>();
    const field = (prop: string | symbol) => Math.floor(Number(prop) / N);
    const u = new Proxy({}, {
      get: (_t, prop) => written.get(field(prop)) ?? $.leaf(`v.t${field(prop) >> 2}.${XYZW[field(prop) & 3]}`),
      set: (_t, prop, value) => (written.set(field(prop), value), true),
    });
    k.enforceCell(u, N, center, params($));
    const outs: Val[] = [];
    for (let f = 0; f < NF; f++) outs.push(written.get(f) ?? $.leaf(`v.t${f >> 2}.${XYZW[f & 3]}`));
    const { body, exprs } = emit(outs);
    files['gr/z4c_enforce.wgsl'] =
      head('the algebraic constraints of one cell (det gamma~ = 1, A~ trace-free, Theta zero for BSSN)') +
      `fn z4c_enforce(v: Z4cSet) -> Z4cSet {\n${body}\n  return Z4cSet(${pack(exprs, NF)});\n}\n`;
  }
  {
    const { k } = load();
    let text = head('how the fields of each texture change sign in a mirror normal to x, y and z');
    for (let tex = 0; tex < 6; tex++) {
      const rows = [0, 1, 2].map((a) => `vec4f(${[0, 1, 2, 3].map((c) => lit(tex * 4 + c < NF ? k.PAR[(tex * 4 + c) * 3 + a] : 1)).join(', ')})`);
      text += `const Z4C_PAR${tex} = mat3x4f(${rows.join(', ')});\n`;
    }
    files['gr/z4c_par.wgsl'] = text;
  }
  return files;
}
