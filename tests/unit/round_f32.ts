// Makes the float32 twin of a float64 reference kernel (src/reference/z4c_kernel.ts): the same
// source with every +, -, * and / and every Math.sqrt and Math.cbrt wrapped in Math.fround.
// With float32 inputs that is IEEE float32 arithmetic to the bit for the four operations and
// the square root (a double holds their exact result closely enough that one rounding gives the
// float32 answer). Left alone, as integer arithmetic: [index] brackets, for-loop headers, and
// expressions of the form "(...) | 0". The kernel keeps to that convention.

/* eslint-disable @typescript-eslint/no-explicit-any */
export async function roundToFloat32(source: string, from: string): Promise<string> {
  const mod: any = await import(/* @vite-ignore */ 'typescript' as string);
  const ts: any = mod.default ?? mod;
  const K = ts.SyntaxKind;
  const f = ts.factory;
  const arith = new Set([K.PlusToken, K.MinusToken, K.AsteriskToken, K.SlashToken]);
  const compound = new Map([
    [K.PlusEqualsToken, K.PlusToken],
    [K.MinusEqualsToken, K.MinusToken],
    [K.AsteriskEqualsToken, K.AsteriskToken],
    [K.SlashEqualsToken, K.SlashToken],
  ]);
  const fround = (e: any) => f.createCallExpression(f.createPropertyAccessExpression(f.createIdentifier('Math'), 'fround'), undefined, [e]);
  const isMath = (n: any, names: string[]) =>
    ts.isCallExpression(n) && ts.isPropertyAccessExpression(n.expression) && ts.isIdentifier(n.expression.expression) && n.expression.expression.text === 'Math' && names.includes(n.expression.name.text);

  const transformer = (ctx: any) => {
    const visit = (node: any): any => {
      if (ts.isElementAccessExpression(node)) return f.updateElementAccessExpression(node, visit(node.expression), node.argumentExpression);
      if (ts.isForStatement(node)) return f.updateForStatement(node, node.initializer, node.condition, node.incrementor, visit(node.statement));
      if (ts.isBinaryExpression(node)) {
        const op = node.operatorToken.kind;
        if (op === K.BarToken && ts.isNumericLiteral(node.right) && node.right.text === '0') return node;
        if (arith.has(op)) return fround(f.createBinaryExpression(visit(node.left), op, visit(node.right)));
        if (compound.has(op)) {
          const left = visit(node.left);
          return f.createBinaryExpression(left, K.EqualsToken, fround(f.createBinaryExpression(left, compound.get(op), visit(node.right))));
        }
      }
      if (isMath(node, ['sqrt', 'cbrt'])) return fround(ts.visitEachChild(node, visit, ctx));
      return ts.visitEachChild(node, visit, ctx);
    };
    return (sf: any) => ts.visitNode(sf, visit);
  };

  const sf = ts.createSourceFile('kernel.ts', source, ts.ScriptTarget.ES2022, true, ts.ScriptKind.TS);
  const out = ts.transform(sf, [transformer]);
  const printer = ts.createPrinter({ newLine: ts.NewLineKind.LineFeed, removeComments: true });
  const text = printer.printFile(out.transformed[0]);
  out.dispose();
  return `// Generated from ${from} by npm run gen (tests/unit/round_f32.ts): the same arithmetic with every\n// operation rounded to float32. Do not edit.\n${text}`;
}
