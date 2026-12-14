// Generated from src/reference/z4c_kernel.ts by npm run gen (tests/unit/round_f32.ts): the same arithmetic with every
// operation rounded to float32. Do not edit.
export const NF = 22;
export const CHI = 0;
export const HXX = 1;
export const KH = 7;
export const AXX = 8;
export const TH = 14;
export const GX = 15;
export const AL = 18;
export const BX = 19;
export const NG = 3;
export const CHI_FLOOR = 1e-5;
export interface Grid {
    nx: number;
    ny: number;
    nz: number;
    dx: number;
    x0: number;
    y0: number;
    z0: number;
    bc: Int32Array;
}
export interface Params {
    order: number;
    upwind: number;
    koOrder: number;
    sigma: number;
    kappa1: number;
    kappa2: number;
    eta: number;
    z4: number;
    slicing: number;
    shift: number;
}
const SYM = new Int32Array([0, 1, 2, 1, 3, 4, 2, 4, 5]);
const NEED2 = new Int32Array([0, 1, 2, 3, 4, 5, 6, 18, 19, 20, 21]);
const ST = new Int32Array(3);
export const D1 = new Float64Array(Math.fround(NF * 3));
export const D2 = new Float64Array(Math.fround(NF * 9));
export const ADV = new Float64Array(NF);
export const G = new Float64Array(9);
export const GU = new Float64Array(9);
export const A = new Float64Array(9);
export const AM = new Float64Array(9);
export const AUP = new Float64Array(9);
const GL = new Float64Array(27);
export const GAM = new Float64Array(27);
export const GD = new Float64Array(3);
export const RIC = new Float64Array(9);
export const DDA = new Float64Array(9);
const XTF = new Float64Array(9);
export const OUT = new Float64Array(NF);
export const CON = new Float64Array(8);
export function strides(g: Grid): number {
    const sx = (g.nx + 2 * NG) | 0;
    const sy = (g.ny + 2 * NG) | 0;
    const sz = (g.nz + 2 * NG) | 0;
    ST[0] = 1;
    ST[1] = sx;
    ST[2] = (sx * sy) | 0;
    return (sx * sy * sz) | 0;
}
export function cell(u: Float64Array, N: number, idx: number, dx: number, p: Params): void {
    const o4 = p.order === 4;
    const i1 = o4 ? Math.fround(1 / (Math.fround(12 * dx))) : Math.fround(1 / (Math.fround(2 * dx)));
    const i2 = o4 ? Math.fround(1 / (Math.fround(Math.fround(12 * dx) * dx))) : Math.fround(1 / (Math.fround(dx * dx)));
    const im = o4 ? Math.fround(1 / (Math.fround(Math.fround(144 * dx) * dx))) : Math.fround(1 / (Math.fround(Math.fround(4 * dx) * dx)));
    for (let f = 0; f < NF; f++) {
        const b = (f * N + idx) | 0;
        for (let a = 0; a < 3; a++) {
            const s = ST[a];
            D1[f * 3 + a] = o4 ? Math.fround((Math.fround(Math.fround(8 * (Math.fround(u[b + s] - u[b - s]))) - (Math.fround(u[b + 2 * s] - u[b - 2 * s])))) * i1) : Math.fround((Math.fround(u[b + s] - u[b - s])) * i1);
        }
    }
    for (let q = 0; q < NEED2.length; q++) {
        const f = NEED2[q];
        const b = (f * N + idx) | 0;
        const c0 = u[b];
        for (let a = 0; a < 3; a++) {
            const s = ST[a];
            D2[f * 9 + a * 3 + a] = o4 ? Math.fround((Math.fround(Math.fround(Math.fround(16 * (Math.fround(u[b + s] + u[b - s]))) - (Math.fround(u[b + 2 * s] + u[b - 2 * s]))) - Math.fround(30 * c0))) * i2) : Math.fround((Math.fround(Math.fround(u[b + s] + u[b - s]) - Math.fround(2 * c0))) * i2);
            for (let c = a + 1; c < 3; c++) {
                const t = ST[c];
                let m = 0;
                if (o4) {
                    const dp1 = Math.fround(Math.fround(8 * (Math.fround(u[b + s + t] - u[b + s - t]))) - (Math.fround(u[b + s + 2 * t] - u[b + s - 2 * t])));
                    const dm1 = Math.fround(Math.fround(8 * (Math.fround(u[b - s + t] - u[b - s - t]))) - (Math.fround(u[b - s + 2 * t] - u[b - s - 2 * t])));
                    const dp2 = Math.fround(Math.fround(8 * (Math.fround(u[b + 2 * s + t] - u[b + 2 * s - t]))) - (Math.fround(u[b + 2 * s + 2 * t] - u[b + 2 * s - 2 * t])));
                    const dm2 = Math.fround(Math.fround(8 * (Math.fround(u[b - 2 * s + t] - u[b - 2 * s - t]))) - (Math.fround(u[b - 2 * s + 2 * t] - u[b - 2 * s - 2 * t])));
                    m = Math.fround((Math.fround(Math.fround(8 * (Math.fround(dp1 - dm1))) - (Math.fround(dp2 - dm2)))) * im);
                }
                else {
                    m = Math.fround((Math.fround(Math.fround(u[b + s + t] - u[b + s - t]) - (Math.fround(u[b - s + t] - u[b - s - t])))) * im);
                }
                D2[f * 9 + a * 3 + c] = m;
                D2[f * 9 + c * 3 + a] = m;
            }
        }
    }
    for (let f = 0; f < NF; f++) {
        const b = (f * N + idx) | 0;
        let s = 0;
        for (let a = 0; a < 3; a++) {
            const be = u[(BX + a) * N + idx];
            const t = ST[a];
            let d = D1[f * 3 + a];
            if (p.upwind === 1 && o4) {
                if (be > 0)
                    d = Math.fround((Math.fround(Math.fround(Math.fround(Math.fround(Math.fround(-3 * u[b - t]) - Math.fround(10 * u[b])) + Math.fround(18 * u[b + t])) - Math.fround(6 * u[b + 2 * t])) + u[b + 3 * t])) * i1);
                else
                    d = Math.fround((Math.fround(Math.fround(Math.fround(Math.fround(Math.fround(3 * u[b + t]) + Math.fround(10 * u[b])) - Math.fround(18 * u[b - t])) + Math.fround(6 * u[b - 2 * t])) - u[b - 3 * t])) * i1);
            }
            s = Math.fround(s + Math.fround(be * d));
        }
        ADV[f] = s;
    }
    const chi = Math.fround(1 + u[CHI * N + idx]);
    const al = Math.fround(1 + u[AL * N + idx]);
    const Kh = u[KH * N + idx];
    const Th = u[TH * N + idx];
    const K = Math.fround(Kh + Math.fround(2 * Th));
    for (let a = 0; a < 3; a++) {
        for (let b = 0; b < 3; b++) {
            G[a * 3 + b] = Math.fround((a === b ? 1 : 0) + u[(HXX + SYM[a * 3 + b]) * N + idx]);
            A[a * 3 + b] = u[(AXX + SYM[a * 3 + b]) * N + idx];
        }
    }
    const c00 = Math.fround(Math.fround(G[4] * G[8]) - Math.fround(G[5] * G[5]));
    const c01 = Math.fround(Math.fround(G[2] * G[5]) - Math.fround(G[1] * G[8]));
    const c02 = Math.fround(Math.fround(G[1] * G[5]) - Math.fround(G[2] * G[4]));
    const c11 = Math.fround(Math.fround(G[0] * G[8]) - Math.fround(G[2] * G[2]));
    const c12 = Math.fround(Math.fround(G[1] * G[2]) - Math.fround(G[0] * G[5]));
    const c22 = Math.fround(Math.fround(G[0] * G[4]) - Math.fround(G[1] * G[1]));
    const id = Math.fround(1 / (Math.fround(Math.fround(Math.fround(G[0] * c00) + Math.fround(G[1] * c01)) + Math.fround(G[2] * c02))));
    GU[0] = Math.fround(c00 * id);
    GU[1] = Math.fround(c01 * id);
    GU[2] = Math.fround(c02 * id);
    GU[3] = GU[1];
    GU[4] = Math.fround(c11 * id);
    GU[5] = Math.fround(c12 * id);
    GU[6] = GU[2];
    GU[7] = GU[5];
    GU[8] = Math.fround(c22 * id);
    for (let c = 0; c < 3; c++) {
        for (let a = 0; a < 3; a++) {
            for (let b = 0; b < 3; b++) {
                GL[c * 9 + a * 3 + b] = Math.fround(0.5 * (Math.fround(Math.fround(D1[(HXX + SYM[c * 3 + b]) * 3 + a] + D1[(HXX + SYM[c * 3 + a]) * 3 + b]) - D1[(HXX + SYM[a * 3 + b]) * 3 + c])));
            }
        }
    }
    for (let c = 0; c < 3; c++) {
        for (let q = 0; q < 9; q++) {
            GAM[c * 9 + q] = Math.fround(Math.fround(Math.fround(GU[c * 3] * GL[q]) + Math.fround(GU[c * 3 + 1] * GL[9 + q])) + Math.fround(GU[c * 3 + 2] * GL[18 + q]));
        }
        let s = 0;
        for (let q = 0; q < 9; q++)
            s = Math.fround(s + Math.fround(GU[q] * GAM[c * 9 + q]));
        GD[c] = s;
    }
    const dchi0 = D1[CHI * 3];
    const dchi1 = D1[CHI * 3 + 1];
    const dchi2 = D1[CHI * 3 + 2];
    let lapchi = 0;
    let gradchi2 = 0;
    let chial = 0;
    for (let a = 0; a < 3; a++) {
        for (let b = 0; b < 3; b++) {
            const cov = Math.fround(D2[CHI * 9 + a * 3 + b] - (Math.fround(Math.fround(Math.fround(GAM[a * 3 + b] * dchi0) + Math.fround(GAM[9 + a * 3 + b] * dchi1)) + Math.fround(GAM[18 + a * 3 + b] * dchi2))));
            lapchi = Math.fround(lapchi + Math.fround(GU[a * 3 + b] * cov));
            gradchi2 = Math.fround(gradchi2 + Math.fround(Math.fround(GU[a * 3 + b] * D1[CHI * 3 + a]) * D1[CHI * 3 + b]));
            chial = Math.fround(chial + Math.fround(Math.fround(GU[a * 3 + b] * D1[CHI * 3 + a]) * D1[AL * 3 + b]));
        }
    }
    let Rsc = 0;
    let lapal = 0;
    for (let i = 0; i < 3; i++) {
        for (let j = i; j < 3; j++) {
            const hf = Math.fround(HXX + SYM[i * 3 + j]);
            let r = 0;
            for (let q = 0; q < 9; q++)
                r = Math.fround(r - Math.fround(Math.fround(0.5 * GU[q]) * D2[hf * 9 + q]));
            for (let k = 0; k < 3; k++) {
                r = Math.fround(r + Math.fround(0.5 * (Math.fround(Math.fround(G[k * 3 + i] * D1[(GX + k) * 3 + j]) + Math.fround(G[k * 3 + j] * D1[(GX + k) * 3 + i])))));
                r = Math.fround(r + Math.fround(Math.fround(0.5 * GD[k]) * (Math.fround(GL[i * 9 + j * 3 + k] + GL[j * 9 + i * 3 + k]))));
            }
            for (let l = 0; l < 3; l++) {
                for (let m = 0; m < 3; m++) {
                    let s = 0;
                    for (let k = 0; k < 3; k++) {
                        s = Math.fround(Math.fround(Math.fround(s + Math.fround(GAM[k * 9 + l * 3 + i] * GL[j * 9 + k * 3 + m])) + Math.fround(GAM[k * 9 + l * 3 + j] * GL[i * 9 + k * 3 + m])) + Math.fround(GAM[k * 9 + i * 3 + m] * GL[k * 9 + l * 3 + j]));
                    }
                    r = Math.fround(r + Math.fround(GU[l * 3 + m] * s));
                }
            }
            const cov = Math.fround(D2[CHI * 9 + i * 3 + j] - (Math.fround(Math.fround(Math.fround(GAM[i * 3 + j] * dchi0) + Math.fround(GAM[9 + i * 3 + j] * dchi1)) + Math.fround(GAM[18 + i * 3 + j] * dchi2))));
            r = Math.fround(Math.fround(r + Math.fround((Math.fround(cov + Math.fround(G[i * 3 + j] * lapchi))) / (Math.fround(2 * chi)))) - Math.fround((Math.fround(Math.fround(D1[CHI * 3 + i] * D1[CHI * 3 + j]) + Math.fround(Math.fround(3 * G[i * 3 + j]) * gradchi2))) / (Math.fround(Math.fround(4 * chi) * chi))));
            RIC[i * 3 + j] = r;
            RIC[j * 3 + i] = r;
            const dda = Math.fround(Math.fround(D2[AL * 9 + i * 3 + j] - (Math.fround(Math.fround(Math.fround(GAM[i * 3 + j] * D1[AL * 3]) + Math.fround(GAM[9 + i * 3 + j] * D1[AL * 3 + 1])) + Math.fround(GAM[18 + i * 3 + j] * D1[AL * 3 + 2])))) + Math.fround((Math.fround(Math.fround(Math.fround(D1[CHI * 3 + i] * D1[AL * 3 + j]) + Math.fround(D1[CHI * 3 + j] * D1[AL * 3 + i])) - Math.fround(G[i * 3 + j] * chial))) / (Math.fround(2 * chi))));
            DDA[i * 3 + j] = dda;
            DDA[j * 3 + i] = dda;
        }
    }
    for (let q = 0; q < 9; q++) {
        Rsc = Math.fround(Rsc + Math.fround(GU[q] * RIC[q]));
        lapal = Math.fround(lapal + Math.fround(GU[q] * DDA[q]));
    }
    Rsc = Math.fround(chi * Rsc);
    lapal = Math.fround(chi * lapal);
    for (let k = 0; k < 3; k++) {
        for (let j = 0; j < 3; j++) {
            AM[k * 3 + j] = Math.fround(Math.fround(Math.fround(GU[k * 3] * A[j]) + Math.fround(GU[k * 3 + 1] * A[3 + j])) + Math.fround(GU[k * 3 + 2] * A[6 + j]));
        }
    }
    let AA = 0;
    for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) {
            AUP[i * 3 + j] = Math.fround(Math.fround(Math.fround(AM[i * 3] * GU[j]) + Math.fround(AM[i * 3 + 1] * GU[3 + j])) + Math.fround(AM[i * 3 + 2] * GU[6 + j]));
        }
    }
    for (let q = 0; q < 9; q++)
        AA = Math.fround(AA + Math.fround(A[q] * AUP[q]));
    const divb = Math.fround(Math.fround(D1[BX * 3] + D1[(BX + 1) * 3 + 1]) + D1[(BX + 2) * 3 + 2]);
    const k1 = p.z4 === 1 ? p.kappa1 : 0;
    OUT[CHI] = Math.fround(Math.fround(Math.fround((Math.fround(2 / 3)) * chi) * (Math.fround(Math.fround(al * K) - divb))) + ADV[CHI]);
    OUT[KH] = Math.fround(Math.fround(Math.fround(-lapal + Math.fround(al * (Math.fround(AA + Math.fround((Math.fround(K * K)) / 3))))) + Math.fround(Math.fround(Math.fround(al * k1) * (Math.fround(1 - p.kappa2))) * Th)) + ADV[KH]);
    OUT[TH] = p.z4 === 1 ? Math.fround(Math.fround(Math.fround(Math.fround(0.5 * al) * (Math.fround(Math.fround(Rsc - AA) + Math.fround(Math.fround((Math.fround(2 / 3)) * K) * K)))) - Math.fround(Math.fround(Math.fround(al * k1) * (Math.fround(2 + p.kappa2))) * Th)) + ADV[TH]) : 0;
    let trx = 0;
    for (let q = 0; q < 9; q++) {
        XTF[q] = Math.fround(Math.fround(al * RIC[q]) - DDA[q]);
        trx = Math.fround(trx + Math.fround(GU[q] * XTF[q]));
    }
    for (let i = 0; i < 3; i++) {
        for (let j = i; j < 3; j++) {
            const q = Math.fround(Math.fround(i * 3) + j);
            let lg = Math.fround(Math.fround(-(Math.fround(2 / 3)) * G[q]) * divb);
            let la = Math.fround(Math.fround(-(Math.fround(2 / 3)) * A[q]) * divb);
            let aa = 0;
            for (let k = 0; k < 3; k++) {
                lg = Math.fround(Math.fround(lg + Math.fround(G[i * 3 + k] * D1[(BX + k) * 3 + j])) + Math.fround(G[k * 3 + j] * D1[(BX + k) * 3 + i]));
                la = Math.fround(Math.fround(la + Math.fround(A[i * 3 + k] * D1[(BX + k) * 3 + j])) + Math.fround(A[k * 3 + j] * D1[(BX + k) * 3 + i]));
                aa = Math.fround(aa + Math.fround(A[i * 3 + k] * AM[k * 3 + j]));
            }
            OUT[HXX + SYM[q]] = Math.fround(Math.fround(Math.fround(Math.fround(-2 * al) * A[q]) + lg) + ADV[HXX + SYM[q]]);
            OUT[AXX + SYM[q]] = Math.fround(Math.fround(Math.fround(Math.fround(chi * (Math.fround(XTF[q] - Math.fround((Math.fround(G[q] * trx)) / 3)))) + Math.fround(al * (Math.fround(Math.fround(K * A[q]) - Math.fround(2 * aa))))) + la) + ADV[AXX + SYM[q]]);
        }
    }
    for (let i = 0; i < 3; i++) {
        let s = 0;
        for (let j = 0; j < 3; j++) {
            s = Math.fround(s - Math.fround(Math.fround(2 * AUP[i * 3 + j]) * D1[AL * 3 + j]));
            s = Math.fround(s + Math.fround(Math.fround(2 * al) * (Math.fround(Math.fround(Math.fround(-1.5 * AUP[i * 3 + j]) * (Math.fround(D1[CHI * 3 + j] / chi))) - Math.fround((Math.fround(GU[i * 3 + j] * (Math.fround(Math.fround(2 * D1[KH * 3 + j]) + D1[TH * 3 + j])))) / 3)))));
            let ddiv = 0;
            for (let k = 0; k < 3; k++) {
                s = Math.fround(s + Math.fround(Math.fround(Math.fround(2 * al) * GAM[i * 9 + j * 3 + k]) * AUP[j * 3 + k]));
                s = Math.fround(s + Math.fround(GU[j * 3 + k] * D2[(BX + i) * 9 + j * 3 + k]));
                ddiv = Math.fround(ddiv + D2[(BX + k) * 9 + j * 3 + k]);
            }
            s = Math.fround(s + Math.fround((Math.fround(GU[i * 3 + j] * ddiv)) / 3));
            s = Math.fround(s - Math.fround(GD[j] * D1[(BX + i) * 3 + j]));
        }
        const z = Math.fround(u[(GX + i) * N + idx] - GD[i]);
        OUT[GX + i] = Math.fround(Math.fround(Math.fround(s + Math.fround(Math.fround((Math.fround(2 / 3)) * GD[i]) * divb)) - Math.fround(Math.fround(Math.fround(2 * al) * k1) * z)) + ADV[GX + i]);
        CON[4 + i] = z;
        OUT[BX + i] = p.shift === 1 ? Math.fround(Math.fround(Math.fround(0.75 * u[(GX + i) * N + idx]) - Math.fround(p.eta * u[(BX + i) * N + idx])) + ADV[BX + i]) : 0;
    }
    OUT[AL] = p.slicing === 2 ? Math.fround(Math.fround(Math.fround(-2 * al) * Kh) + ADV[AL]) : p.slicing === 1 ? Math.fround(Math.fround(Math.fround(-al * al) * Kh) + ADV[AL]) : 0;
    CON[0] = Math.fround(Math.fround(Rsc - AA) + Math.fround(Math.fround((Math.fround(2 / 3)) * K) * K));
    CON[7] = Th;
    for (let i = 0; i < 3; i++) {
        let s = Math.fround(-(Math.fround(2 / 3)) * (Math.fround(D1[KH * 3 + i] + Math.fround(2 * D1[TH * 3 + i]))));
        for (let j = 0; j < 3; j++) {
            s = Math.fround(s - Math.fround(Math.fround(1.5 * AM[j * 3 + i]) * (Math.fround(D1[CHI * 3 + j] / chi))));
            for (let k = 0; k < 3; k++) {
                let d = D1[(AXX + SYM[k * 3 + i]) * 3 + j];
                for (let l = 0; l < 3; l++)
                    d = Math.fround(Math.fround(d - Math.fround(GAM[l * 9 + j * 3 + k] * A[l * 3 + i])) - Math.fround(GAM[l * 9 + j * 3 + i] * A[k * 3 + l]));
                s = Math.fround(s + Math.fround(GU[j * 3 + k] * d));
            }
        }
        CON[1 + i] = s;
    }
}
export const WEYL = new Float64Array(12);
const KD = new Float64Array(9);
const DK = new Float64Array(27);
const CURL = new Float64Array(9);
export function weyl(u: Float64Array, N: number, idx: number, dx: number, p: Params): void {
    cell(u, N, idx, dx, p);
    const chi = Math.fround(1 + u[CHI * N + idx]);
    const K = Math.fround(u[KH * N + idx] + Math.fround(2 * u[TH * N + idx]));
    for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) {
            const q = Math.fround(Math.fround(i * 3) + j);
            let aa = 0;
            for (let k = 0; k < 3; k++)
                aa = Math.fround(aa + Math.fround(A[i * 3 + k] * AM[k * 3 + j]));
            KD[q] = Math.fround((Math.fround(A[q] + Math.fround((Math.fround(G[q] * K)) / 3))) / chi);
            if (j >= i)
                WEYL[SYM[q]] = Math.fround(RIC[q] + Math.fround((Math.fround(Math.fround(Math.fround((Math.fround(K * A[q])) / 3) + Math.fround(Math.fround(Math.fround((Math.fround(2 / 9)) * K) * K) * G[q])) - aa)) / chi));
        }
    }
    for (let k = 0; k < 3; k++) {
        const dK = Math.fround(D1[KH * 3 + k] + Math.fround(2 * D1[TH * 3 + k]));
        for (let l = 0; l < 3; l++) {
            for (let j = 0; j < 3; j++) {
                const f = SYM[l * 3 + j];
                let d = Math.fround(Math.fround((Math.fround(Math.fround(D1[(AXX + f) * 3 + k] + Math.fround((Math.fround(D1[(HXX + f) * 3 + k] * K)) / 3)) + Math.fround((Math.fround(G[l * 3 + j] * dK)) / 3))) / chi) - Math.fround((Math.fround(KD[l * 3 + j] * D1[CHI * 3 + k])) / chi));
                for (let m = 0; m < 3; m++) {
                    let up = 0;
                    for (let n = 0; n < 3; n++)
                        up = Math.fround(up + Math.fround(GU[m * 3 + n] * D1[CHI * 3 + n]));
                    const gam = Math.fround(GAM[m * 9 + k * 3 + j] - Math.fround((Math.fround(Math.fround((m === k ? D1[CHI * 3 + j] : 0) + (m === j ? D1[CHI * 3 + k] : 0)) - Math.fround(G[k * 3 + j] * up))) / (Math.fround(2 * chi))));
                    d = Math.fround(d - Math.fround(gam * KD[l * 3 + m]));
                }
                DK[k * 9 + l * 3 + j] = d;
            }
        }
    }
    for (let m = 0; m < 3; m++) {
        const k = ((m + 1) % 3) | 0;
        const l = ((m + 2) % 3) | 0;
        for (let j = 0; j < 3; j++)
            CURL[m * 3 + j] = Math.fround(DK[k * 9 + l * 3 + j] - DK[l * 9 + k * 3 + j]);
    }
    const rt = Math.fround(Math.sqrt(chi));
    for (let i = 0; i < 3; i++) {
        for (let j = i; j < 3; j++) {
            let s = 0;
            for (let m = 0; m < 3; m++)
                s = Math.fround(Math.fround(s + Math.fround(G[i * 3 + m] * CURL[m * 3 + j])) + Math.fround(G[j * 3 + m] * CURL[m * 3 + i]));
            WEYL[6 + SYM[i * 3 + j]] = Math.fround(Math.fround(0.5 * rt) * s);
        }
    }
}
export function rate(u: Float64Array, N: number, idx: number, dx: number, p: Params, x: number, y: number, z: number, edge: boolean): void {
    cell(u, N, idx, dx, p);
    const ko = p.koOrder === 6 ? Math.fround(p.sigma / (Math.fround(64 * dx))) : Math.fround(-p.sigma / (Math.fround(16 * dx)));
    const r = Math.fround(Math.sqrt(Math.fround(Math.fround(Math.fround(x * x) + Math.fround(y * y)) + Math.fround(z * z))));
    for (let f = 0; f < NF; f++) {
        const b = (f * N + idx) | 0;
        let d = 0;
        for (let a = 0; a < 3; a++) {
            const s = ST[a];
            if (p.koOrder === 6)
                d = Math.fround(d + (Math.fround(Math.fround(Math.fround(Math.fround(u[b + 3 * s] + u[b - 3 * s]) - Math.fround(6 * (Math.fround(u[b + 2 * s] + u[b - 2 * s])))) + Math.fround(15 * (Math.fround(u[b + s] + u[b - s])))) - Math.fround(20 * u[b]))));
            else
                d = Math.fround(d + (Math.fround(Math.fround(Math.fround(u[b + 2 * s] + u[b - 2 * s]) - Math.fround(4 * (Math.fround(u[b + s] + u[b - s])))) + Math.fround(6 * u[b]))));
        }
        const v = f === AL ? Math.fround(Math.sqrt(2)) : 1;
        OUT[f] = edge ? Math.fround((Math.fround(-v * (Math.fround(Math.fround(Math.fround(Math.fround(x * D1[f * 3]) + Math.fround(y * D1[f * 3 + 1])) + Math.fround(z * D1[f * 3 + 2])) + u[b])))) / r) : Math.fround(OUT[f] + Math.fround(ko * d));
    }
}
export function rhs(u: Float64Array, du: Float64Array, g: Grid, p: Params): void {
    const N = strides(g);
    const sx = ST[1];
    const sxy = ST[2];
    const dx = g.dx;
    for (let k = 0; k < g.nz; k++) {
        for (let j = 0; j < g.ny; j++) {
            for (let i = 0; i < g.nx; i++) {
                const idx = (i + NG + sx * (j + NG) + sxy * (k + NG)) | 0;
                const edge = (g.bc[1] === 2 && i === Math.fround(g.nx - 1)) || (g.bc[3] === 2 && j === Math.fround(g.ny - 1)) || (g.bc[5] === 2 && k === Math.fround(g.nz - 1)) || (g.bc[0] === 2 && i === 0) || (g.bc[2] === 2 && j === 0) || (g.bc[4] === 2 && k === 0);
                rate(u, N, idx, dx, p, Math.fround(g.x0 + Math.fround((Math.fround(i + 0.5)) * dx)), Math.fround(g.y0 + Math.fround((Math.fround(j + 0.5)) * dx)), Math.fround(g.z0 + Math.fround((Math.fround(k + 0.5)) * dx)), edge);
                for (let f = 0; f < NF; f++)
                    du[f * N + idx] = OUT[f];
            }
        }
    }
}
export function constraints(u: Float64Array, g: Grid, p: Params, rMin: number, out: Float64Array): void {
    const N = strides(g);
    const sx = ST[1];
    const sxy = ST[2];
    for (let q = 0; q < 9; q++)
        out[q] = 0;
    for (let k = 0; k < g.nz; k++) {
        for (let j = 0; j < g.ny; j++) {
            for (let i = 0; i < g.nx; i++) {
                const x = Math.fround(g.x0 + Math.fround((Math.fround(i + 0.5)) * g.dx));
                const y = Math.fround(g.y0 + Math.fround((Math.fround(j + 0.5)) * g.dx));
                const z = Math.fround(g.z0 + Math.fround((Math.fround(k + 0.5)) * g.dx));
                if (Math.fround(Math.fround(Math.fround(x * x) + Math.fround(y * y)) + Math.fround(z * z)) < Math.fround(rMin * rMin))
                    continue;
                const idx = (i + NG + sx * (j + NG) + sxy * (k + NG)) | 0;
                cell(u, N, idx, g.dx, p);
                for (let q = 0; q < 8; q++)
                    out[q] = Math.fround(out[q] + Math.fround(CON[q] * CON[q]));
                out[8] = Math.fround(out[8] + 1);
            }
        }
    }
}
export function enforceCell(u: Float64Array, N: number, idx: number, p: Params): void {
    const hxx = u[HXX * N + idx];
    const hxy = u[(HXX + 1) * N + idx];
    const hxz = u[(HXX + 2) * N + idx];
    const hyy = u[(HXX + 3) * N + idx];
    const hyz = u[(HXX + 4) * N + idx];
    const hzz = u[(HXX + 5) * N + idx];
    const d = Math.fround(Math.fround(Math.fround(Math.fround(hxx + hyy) + hzz) + (Math.fround(Math.fround(Math.fround(Math.fround(Math.fround(Math.fround(hxx * hyy) + Math.fround(hxx * hzz)) + Math.fround(hyy * hzz)) - Math.fround(hxy * hxy)) - Math.fround(hxz * hxz)) - Math.fround(hyz * hyz)))) + (Math.fround(Math.fround(Math.fround(hxx * (Math.fround(Math.fround(hyy * hzz) - Math.fround(hyz * hyz)))) - Math.fround(hxy * (Math.fround(Math.fround(hxy * hzz) - Math.fround(hyz * hxz))))) + Math.fround(hxz * (Math.fround(Math.fround(hxy * hyz) - Math.fround(hyy * hxz)))))));
    const c = Math.fround(Math.cbrt(Math.fround(1 + d)));
    const ds = Math.fround(-d / (Math.fround(c * (Math.fround(Math.fround(1 + c) + Math.fround(c * c))))));
    const xx = Math.fround(hxx + Math.fround(ds * (Math.fround(1 + hxx))));
    const xy = Math.fround(hxy + Math.fround(ds * hxy));
    const xz = Math.fround(hxz + Math.fround(ds * hxz));
    const yy = Math.fround(hyy + Math.fround(ds * (Math.fround(1 + hyy))));
    const yz = Math.fround(hyz + Math.fround(ds * hyz));
    const zz = Math.fround(hzz + Math.fround(ds * (Math.fround(1 + hzz))));
    u[HXX * N + idx] = xx;
    u[(HXX + 1) * N + idx] = xy;
    u[(HXX + 2) * N + idx] = xz;
    u[(HXX + 3) * N + idx] = yy;
    u[(HXX + 4) * N + idx] = yz;
    u[(HXX + 5) * N + idx] = zz;
    const g00 = Math.fround(1 + xx);
    const g11 = Math.fround(1 + yy);
    const g22 = Math.fround(1 + zz);
    const u00 = Math.fround(Math.fround(g11 * g22) - Math.fround(yz * yz));
    const u01 = Math.fround(Math.fround(xz * yz) - Math.fround(xy * g22));
    const u02 = Math.fround(Math.fround(xy * yz) - Math.fround(xz * g11));
    const u11 = Math.fround(Math.fround(g00 * g22) - Math.fround(xz * xz));
    const u12 = Math.fround(Math.fround(xy * xz) - Math.fround(g00 * yz));
    const u22 = Math.fround(Math.fround(g00 * g11) - Math.fround(xy * xy));
    const tr = Math.fround((Math.fround(Math.fround(Math.fround(Math.fround(u00 * u[AXX * N + idx]) + Math.fround(u11 * u[(AXX + 3) * N + idx])) + Math.fround(u22 * u[(AXX + 5) * N + idx])) + Math.fround(2 * (Math.fround(Math.fround(Math.fround(u01 * u[(AXX + 1) * N + idx]) + Math.fround(u02 * u[(AXX + 2) * N + idx])) + Math.fround(u12 * u[(AXX + 4) * N + idx])))))) / 3);
    u[AXX * N + idx] = Math.fround(u[AXX * N + idx] - Math.fround(tr * g00));
    u[(AXX + 1) * N + idx] = Math.fround(u[(AXX + 1) * N + idx] - Math.fround(tr * xy));
    u[(AXX + 2) * N + idx] = Math.fround(u[(AXX + 2) * N + idx] - Math.fround(tr * xz));
    u[(AXX + 3) * N + idx] = Math.fround(u[(AXX + 3) * N + idx] - Math.fround(tr * g11));
    u[(AXX + 4) * N + idx] = Math.fround(u[(AXX + 4) * N + idx] - Math.fround(tr * yz));
    u[(AXX + 5) * N + idx] = Math.fround(u[(AXX + 5) * N + idx] - Math.fround(tr * g22));
    u[TH * N + idx] = p.z4 === 1 ? u[TH * N + idx] : 0;
    const chi = u[CHI * N + idx];
    u[CHI * N + idx] = chi < Math.fround(CHI_FLOOR - 1) ? Math.fround(CHI_FLOOR - 1) : chi;
}
export function enforce(u: Float64Array, g: Grid, p: Params): void {
    const N = strides(g);
    const sx = ST[1];
    const sxy = ST[2];
    for (let k = 0; k < g.nz; k++) {
        for (let j = 0; j < g.ny; j++) {
            for (let i = 0; i < g.nx; i++) {
                enforceCell(u, N, (i + NG + sx * (j + NG) + sxy * (k + NG)) | 0, p);
            }
        }
    }
}
export const PAR = new Float64Array(Math.fround(NF * 3));
for (let f = 0; f < NF; f++)
    for (let a = 0; a < 3; a++)
        PAR[f * 3 + a] = 1;
for (let a = 0; a < 3; a++) {
    PAR[(GX + a) * 3 + a] = -1;
    PAR[(BX + a) * 3 + a] = -1;
}
for (let a = 0; a < 3; a++) {
    for (let b = a + 1; b < 3; b++) {
        PAR[(HXX + SYM[a * 3 + b]) * 3 + a] = -1;
        PAR[(HXX + SYM[a * 3 + b]) * 3 + b] = -1;
        PAR[(AXX + SYM[a * 3 + b]) * 3 + a] = -1;
        PAR[(AXX + SYM[a * 3 + b]) * 3 + b] = -1;
    }
}
export function fill(u: Float64Array, g: Grid): void {
    const N = strides(g);
    const n = [g.nx, g.ny, g.nz];
    const s = [(g.nx + 2 * NG) | 0, (g.ny + 2 * NG) | 0, (g.nz + 2 * NG) | 0];
    const o = [g.x0, g.y0, g.z0];
    const c = [0, 0, 0];
    const pos = [0, 0, 0];
    for (let a = 0; a < 3; a++) {
        const b1 = ((a + 1) % 3) | 0;
        const b2 = ((a + 2) % 3) | 0;
        const lo1 = b1 < a ? 0 : NG;
        const hi1 = b1 < a ? s[b1] : (NG + n[b1]) | 0;
        const lo2 = b2 < a ? 0 : NG;
        const hi2 = b2 < a ? s[b2] : (NG + n[b2]) | 0;
        for (let side = 0; side < 2; side++) {
            const kind = g.bc[2 * a + side];
            for (let q = 0; q < NG; q++) {
                const gh = side === 0 ? (NG - 1 - q) | 0 : (NG + n[a] + q) | 0;
                let src = 0;
                if (kind === 0)
                    src = side === 0 ? (NG + ((((n[a] - 1 - q) % n[a]) + n[a]) % n[a])) | 0 : (NG + (q % n[a])) | 0;
                else if (kind === 1)
                    src = side === 0 ? (NG + q) | 0 : (NG + n[a] - 1 - q) | 0;
                else
                    src = side === 0 ? NG : (NG + n[a] - 1) | 0;
                for (let i1 = lo1; i1 < hi1; i1++) {
                    for (let i2 = lo2; i2 < hi2; i2++) {
                        c[a] = gh;
                        c[b1] = i1;
                        c[b2] = i2;
                        const ig = (c[0] + ST[1] * c[1] + ST[2] * c[2]) | 0;
                        let fall = 1;
                        if (kind === 2) {
                            pos[0] = Math.fround(o[0] + Math.fround((Math.fround(Math.fround(c[0] - NG) + 0.5)) * g.dx));
                            pos[1] = Math.fround(o[1] + Math.fround((Math.fround(Math.fround(c[1] - NG) + 0.5)) * g.dx));
                            pos[2] = Math.fround(o[2] + Math.fround((Math.fround(Math.fround(c[2] - NG) + 0.5)) * g.dx));
                            const rg = Math.fround(Math.sqrt(Math.fround(Math.fround(Math.fround(pos[0] * pos[0]) + Math.fround(pos[1] * pos[1])) + Math.fround(pos[2] * pos[2]))));
                            pos[a] = Math.fround(o[a] + Math.fround((Math.fround(Math.fround(src - NG) + 0.5)) * g.dx));
                            const ri = Math.fround(Math.sqrt(Math.fround(Math.fround(Math.fround(pos[0] * pos[0]) + Math.fround(pos[1] * pos[1])) + Math.fround(pos[2] * pos[2]))));
                            fall = Math.fround(ri / rg);
                        }
                        c[a] = src;
                        const is = (c[0] + ST[1] * c[1] + ST[2] * c[2]) | 0;
                        for (let f = 0; f < NF; f++) {
                            u[f * N + ig] = kind === 1 ? Math.fround(PAR[f * 3 + a] * u[f * N + is]) : kind === 2 ? Math.fround(fall * u[f * N + is]) : u[f * N + is];
                        }
                    }
                }
            }
        }
    }
}
export function axpy(out: Float64Array, a: Float64Array, s: number, b: Float64Array): void {
    for (let q = 0; q < out.length; q++)
        out[q] = Math.fround(a[q] + Math.fround(s * b[q]));
}
export function advance(u: Float64Array, s: number, b: Float64Array, comp: Float64Array | null): void {
    if (comp === null) {
        for (let q = 0; q < u.length; q++)
            u[q] = Math.fround(u[q] + Math.fround(s * b[q]));
        return;
    }
    for (let q = 0; q < u.length; q++) {
        const y = Math.fround(Math.fround(s * b[q]) - comp[q]);
        const t = Math.fround(u[q] + y);
        comp[q] = Math.fround(Math.fround(t - u[q]) - y);
        u[q] = t;
    }
}
