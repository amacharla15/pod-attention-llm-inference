# CPU emulator for the transposed (swapAB) decode math in fused_decode_sm90_v8.cuh.
# implements the PTX fragment rules of ldmatrix (x4, .trans), mma.m16n8k16 (bf16 -> f32), movmatrix.trans
# from the PTX ISA, places K/V in shared memory exactly as the TMA 128 B swizzle does, then runs the kernel's
# per-lane code (same addresses, same register roles) for all 32 lanes and compares with float64 attention.
import numpy as np

rng = np.random.default_rng(0)
LANES = np.arange(32)
G, T = LANES // 4, LANES % 4
X7, MTX = LANES & 7, LANES >> 3
SCALE_LOG2 = 0.08838834764831845 * 1.4426950408889634


def bf16(x):
    x = np.asarray(x, np.float32)
    b = x.view(np.uint32).astype(np.uint64)
    b = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)  # round to nearest even
    return b


def f32(b16):
    return (np.asarray(b16, np.uint32) << 16).view(np.float32)


class Smem:
    def __init__(self, nbytes):
        self.m = np.zeros(nbytes // 2, np.uint16)

    def row16(self, addr):  # the 8 bf16 values of a 16 B row starting at byte address addr
        assert addr % 16 == 0
        return self.m[addr // 2: addr // 2 + 8]


def ldsm_x4(sm, addrs, trans=False):
    """addrs[lane] = row address supplied by that lane. returns 4 regs per lane as (lo, hi) bf16 pairs."""
    regs = np.zeros((4, 32, 2), np.uint16)
    for i in range(4):
        mat = np.stack([sm.row16(addrs[8 * i + r]) for r in range(8)])  # [row][col]
        if trans:
            mat = mat.T
        regs[i, :, 0] = mat[G, 2 * T]
        regs[i, :, 1] = mat[G, 2 * T + 1]
    return regs


def frag_matrix(reg):  # 8x8 matrix held as (row g, cols 2t, 2t+1) fragments
    m = np.zeros((8, 8), np.float32)
    m[G, 2 * T] = f32(reg[:, 0])
    m[G, 2 * T + 1] = f32(reg[:, 1])
    return m


def mma(d, a, b):
    """d[lane] (4 f32) += A(16x16) B(16x8) using the m16n8k16 fragment layouts."""
    A = np.zeros((16, 16), np.float32)
    A[G, 2 * T], A[G, 2 * T + 1] = f32(a[0][:, 0]), f32(a[0][:, 1])
    A[G + 8, 2 * T], A[G + 8, 2 * T + 1] = f32(a[1][:, 0]), f32(a[1][:, 1])
    A[G, 2 * T + 8], A[G, 2 * T + 9] = f32(a[2][:, 0]), f32(a[2][:, 1])
    A[G + 8, 2 * T + 8], A[G + 8, 2 * T + 9] = f32(a[3][:, 0]), f32(a[3][:, 1])
    B = np.zeros((16, 8), np.float32)
    B[2 * T, G], B[2 * T + 1, G] = f32(b[0][:, 0]), f32(b[0][:, 1])
    B[2 * T + 8, G], B[2 * T + 9, G] = f32(b[1][:, 0]), f32(b[1][:, 1])
    C = A.astype(np.float64) @ B.astype(np.float64)
    d[:, 0] += C[G, 2 * T]
    d[:, 1] += C[G, 2 * T + 1]
    d[:, 2] += C[G + 8, 2 * T]
    d[:, 3] += C[G + 8, 2 * T + 1]


def movm_trans(reg):
    m = frag_matrix(reg).T
    out = np.zeros((32, 2), np.uint16)
    out[:, 0], out[:, 1] = bf16(m[G, 2 * T]), bf16(m[G, 2 * T + 1])
    return out


def shfl_xor_max(v, sh):
    return np.maximum(v, v[LANES ^ sh])


def shfl_xor_sum(v, sh):
    return v + v[LANES ^ sh]


# ---- shared-memory layouts, as the kernel and TMA write them ----
def sw128(tile, r, ch):
    return tile + (ch >> 3) * 2048 + r * 128 + (((ch & 7) ^ (r & 7)) << 4)


def put_tile_sw128(sm, tile, x):  # x: [16 tokens, 128 dims] bf16 bits, as the TMA tensor copy places it
    for r in range(16):
        for ch in range(16):
            a = sw128(tile, r, ch)
            sm.m[a // 2: a // 2 + 8] = x[r, ch * 8: ch * 8 + 8]


def put_q(sm, qbase, q):  # q: [4 heads, 128] -> rows 0..3, rows 4..7 zero, 256 B rows XOR-swizzled by row
    for row in range(8):
        for cc in range(16):
            a = qbase + row * 256 + ((cc ^ (row & 7)) << 4)
            sm.m[a // 2: a // 2 + 8] = q[row, cc * 8: cc * 8 + 8] if row < 4 else 0


def run_chunk(q, K, V, nrows):
    """one decode tile: q [4,128], K/V [nrows,128] (bf16 bits). returns per-lane o, m, l like the kernel."""
    nblk = (nrows + 15) // 16
    sm = Smem(64 * 1024)
    qbase, ks_base = 0, 8192
    put_q(sm, qbase, q)
    koff = X7 * 256 + ((MTX ^ X7) << 4)
    o = np.zeros((16, 2, 32), np.float64)  # o[j][e][lane]
    m = np.full(32, -np.inf)
    m1 = np.full(32, -np.inf)
    l = np.zeros(32)
    l1 = np.zeros(32)
    for b in range(nblk):
        ks_t = ks_base
        vs_t = ks_t + 4096
        Kb = np.zeros((16, 128), np.uint16)
        Vb = np.zeros((16, 128), np.uint16)
        n = min(16, nrows - b * 16)
        Kb[:n], Vb[:n] = K[b * 16: b * 16 + n], V[b * 16: b * 16 + n]
        Kb[n:] = bf16(rng.standard_normal((16 - n, 128)))  # rows past nrows: real cache rows of the page
        Vb[n:] = bf16(rng.standard_normal((16 - n, 128)))
        put_tile_sw128(sm, ks_t, Kb)
        put_tile_sw128(sm, vs_t, Vb)
        s = np.zeros((32, 4))
        for kp in range(4):
            qr = ldsm_x4(sm, qbase + (koff ^ (kp << 6)))
            a = ldsm_x4(sm, sw128(ks_t, ((MTX & 1) << 3) + X7, 4 * kp + (MTX >> 1)))
            mma(s, a, (qr[0], qr[1]))
            a = ldsm_x4(sm, sw128(ks_t, ((MTX & 1) << 3) + X7, 4 * kp + 2 + (MTX >> 1)))
            mma(s, a, (qr[2], qr[3]))
        kv0 = b * 16 + G
        x0 = np.where(kv0 < nrows, s[:, 0] * SCALE_LOG2, -np.inf)
        x1 = np.where(kv0 < nrows, s[:, 1] * SCALE_LOG2, -np.inf)
        x2 = np.where(kv0 + 8 < nrows, s[:, 2] * SCALE_LOG2, -np.inf)
        x3 = np.where(kv0 + 8 < nrows, s[:, 3] * SCALE_LOG2, -np.inf)
        bm0, bm1 = np.maximum(x0, x2), np.maximum(x1, x3)
        for sh in (4, 8, 16):
            bm0, bm1 = shfl_xor_max(bm0, sh), shfl_xor_max(bm1, sh)
        mn0, mn1 = np.maximum(m, bm0), np.maximum(m1, bm1)
        al0, al1 = np.exp2(m - mn0), np.exp2(m1 - mn1)
        p0, p1, p2, p3 = np.exp2(x0 - mn0), np.exp2(x1 - mn1), np.exp2(x2 - mn0), np.exp2(x3 - mn1)
        l, l1 = l * al0 + (p0 + p2), l1 * al1 + (p1 + p3)
        m, m1 = mn0, mn1
        pk0 = np.stack([bf16(p0), bf16(p1)], 1)
        pk1 = np.stack([bf16(p2), bf16(p3)], 1)
        pb0, pb1 = movm_trans(pk0), movm_trans(pk1)
        for mt in range(8):
            o[2 * mt, 0] *= al0
            o[2 * mt, 1] *= al1
            o[2 * mt + 1, 0] *= al0
            o[2 * mt + 1, 1] *= al1
            a = ldsm_x4(sm, sw128(vs_t, ((MTX >> 1) << 3) + X7, 2 * mt + (MTX & 1)), trans=True)
            d = np.stack([o[2 * mt, 0], o[2 * mt, 1], o[2 * mt + 1, 0], o[2 * mt + 1, 1]], 1)
            mma(d, a, (pb0, pb1))
            o[2 * mt, 0], o[2 * mt, 1], o[2 * mt + 1, 0], o[2 * mt + 1, 1] = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
    for sh in (4, 8, 16):
        l, l1 = shfl_xor_sum(l, sh), shfl_xor_sum(l1, sh)
    return o, m, m1, l, l1


def scatter_out(o, l, l1):  # the kernel's nch == 1 stores: out[head][dim]
    out = np.full((4, 128), np.nan)
    for lane in range(32):
        g, t = lane // 4, lane % 4
        if t >= 2:
            continue
        for mt in range(8):
            out[2 * t, 16 * mt + g] = o[2 * mt, 0, lane] / l[lane]
            out[2 * t + 1, 16 * mt + g] = o[2 * mt, 1, lane] / l1[lane]
            out[2 * t, 16 * mt + g + 8] = o[2 * mt + 1, 0, lane] / l[lane]
            out[2 * t + 1, 16 * mt + g + 8] = o[2 * mt + 1, 1, lane] / l1[lane]
    return out


def partials(o, m, m1, l, l1):  # the kernel's part_o / part_ml writes for one tile
    po = np.full((4, 128), np.nan)
    ml = np.full((4, 2), np.nan)
    for lane in range(32):
        g, t = lane // 4, lane % 4
        if t >= 2:
            continue
        for mt in range(8):
            po[2 * t, 16 * mt + g] = o[2 * mt, 0, lane]
            po[2 * t + 1, 16 * mt + g] = o[2 * mt, 1, lane]
            po[2 * t, 16 * mt + g + 8] = o[2 * mt + 1, 0, lane]
            po[2 * t + 1, 16 * mt + g + 8] = o[2 * mt + 1, 1, lane]
        if g == 0:
            ml[2 * t] = (m[lane], l[lane])
            ml[2 * t + 1] = (m1[lane], l1[lane])
    return po, ml


def merge(parts):  # the kernel's last-chunk merge, per head (same formulas)
    out = np.zeros((4, 128))
    for hd in range(4):
        GM = max(ml[hd, 0] for _, ml in parts)
        GL = sum(ml[hd, 1] * np.exp2(ml[hd, 0] - GM) for _, ml in parts)
        acc = sum(po[hd] * np.exp2(ml[hd, 0] - GM) for po, ml in parts)
        out[hd] = acc / GL
    return out


def reference(q, K, V):
    qf, kf, vf = f32(q).astype(np.float64), f32(K).astype(np.float64), f32(V).astype(np.float64)
    s = qf @ kf.T / np.sqrt(128)
    p = np.exp(s - s.max(1, keepdims=True))
    return (p / p.sum(1, keepdims=True)) @ vf


worst = 0.0
for nrows in (16, 40, 512, 509):
    q = bf16(rng.standard_normal((4, 128)))
    K = bf16(rng.standard_normal((nrows, 128)))
    V = bf16(rng.standard_normal((nrows, 128)))
    got = scatter_out(*(lambda r: (r[0], r[3], r[4]))(run_chunk(q, K, V, nrows)))
    err = np.abs(got - reference(q, K, V)).max()
    worst = max(worst, err)
    print(f"single chunk, {nrows:3d} rows: max abs err {err:.2e}")
# split-KV: 3 chunks of a 1300-row sequence, merged like the kernel's last chunk
nrows, CH = 1300, 512
q = bf16(rng.standard_normal((4, 128)))
K = bf16(rng.standard_normal((nrows, 128)))
V = bf16(rng.standard_normal((nrows, 128)))
parts = [partials(*run_chunk(q, K[c:c + CH], V[c:c + CH], min(CH, nrows - c))) for c in range(0, nrows, CH)]
err = np.abs(merge(parts) - reference(q, K, V)).max()
worst = max(worst, err)
print(f"split-KV, {nrows} rows in {len(parts)} chunks: max abs err {err:.2e}")
print("PASS" if worst < 1e-2 else "FAIL", f"(worst {worst:.2e}; bf16 P rounding gives ~1e-3)")
