"""The aligner's Pair-HMM and Template-HMM run on 64 x 64 tiles at every length: same posteriors as the whole-row kernels, and much
faster once those leave the range of a double (about 1,000 residues)."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

import cladon

NATIVE = Path(cladon.__file__).resolve().parent / "_native"

COMMON = r"""
#include "cladon_unified_msa.hpp"
#include "cladon_tile_engine.hpp"
#include <chrono>
#include <cstdio>
#include <random>
using namespace cladon; using namespace std;
static mt19937_64 rg(20270101);
static double U() { return (double)(rg() >> 11)*0x1p-53; }
static double now() { return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count(); }
static void need(bool ok, const char* what) { if (!ok) { fprintf(stderr, "FAILED: %s\n", what); exit(1); } }
static size_t pad16(int n) { return ((size_t)n + 15)/16*16; }
// Letters of a homolog of `a`, n long: `sub` of the letters redrawn, `indel` events per letter of about 10 letters, ends cut or filled.
static vector<uint8_t> homolog(const vector<uint8_t>& a, int n, int S, double sub, double indel, vector<int>* from = nullptr) {
    vector<uint8_t> o; vector<int> f;
    for (size_t i = 0; i < a.size();) {
        if (U() < indel) { int k = 1 + (int)(-10*log(1 - U())); if (U() < 0.5) { i += k; continue; } while (k--) { o.push_back((uint8_t)(rg() % S)); f.push_back(-1); } }
        o.push_back(U() < sub ? (uint8_t)(rg() % S) : a[i]); f.push_back((int)i++);
    }
    while ((int)o.size() < n) { o.push_back((uint8_t)(rg() % S)); f.push_back(-1); }
    o.resize(n); f.resize(n); if (from) *from = f;
    return o;
}
static vector<uint8_t> letters(int n, int S) { vector<uint8_t> a(n); for (auto& x : a) x = (uint8_t)(rg() % S); return a; }
static vector<double> dense(const pairs::Sparse& s) { vector<double> P((size_t)s.rows*s.cols, 0.0); for (int i = 0; i < s.rows; ++i) for (int q = s.start[i]; q < s.start[i + 1]; ++q) P[(size_t)i*s.cols + s.col[q]] = s.p[q]; return P; }
static double gap(const vector<double>& a, const vector<double>& b) { need(a.size() == b.size(), "sizes"); double w = 0.0; for (size_t i = 0; i < a.size(); ++i) { need(isfinite(a[i]) && isfinite(b[i]), "finite"); w = max(w, fabs(a[i] - b[i])); } return w; }
static double gap(const vector<float>& a, const vector<float>& b) { return gap(vector<double>(a.begin(), a.end()), vector<double>(b.begin(), b.end())); }
"""

KERNELS = COMMON + r"""
int main() {
    double pair_p = 0, pair_z = 0, pair_rest = 0, tpl_p = 0, tpl_z = 0, tpl_mass = 0; pairs::Work old; tiles::Work now_;
    struct Case { int A, B, S; double sub, indel, match; };
    const Case cases[] = {{1, 1, 4, .1, 0, 1.2}, {7, 90, 4, .1, .01, 1.2}, {64, 65, 20, .3, .01, 3}, {210, 190, 20, .4, .01, 3}, {300, 420, 4, .15, .005, 1.2}, {900, 850, 20, .5, .01, 3},
                          {1500, 1600, 20, .6, .01, 3}, {1900, 1550, 4, .2, .01, 1.2}, {2100, 2000, 4, .2, .01, 1.2}, {1700, 2500, 20, .5, .01, 3}};
    for (const Case& c : cases) {
        const auto x = letters(c.A, c.S), y = homolog(x, c.B, c.S, c.sub, c.indel); const size_t wide = pad16(c.B), turned = pad16(c.A); const double other = log((1 - exp(c.match)/c.S*.8)/(1 - 1.0/c.S));
        vector<float> L((size_t)c.A*wide, 0.0f), E(L.size()), ET((size_t)c.B*turned, 0.0f);
        for (int i = 0; i < c.A; ++i) for (int j = 0; j < c.B; ++j) L[i*wide + j] = (float)((x[i] == y[j] ? c.match : (isfinite(other) ? other : -1.0)) + 0.3*(U() - 0.5));
        pairs::scale_exp_rows(L.data(), E.data(), c.A, c.B, wide, 1.0f);
        for (int i = 0; i < c.A; ++i) for (int j = 0; j < c.B; ++j) ET[j*turned + i] = E[i*wide + j];
        pairs::Gaps g; g.open1 = 0.02; g.open2 = 0.004; g.more1 = 0.68; g.more2 = 0.95;
        pairs::Sparse a, b; pairs::sum_alignments(c.A, c.B, E.data(), wide, g, 1e-7f, a, old, L.data(), wide, 1.0f);
        // rows are the longer sequence in both
        const bool turn = c.A < c.B; const int R = max(c.A, c.B), C = min(c.A, c.B); const float* const e = turn ? ET.data() : E.data(); const size_t w = turn ? turned : wide;
        auto cut = [&](int i0, int n, int j0, int m, float* out, size_t ow) { for (int r = 0; r < n; ++r) memcpy(out + r*ow, e + (size_t)(i0 + r)*w + j0, (size_t)m*4); };
        pairs::Sparse t; tiles::sum_pair(R, C, cut, g, tiles::Windows::full(R, C), 1e-7f, t, now_);
        if (turn) pairs::transpose_sparse_inplace(t, b); else b = t;
        pair_p = max(pair_p, gap(dense(a), dense(b))); pair_z = max(pair_z, fabs(a.log_z - b.log_z)/max(1.0, fabs(a.log_z)));
        pair_rest = max({pair_rest, gap(a.alone_x, b.alone_x), gap(a.alone_y, b.alone_y), fabs((double)a.mean_max_p - b.mean_max_p), fabs((double)a.exp_score_per_res - b.exp_score_per_res)});
        // the same scores as a template of c.A columns
        pairs::TemplateSteps ts; ts.e1 = 0.68; ts.e2 = 0.95; for (auto* v : {&ts.mm, &ts.md, &ts.dm, &ts.dd}) v->resize(c.A + 1); ts.i1.assign(c.A + 1, 0.02); ts.i2.assign(c.A + 1, 0.004);
        for (int k = 0; k <= c.A; ++k) { const double d = U() < 0.1 ? 0.4 : 0.02, q = U() < 0.1 ? 0.3 : 0.6, n = 1 - .024; ts.mm[k] = n*(1 - d); ts.md[k] = n*d; ts.dm[k] = n*q; ts.dd[k] = n*(1 - q); }
        auto rows = [&](int c0, int c1, float* out, size_t ow) { for (int k = c0; k < c1; ++k) { float* d = out + (size_t)(k - c0)*ow; memset(d, 0, ow*4); memcpy(d + 1, E.data() + k*wide, (size_t)c.B*4); } };
        auto cell = [&](int i0, int n, int j0, int m, float* out, size_t ow) { for (int r = 0; r < n; ++r) memcpy(out + r*ow, E.data() + (size_t)(i0 + r)*wide + j0, (size_t)m*4); };
        pairs::Sparse p, q; vector<double> mp, mq; pairs::sum_template(c.A, c.B, rows, ts, 1e-7f, p, mp, old); tiles::sum_template(c.A, c.B, cell, ts, tiles::Windows::full(c.A, c.B + 1), 1e-7f, q, mq, now_);
        tpl_p = max(tpl_p, gap(dense(p), dense(q))); tpl_z = max(tpl_z, fabs(p.log_z - q.log_z)/max(1.0, fabs(p.log_z))); tpl_mass = max(tpl_mass, gap(mp, mq));
    }
    printf("{\"pair_p\": %.3g, \"pair_log_z\": %.3g, \"pair_rest\": %.3g, \"template_p\": %.3g, \"template_log_z\": %.3g, \"template_mass\": %.3g}\n", pair_p, pair_z, pair_rest, tpl_p, tpl_z, tpl_mass);
}
"""

SOLVER = COMMON + r"""
using namespace cladon::unified_msa;
// Two sequences with everything the solver scores them by; proteins carry all four channels.
struct Two {
    UnifiedSolver s; vector<int64_t> off; vector<uint8_t> aa; vector<float> z, q3, qp; vector<Seg> segs; int Lx, Ly, S, D = 24;
    Two(int lx, int ly, int S_) : Lx(lx), Ly(ly), S(S_) {
        const auto x = letters(lx, S); vector<int> from; const auto y = homolog(x, ly, S, S == 4 ? 0.2 : 0.5, 0.006, &from);
        off = {0, lx, lx + ly}; aa = x; aa.insert(aa.end(), y.begin(), y.end()); segs = {{0, 0, lx}, {1, 0, ly}};
        s.N = 2; s.offsets = off.data(); s.aa_flat = aa.data(); s.A_dim = S; s.n_cons_rounds = 0; s.do_em_gaps = 0;
        const double same[2] = {S == 4 ? 0.85 : 0.6, S == 4 ? 0.55 : 0.3};
        for (int k = 0; k < 2; ++k) { s.M_seq[k].resize((size_t)S*S); s.log_M_seq[k].resize((size_t)S*S); for (int a = 0; a < S; ++a) for (int b = 0; b < S; ++b) { const double r = S*(a == b ? same[k] : (1 - same[k])/(S - 1)); s.M_seq[k][a*S + b] = (float)r; s.log_M_seq[k][a*S + b] = (float)log(r); } }
        if (S == 4) return;
        const int n = lx + ly; z.resize((size_t)n*D); q3.assign((size_t)n*20, 0.0f); qp.assign((size_t)n*20, 0.0f); s.d3_near.assign((size_t)n*20, 0.0f); s.d3_far = s.d3_near; s.dp_scaled = s.d3_near;
        for (int i = 0; i < n; ++i) {
            const int o = i < lx ? i : from[i - lx];
            for (int d = 0; d < D; ++d) z[(size_t)i*D + d] = (float)((o >= 0 && i >= lx ? 0.7*z[(size_t)o*D + d] : 0.0) + U() - 0.5);
            const int t = (o >= 0 && i >= lx && U() < 0.7) ? (int)(max_element(&q3[(size_t)o*20], &q3[(size_t)o*20] + 20) - &q3[(size_t)o*20]) : (int)(rg() % 20);
            for (int c = 0; c < 20; ++c) { q3[(size_t)i*20 + c] = c == t ? 0.81f : 0.01f; qp[(size_t)i*20 + c] = c == aa[i] ? 0.62f : 0.02f; s.d3_near[(size_t)i*20 + c] = c == t ? 9.0f : 0.5f; s.d3_far[(size_t)i*20 + c] = c == t ? 4.0f : 0.8f; s.dp_scaled[(size_t)i*20 + c] = 20*qp[(size_t)i*20 + c]; }
        }
        s.D_emb = D; s.z32_flat = z.data(); s.q3_flat = q3.data(); s.qp_flat = qp.data();
    }
    // The scores of the channels, cell by cell, and the posterior of the two substitution scales by the whole-row kernel.
    double reference(vector<double>& lo, vector<double>& hi, double& log_z, double& beta) {
        const size_t wide = pad16(Ly); vector<float> base((size_t)Lx*wide, 0.0f), G(base.size());
        if (S == 20) {
            vector<float> e(z); for (size_t i = 0; i < e.size()/D; ++i) { double n = 0; for (int d = 0; d < D; ++d) n += (double)z[i*D + d]*z[i*D + d]; const float v = (float)(1.0/sqrt(n)); for (int d = 0; d < D; ++d) e[i*D + d] = z[i*D + d]*v; }
            TiledWeightedSinkhornEBA t; t.init(e.data(), Lx, e.data() + (size_t)Lx*D, Ly, D, nullptr); pairs::products_nt(e.data(), Lx, e.data() + (size_t)Lx*D, Ly, D, G.data(), wide);
            for (int i = 0; i < Lx; ++i) for (int j = 0; j < Ly; ++j) { const float v = G[i*wide + j], z1 = 0.5f*((v - t.rmu[i])*t.rinv[i] + (v - t.cmu[j])*t.cinv[j]), u = z1 - (t.alpha[i] + t.beta[j]), z2 = 0.5f*((u - t.rmu2[i])*t.rinv2[i] + (u - t.cmu2[j])*t.cinv2[j]); base[i*wide + j] = t.w_evt*(z2 - 0.5f); }
        }
        pairs::Sparse sp[2]; float b[2] = {1.0f, 1.0f}; double spent = 0.0;
        for (int k = 0; k < 2; ++k) {
            vector<float> L(base), E(base.size());
            for (int i = 0; i < Lx; ++i) for (int j = 0; j < Ly; ++j) L[i*wide + j] += s.log_M_seq[k][(size_t)aa[i]*S + aa[Lx + j]];
            if (S == 20) {
                pairs::products_nt(qp.data(), Lx, s.dp_scaled.data() + (size_t)Lx*20, Ly, 20, G.data(), wide); pairs::add_w_log(L.data(), G.data(), L.size(), 1.0f, 1e-12f);
                pairs::products_nt(q3.data(), Lx, (k ? s.d3_far : s.d3_near).data() + (size_t)Lx*20, Ly, 20, G.data(), wide); pairs::add_w_log(L.data(), G.data(), L.size(), 1.0f, 1e-12f);
                vector<double> some; for (int i = 0; i < Lx; i += max(1, Lx/32)) for (int j = 0; j < Ly; j += max(1, Ly/32)) if (fabs((double)i/Lx - (double)j/Ly) > max(0.08, 4.0/min(Lx, Ly))) some.push_back(L[i*wide + j]);
                b[k] = solve_ka_beta_from_sample(some);
            }
            pairs::scale_exp_rows(L.data(), E.data(), Lx, Ly, wide, b[k]); pairs::Work w; const double t = now();
            pairs::sum_alignments(Lx, Ly, E.data(), wide, pairs::Gaps{s.fitted_prm.delta1, s.fitted_prm.delta2, s.fitted_prm.eps1, s.fitted_prm.eps2}, 1e-7f, sp[k], w, L.data(), wide, b[k]); spent += now() - t;
        }
        const float w0 = (float)(1.0/(1.0 + exp(-clamp(sp[0].log_z - sp[1].log_z, -16.0, 16.0)))); log_z = w0*sp[0].log_z + (1.0f - w0)*sp[1].log_z; beta = w0*b[0] + (1.0f - w0)*b[1];
        const auto p = dense(sp[0]), q = dense(sp[1]); lo.resize(p.size()); hi.resize(p.size());
        // either scale drops entries below 5e-4 before they are mixed
        for (size_t c = 0; c < p.size(); ++c) { const double cut = 5e-4, tol = 1e-6; lo[c] = w0*(p[c] > cut + tol ? p[c] : 0) + (1 - w0)*(q[c] > cut + tol ? q[c] : 0); hi[c] = w0*(p[c] > cut - tol ? p[c] : 0) + (1 - w0)*(q[c] > cut - tol ? q[c] : 0); }
        return spent;
    }
};
int main() {
    double worst = 0, worst_z = 0, left_out = 0, place = 1.0; const int shapes[][3] = {{700, 520, 4}, {520, 700, 4}, {1250, 1400, 4}, {2100, 2000, 4}, {2000, 2100, 4}, {2100, 1960, 20}, {1960, 2100, 20}}; double slow = 0, fast = 0;
    for (const auto& q : shapes) {
        Two t(q[0], q[1], q[2]); vector<double> lo, hi; double z = 0, beta = 0; const double ref_s = t.reference(lo, hi, z, beta);
        vector<pairs::Sparse> P; vector<float> w; int merges = 0; const double t0 = now(); t.s.solve_core(t.segs, P, w, 0, false, merges); const double s = now() - t0;
        if (q[2] == 4 && q[0] > 1000) { slow += ref_s; fast += s; }
        need(P.size() == 1 && P[0].rows == q[0] && P[0].cols == q[1], "shape"); const auto got = dense(P[0]); double sum = 0;
        for (size_t c = 0; c < got.size(); ++c) { if (got[c] > 0) { sum += got[c]; worst = max({worst, got[c] - hi[c], lo[c] - got[c]}); } else left_out = max(left_out, lo[c]); }
        need(sum > 0.5*min(q[0], q[1]), "the sequences are aligned"); worst_z = max(worst_z, fabs(P[0].log_z - z)/fabs(z));
    }
    for (const int L : {1800, 2050}) { // a third sequence placed onto the alignment of two, in memory (3.8 M cells) and by tiles (4.3 M)
        Two t(2100, 2100, 4); vector<int> from; for (int i = 0; i < 2100; ++i) t.aa[2100 + i] = t.aa[i]; const vector<uint8_t> x(t.aa.begin(), t.aa.begin() + 2100), q = homolog(x, L, 4, 0.1, 0.004, &from);
        t.aa.insert(t.aa.end(), q.begin(), q.end()); t.off.push_back(4200 + L); t.s.N = 3; t.s.offsets = t.off.data(); t.s.aa_flat = t.aa.data();
        SubResult C; C.M = 2100; C.col.assign(2, vector<int>(2100)); for (auto& c : C.col) iota(c.begin(), c.end(), 0); C.gamma.assign(2100, 1.0f);
        vector<Seg> all = t.segs; all.push_back({2, 0, L}); vector<vector<int>> to(3); vector<float> sk(3*16, 0.25f); t.s.place_onto_template(all, {0, 1}, t.segs, C, {1.0f, 1.0f}, sk.data(), 16, {2}, to, false);
        int ok = 0, n = 0; for (int j = 0; j < L; ++j) if (from[j] >= 0) { ++n; ok += to[2][j] == from[j]; } place = min(place, (double)ok/n);
    }
    printf("{\"p\": %.3g, \"log_z\": %.3g, \"left_out\": %.3g, \"placed\": %.4f, \"whole_row_kernel_s\": %.3f, \"solver_s\": %.4f}\n", worst, worst_z, left_out, place, slow, fast);
}
"""


def _run(source: str, *flags: str) -> dict:
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("no C++ compiler")
    with tempfile.TemporaryDirectory() as d:
        src, exe = Path(d) / "t.cpp", Path(d) / "t"
        src.write_text(source, encoding="utf-8")
        subprocess.run([cxx, "-O2", "-std=c++20", "-ffp-contract=off", *flags, f"-I{NATIVE}", str(src), "-ldl", "-o", str(exe)], check=True)
        return json.loads(subprocess.run([str(exe)], check=True, stdout=subprocess.PIPE, text=True, timeout=1500).stdout)


def test_tile_kernels_give_the_posteriors_of_the_whole_row_kernels():
    """Pairs and templates from 1 x 1 to beyond 4 million cells, either sequence the longer one."""
    r = _run(KERNELS)
    assert r["pair_p"] <= 1e-6 and r["template_p"] <= 1e-6, r
    assert r["pair_log_z"] <= 1e-9 and r["template_log_z"] <= 1e-9, r
    assert r["pair_rest"] <= 1e-5 and r["template_mass"] <= 1e-5, r


def test_solver_posteriors_and_speed_on_long_sequences():
    """What the aligner computes for DNA and for proteins with all channels equals the whole-row kernel on scores built cell by cell, in
    either orientation, and no pair of 1 to 2 kb falls back to log-space arithmetic (which costs over ten times more)."""
    r = _run(SOLVER)
    assert r["p"] <= 2e-6 and r["log_z"] <= 1e-9, r
    assert r["left_out"] <= 1.1e-3, r  # a row keeps its largest entries, 99.9% of its mass
    assert r["placed"] >= 0.98, r
    assert 3 * r["solver_s"] < r["whole_row_kernel_s"], r
