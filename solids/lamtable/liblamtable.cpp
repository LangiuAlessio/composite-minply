// liblamtable: the table F of lamtable.cpp as a shared library for the heuristics (ctypes, lamtable_py.py).
// Same cells, same pruning, same acceptance as lang.py (validated by lamtable.cpp, 39/39 counts). API:
//   lt_build(na, N) -> table;  lt_total;  lt_m (half-stack length)
//   lt_opts(t, pos, cell, angles_out, cells_out) -> n : the plies admissible at position pos after `cell`
//        (cell ignored at pos 0), with the next cell, in the order of lang.py (alpha at pos 0, DFA order after)
//   lt_weighted(t, om) -> wtable : om[pos*na + k] = weight of orientation alpha[k] at position pos
//   lt_draw(t, w, u, out) : exact draw with P(h) ~ prod om(pos, h_pos), one uniform u[pos] per position,
//        the pick as heuristics_b._pick_weighted (r = u * total, first cumulative >= r)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <unordered_map>
#include <vector>
typedef uint64_t u64;
struct Spec { std::vector<int> alpha; int N, L, thr; std::vector<int> capped, pairs; };
static int adiff(int a, int b) { int d = abs(a - b) % 180; return d < 180 - d ? d : 180 - d; }
static int ci(const Spec& sp, int a) { for (size_t i = 0; i < sp.capped.size(); i++) if (sp.capped[i] == a) return (int)i; return -1; }
static int pi(const Spec& sp, int a, int* sg) {
  for (size_t k = 0; k < sp.pairs.size(); k++) { if (sp.pairs[k] == a) { *sg = 1; return (int)k; } if (-sp.pairs[k] == a) { *sg = -1; return (int)k; } }
  return -1; }
typedef std::vector<int> St;
static St step(const Spec& sp, const St& s, int b) { St t = s; int i = ci(sp, b); if (i >= 0 && t[i] < sp.thr) t[i]++;
  int sg; int k = pi(sp, b, &sg); if (k >= 0) t[sp.capped.size() + k] += sg; return t; }
static int true_pair(const Spec& sp, const St& s, int t) {
  int nc = sp.capped.size(); int sg; int k = pi(sp, t, &sg); int d = s[nc + k]; int ia = ci(sp, t), ib = ci(sp, -t);
  if (ia >= 0 && ib >= 0) { int a = s[ia], b = s[ib], T = sp.thr;
    if (a >= T && b >= T) return abs(d);
    if (a < T && b < T) { int F = std::max(std::max(a, b), T); return 2 * F - a - b; }
    if (a < T) { int bt = a - d; int F = std::max(std::max(a, bt), T); return 2 * F - a - bt; }
    int at = b + d; int F = std::max(std::max(at, b), T); return 2 * F - at - b; }
  return abs(d); }
static int need(const Spec& sp, const St& s) { int tot = 0; std::vector<int> p45;
  for (int t : sp.pairs) { tot += true_pair(sp, s, t); if (ci(sp, t) >= 0) { p45.push_back(t); p45.push_back(-t); } }
  for (size_t i = 0; i < sp.capped.size(); i++) { int a = sp.capped[i];
    if (std::find(p45.begin(), p45.end(), a) != p45.end()) continue; if (s[i] < sp.thr) tot += sp.thr - s[i]; }
  return tot; }
static bool accept(const Spec& sp, const St& s) { int nc = sp.capped.size();
  for (int i = 0; i < nc; i++) if (s[i] < sp.thr) return false;
  for (size_t i = nc; i < s.size(); i++) if (s[i] != 0) return false; return true; }
static u64 pack(int q, const St& s, const Spec& sp) { u64 k = (u64)q; int sh = 6;
  for (size_t i = 0; i < sp.capped.size(); i++) { k |= (u64)s[i] << sh; sh += 5; }
  for (size_t i = sp.capped.size(); i < s.size(); i++) { k |= (u64)(s[i] + 63) << sh; sh += 7; } return k; }
static void unpack(u64 k, const Spec& sp, int* q, St& s) { *q = k & 63; int sh = 6; s.assign(sp.capped.size() + sp.pairs.size(), 0);
  for (size_t i = 0; i < sp.capped.size(); i++) { s[i] = (k >> sh) & 31; sh += 5; }
  for (size_t i = sp.capped.size(); i < s.size(); i++) { s[i] = (int)((k >> sh) & 127) - 63; sh += 7; } }

struct Table {
  Spec sp; std::vector<std::pair<int,int>> S; std::vector<std::vector<std::pair<int,int>>> trans;
  std::vector<std::vector<u64>> lev; std::vector<std::vector<double>> f; double total = 0;
  int idx(int a, int r) const { for (size_t i = 0; i < S.size(); i++) if (S[i].first == a && S[i].second == r) return (int)i; return -1; }
  long find(int j, u64 k) const { const std::vector<u64>& v = lev[j]; auto it = std::lower_bound(v.begin(), v.end(), k);
    return (it != v.end() && *it == k) ? (long)(it - v.begin()) : -1; }
  int aidx(int a) const { for (size_t i = 0; i < sp.alpha.size(); i++) if (sp.alpha[i] == a) return (int)i; return -1; }
};
struct WTable { std::vector<std::vector<double>> W; std::vector<double> om; };

extern "C" {
void* lt_build(int na, int N) {
  Table* t = new Table(); Spec& sp = t->sp; sp.N = N; sp.L = N / 2;
  if (na == 4) sp.alpha = {0, 45, -45, 90}; else if (na == 8) sp.alpha = {0, 30, -30, 45, -45, 60, -60, 90};
  else sp.alpha = {0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75, 90};
  { int th = 0; while (2 * th < 0.1 * N) th++; sp.thr = th; }
  for (int a : sp.alpha) if (a == 0 || a == 45 || a == -45 || a == 90) sp.capped.push_back(a);
  for (int a : sp.alpha) if (a > 0 && std::find(sp.alpha.begin(), sp.alpha.end(), -a) != sp.alpha.end()) sp.pairs.push_back(a);
  for (int a : sp.alpha) for (int r = 1; r <= 3; r++) t->S.push_back({a, r});
  t->trans.resize(t->S.size());
  for (size_t i = 0; i < t->S.size(); i++) { int a = t->S[i].first, r = t->S[i].second;
    for (int b : sp.alpha) { if (adiff(a, b) > 45) continue;
      if (b == a) { if (r < 3) t->trans[i].push_back({t->idx(a, r + 1), b}); } else t->trans[i].push_back({t->idx(b, 1), b}); } }
  t->lev.resize(sp.L);
  { std::unordered_map<u64, char> m; St z(sp.capped.size() + sp.pairs.size(), 0);
    for (int a : sp.alpha) { St s = step(sp, z, a); if (need(sp, s) > sp.L - 1) continue; m[pack(t->idx(a, 1), s, sp)] = 1; }
    for (auto& kv : m) t->lev[0].push_back(kv.first); std::sort(t->lev[0].begin(), t->lev[0].end()); }
  for (int j = 1; j < sp.L; j++) { int rem = sp.L - j - 1; std::unordered_map<u64, char> m; m.reserve(t->lev[j - 1].size() * 2);
    for (u64 k : t->lev[j - 1]) { int q; St s; unpack(k, sp, &q, s);
      for (auto& tb : t->trans[q]) { St s2 = step(sp, s, tb.second); if (need(sp, s2) > rem) continue; m[pack(tb.first, s2, sp)] = 1; } }
    t->lev[j].reserve(m.size()); for (auto& kv : m) t->lev[j].push_back(kv.first); std::sort(t->lev[j].begin(), t->lev[j].end()); }
  t->f.resize(sp.L);
  { size_t n = t->lev[sp.L - 1].size(); t->f[sp.L - 1].assign(n, 0);
    for (size_t i = 0; i < n; i++) { int q; St s; unpack(t->lev[sp.L - 1][i], sp, &q, s);
      if (accept(sp, s) && t->S[q].second == 1) t->f[sp.L - 1][i] = 1; } }
  for (int j = sp.L - 2; j >= 0; j--) { size_t n = t->lev[j].size(); t->f[j].assign(n, 0);
    for (size_t i = 0; i < n; i++) { int q; St s; unpack(t->lev[j][i], sp, &q, s); double td = 0;
      for (auto& tb : t->trans[q]) { long p = t->find(j + 1, pack(tb.first, step(sp, s, tb.second), sp)); if (p >= 0) td += t->f[j + 1][p]; }
      t->f[j][i] = td; } }
  for (double v : t->f[0]) t->total += v;
  return t;
}
double lt_total(void* tp) { return ((Table*)tp)->total; }
int lt_m(void* tp) { return ((Table*)tp)->sp.L; }
long lt_cells(void* tp) { Table* t = (Table*)tp; long n = 0; for (auto& v : t->lev) n += v.size(); return n; }
int lt_opts(void* tp, int pos, u64 cell, int* ang, u64* cells) {
  Table* t = (Table*)tp; const Spec& sp = t->sp; int n = 0;
  if (pos == 0) { St z(sp.capped.size() + sp.pairs.size(), 0);
    for (int a : sp.alpha) { u64 c = pack(t->idx(a, 1), step(sp, z, a), sp); long p = t->find(0, c);
      if (p >= 0 && t->f[0][p] > 0) { ang[n] = a; cells[n] = c; n++; } }
    return n; }
  int q; St s; unpack(cell, sp, &q, s);
  for (auto& tb : t->trans[q]) { u64 c = pack(tb.first, step(sp, s, tb.second), sp); long p = t->find(pos, c);
    if (p >= 0 && t->f[pos][p] > 0) { ang[n] = tb.second; cells[n] = c; n++; } }
  return n;
}
void* lt_weighted(void* tp, const double* om) {
  Table* t = (Table*)tp; const Spec& sp = t->sp; int L = sp.L, na = sp.alpha.size();
  WTable* w = new WTable(); w->om.assign(om, om + (size_t)L * na); w->W.resize(L);
  { size_t n = t->lev[L - 1].size(); w->W[L - 1].assign(n, 0); for (size_t i = 0; i < n; i++) w->W[L - 1][i] = t->f[L - 1][i] > 0 ? 1.0 : 0.0; }
  for (int j = L - 2; j >= 0; j--) { size_t n = t->lev[j].size(); w->W[j].assign(n, 0);
    for (size_t i = 0; i < n; i++) { if (t->f[j][i] <= 0) continue; int q; St s; unpack(t->lev[j][i], sp, &q, s); double tot = 0;
      for (auto& tb : t->trans[q]) { long p = t->find(j + 1, pack(tb.first, step(sp, s, tb.second), sp));
        if (p >= 0 && w->W[j + 1][p] > 0) tot += om[(size_t)(j + 1) * na + t->aidx(tb.second)] * w->W[j + 1][p]; }
      w->W[j][i] = tot; } }
  return w;
}
void lt_free_weighted(void* wp) { delete (WTable*)wp; }
static int pick(const std::vector<double>& wts, double u) { double tot = 0; for (double x : wts) tot += x;
  double r = u * tot, acc = 0; for (size_t i = 0; i < wts.size(); i++) { acc += wts[i]; if (acc >= r) return (int)i; } return (int)wts.size() - 1; }
int lt_draw(void* tp, void* wp, const double* u, int* out) {
  Table* t = (Table*)tp; WTable* w = (WTable*)wp; const Spec& sp = t->sp; int L = sp.L, na = sp.alpha.size();
  std::vector<u64> cs; std::vector<int> as; std::vector<double> ws; St z(sp.capped.size() + sp.pairs.size(), 0);
  for (int a : sp.alpha) { u64 c = pack(t->idx(a, 1), step(sp, z, a), sp); long p = t->find(0, c);
    if (p >= 0 && w->W[0][p] > 0) { cs.push_back(c); as.push_back(a); ws.push_back(w->om[t->aidx(a)] * w->W[0][p]); } }
  if (ws.empty()) return 0;
  int k = pick(ws, u[0]); u64 cell = cs[k]; out[0] = as[k];
  for (int j = 1; j < L; j++) { cs.clear(); as.clear(); ws.clear(); int q; St s; unpack(cell, sp, &q, s);
    for (auto& tb : t->trans[q]) { u64 c = pack(tb.first, step(sp, s, tb.second), sp); long p = t->find(j, c);
      if (p >= 0 && w->W[j][p] > 0) { cs.push_back(c); as.push_back(tb.second); ws.push_back(w->om[(size_t)j * na + t->aidx(tb.second)] * w->W[j][p]); } }
    if (ws.empty()) return 0;
    k = pick(ws, u[j]); cell = cs[k]; out[j] = as[k]; }
  return 1;
}

// lt_viterbi(t, om, out): the admissible half-stack of largest prod om(pos, h_pos) (log-weights, max-product dynamic
// programming over the same cells; ties broken by the order of lang.py); returns 0 if the table is empty.
int lt_viterbi(void* tp, const double* om, int* out) {
  Table* t = (Table*)tp; const Spec& sp = t->sp; int L = sp.L, na = sp.alpha.size();
  std::vector<std::vector<double>> V(L); std::vector<std::vector<int>> nxt(L);   // best log-weight of a completion
  { size_t n = t->lev[L - 1].size(); V[L - 1].assign(n, -INFINITY); nxt[L - 1].assign(n, -1);
    for (size_t i = 0; i < n; i++) if (t->f[L - 1][i] > 0) V[L - 1][i] = 0.0; }
  for (int j = L - 2; j >= 0; j--) { size_t n = t->lev[j].size(); V[j].assign(n, -INFINITY); nxt[j].assign(n, -1);
    for (size_t i = 0; i < n; i++) { if (t->f[j][i] <= 0) continue; int q; St s; unpack(t->lev[j][i], sp, &q, s);
      for (auto& tb : t->trans[q]) { long p = t->find(j + 1, pack(tb.first, step(sp, s, tb.second), sp));
        if (p < 0 || V[j + 1][p] == -INFINITY) continue;
        double v = log(om[(size_t)(j + 1) * na + t->aidx(tb.second)]) + V[j + 1][p];
        if (v > V[j][i]) { V[j][i] = v; nxt[j][i] = (int)p; } } } }
  St z(sp.capped.size() + sp.pairs.size(), 0); double best = -INFINITY; long bi = -1; int ba = 0;
  for (int a : sp.alpha) { long p = t->find(0, pack(t->idx(a, 1), step(sp, z, a), sp));
    if (p < 0 || V[0][p] == -INFINITY) continue; double v = log(om[t->aidx(a)]) + V[0][p];
    if (v > best) { best = v; bi = p; ba = a; } }
  if (bi < 0) return 0;
  out[0] = ba; long p = bi;
  for (int j = 0; j < L - 1; j++) { long q2 = nxt[j][p]; int q; St s; unpack(t->lev[j + 1][q2], sp, &q, s); out[j + 1] = t->S[q].first; p = q2; }
  return 1;
}
}
