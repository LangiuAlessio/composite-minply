// lamtable: the table F of admissible SYMMETRIC laminates (half-stack of L = N/2 plies), cell for cell the
// construction of paper2_language/exp_2026-09-28/lang.py (Spec + Language.build): DFA state (angle, run <= 3,
// disorientation <= 45), principal-direction counts capped at the 10% threshold, +-theta differences, forward
// pass pruned by need(s) <= plies left, backward pass of completion counts, last cell with run 1 (mirror).
// Counts are kept as double (for drawing) and modulo the prime 2^61-1 (to compare exactly with python).
// usage: lamtable count <4|8|12> <N>      prints per-level cells, total (double), total mod p, seconds, peak cells
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>
typedef uint64_t u64; typedef __uint128_t u128;
static const u64 P = 2305843009213693951ULL;  // 2^61 - 1
static u64 addm(u64 a, u64 b) { u64 s = a + b; return s >= P ? s - P : s; }

struct Spec {
  std::vector<int> alpha; int N, L, thr;
  std::vector<int> capped;            // principal directions present
  std::vector<int> pairs;             // t > 0 with -t present
  int ci(int a) const { for (size_t i = 0; i < capped.size(); i++) if (capped[i] == a) return (int)i; return -1; }
  int pi(int a, int* sg) const {
    for (size_t k = 0; k < pairs.size(); k++) { if (pairs[k] == a) { *sg = 1; return (int)k; } if (-pairs[k] == a) { *sg = -1; return (int)k; } }
    return -1; }
};
static int adiff(int a, int b) { int d = abs(a - b) % 180; return d < 180 - d ? d : 180 - d; }

// state vector: capped counts then differences
typedef std::vector<int> St;
static St step(const Spec& sp, const St& s, int b) {
  St t = s; int i = sp.ci(b); if (i >= 0 && t[i] < sp.thr) t[i]++;
  int sg; int k = sp.pi(b, &sg); if (k >= 0) t[sp.capped.size() + k] += sg; return t;
}
static int true_pair(const Spec& sp, const St& s, int t) {
  int nc = sp.capped.size(); int sg; int k = sp.pi(t, &sg); int d = s[nc + k];
  int ia = sp.ci(t), ib = sp.ci(-t);
  if (ia >= 0 && ib >= 0) {
    int a = s[ia], b = s[ib], T = sp.thr;
    if (a >= T && b >= T) return abs(d);
    if (a < T && b < T) { int F = std::max(std::max(a, b), T); return 2 * F - a - b; }
    if (a < T) { int bt = a - d; int F = std::max(std::max(a, bt), T); return 2 * F - a - bt; }
    int at = b + d; int F = std::max(std::max(at, b), T); return 2 * F - at - b;
  }
  return abs(d);
}
static int need(const Spec& sp, const St& s) {
  int tot = 0; std::vector<int> p45;
  for (int t : sp.pairs) { tot += true_pair(sp, s, t); if (sp.ci(t) >= 0) { p45.push_back(t); p45.push_back(-t); } }
  for (size_t i = 0; i < sp.capped.size(); i++) {
    int a = sp.capped[i]; if (std::find(p45.begin(), p45.end(), a) != p45.end()) continue;
    if (s[i] < sp.thr) tot += sp.thr - s[i];
  }
  return tot;
}
static bool accept(const Spec& sp, const St& s) {
  int nc = sp.capped.size(); for (int i = 0; i < nc; i++) if (s[i] < sp.thr) return false;
  for (size_t i = nc; i < s.size(); i++) if (s[i] != 0) return false; return true;
}
// packing: q (6 bits) | capped counts (5 bits each) | differences (+63, 7 bits each): 61 bits on 12 orientations, L <= 63
static u64 pack(int q, const St& s, const Spec& sp) {
  u64 k = (u64)q; int sh = 6;
  for (size_t i = 0; i < sp.capped.size(); i++) { k |= (u64)s[i] << sh; sh += 5; }
  for (size_t i = sp.capped.size(); i < s.size(); i++) { k |= (u64)(s[i] + 63) << sh; sh += 7; }
  return k;
}
static void unpack(u64 k, const Spec& sp, int* q, St& s) {
  *q = k & 63; int sh = 6; s.assign(sp.capped.size() + sp.pairs.size(), 0);
  for (size_t i = 0; i < sp.capped.size(); i++) { s[i] = (k >> sh) & 31; sh += 5; }
  for (size_t i = sp.capped.size(); i < s.size(); i++) { s[i] = (int)((k >> sh) & 127) - 63; sh += 7; }
}

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: lamtable count 4|8|12 N\n"); return 2; }
  int na = atoi(argv[2]); Spec sp; sp.N = atoi(argv[3]); sp.L = sp.N / 2;
  if (na == 4) sp.alpha = {0, 45, -45, 90};
  else if (na == 8) sp.alpha = {0, 30, -30, 45, -45, 60, -60, 90};
  else sp.alpha = {0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75, 90};
  { int t = 0; while (2 * t < 0.1 * sp.N) t++; sp.thr = t; }
  for (int a : sp.alpha) if (a == 0 || a == 45 || a == -45 || a == 90) sp.capped.push_back(a);
  for (int a : sp.alpha) if (a > 0 && std::find(sp.alpha.begin(), sp.alpha.end(), -a) != sp.alpha.end()) sp.pairs.push_back(a);
  // DFA, same order as build_dfa
  std::vector<std::pair<int,int>> S; for (int a : sp.alpha) for (int r = 1; r <= 3; r++) S.push_back({a, r});
  auto idx = [&](int a, int r) { for (size_t i = 0; i < S.size(); i++) if (S[i].first == a && S[i].second == r) return (int)i; return -1; };
  std::vector<std::vector<std::pair<int,int>>> trans(S.size());
  for (size_t i = 0; i < S.size(); i++) { int a = S[i].first, r = S[i].second;
    for (int b : sp.alpha) { if (adiff(a, b) > 45) continue;
      if (b == a) { if (r < 3) trans[i].push_back({idx(a, r + 1), b}); } else trans[i].push_back({idx(b, 1), b}); } }
  auto t0 = std::chrono::steady_clock::now();
  // forward: level keys only (pruned), as lang.py g[j]
  std::vector<std::vector<u64>> lev(sp.L);
  { std::unordered_map<u64, char> m; St z(sp.capped.size() + sp.pairs.size(), 0);
    for (int a : sp.alpha) { St s = step(sp, z, a); if (need(sp, s) > sp.L - 1) continue; m[pack(idx(a, 1), s, sp)] = 1; }
    for (auto& kv : m) lev[0].push_back(kv.first); std::sort(lev[0].begin(), lev[0].end()); }
  size_t peak = lev[0].size();
  for (int j = 1; j < sp.L; j++) {
    int rem = sp.L - j - 1; std::unordered_map<u64, char> m; m.reserve(lev[j - 1].size() * 2);
    for (u64 k : lev[j - 1]) { int q; St s; unpack(k, sp, &q, s);
      for (auto& tb : trans[q]) { St s2 = step(sp, s, tb.second); if (need(sp, s2) > rem) continue; m[pack(tb.first, s2, sp)] = 1; } }
    lev[j].reserve(m.size()); for (auto& kv : m) lev[j].push_back(kv.first); std::sort(lev[j].begin(), lev[j].end());
    peak = std::max(peak, lev[j].size());
  }
  // backward: completions (double and mod p)
  std::vector<double> fd_next, fd; std::vector<u64> fm_next, fm;
  { size_t n = lev[sp.L - 1].size(); fd_next.assign(n, 0); fm_next.assign(n, 0);
    for (size_t i = 0; i < n; i++) { int q; St s; unpack(lev[sp.L - 1][i], sp, &q, s);
      if (accept(sp, s) && S[q].second == 1) { fd_next[i] = 1; fm_next[i] = 1; } } }
  size_t total_cells = lev[sp.L - 1].size();
  for (int j = sp.L - 2; j >= 0; j--) {
    size_t n = lev[j].size(); fd.assign(n, 0); fm.assign(n, 0); total_cells += n;
    const std::vector<u64>& nx = lev[j + 1];
    for (size_t i = 0; i < n; i++) { int q; St s; unpack(lev[j][i], sp, &q, s); double td = 0; u64 tm = 0;
      for (auto& tb : trans[q]) { u64 k2 = pack(tb.first, step(sp, s, tb.second), sp);
        auto it = std::lower_bound(nx.begin(), nx.end(), k2);
        if (it != nx.end() && *it == k2) { size_t p = it - nx.begin(); td += fd_next[p]; tm = addm(tm, fm_next[p]); } }
      fd[i] = td; fm[i] = tm; }
    fd_next.swap(fd); fm_next.swap(fm);
  }
  double tot = 0; u64 totm = 0; for (size_t i = 0; i < fd_next.size(); i++) { tot += fd_next[i]; totm = addm(totm, fm_next[i]); }
  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("alpha %d N %d thr %d total %.17g total_mod_p %llu cells_total %zu peak_level_cells %zu seconds %.2f\n",
         na, sp.N, sp.thr, tot, (unsigned long long)totm, total_cells, peak, sec);
  return 0;
}
