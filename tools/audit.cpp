// audit -- check that clauses are consequences of a CNF.
//
//   audit <formula.cnf> <clauses.txt> [max_clauses] [conflict_limit]
//
// For every clause C (sampled evenly when there are more than max_clauses)
// the formula is solved under the assumption that C is false.  UNSAT means C
// is implied.  SAT is a counterexample: the clause is NOT a consequence.
//
// Exit codes:
//   0: all checked clauses were proven implied (0 NOT implied, 0 undecided)
//   1: at least one clause was NOT implied (counterexample found)
//   2: usage or I/O error
//   3: inconclusive (0 NOT implied, but at least one clause hit conflict_limit)
#include "cadical.hpp"
#include "../src/model.hpp"
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: audit formula.cnf clauses.txt [max] [conflicts]\n"); return 2; }
  long maxc = argc > 3 ? atol(argv[3]) : 1000000000L;
  int climit = argc > 4 ? atoi(argv[4]) : 100000;
  shaman::Cnf cnf; std::string err;
  if (!cnf.load(argv[1], err)) { fprintf(stderr, "%s\n", err.c_str()); return 2; }
  std::vector<std::vector<int>> cls;
  FILE *f = fopen(argv[2], "r");
  if (!f) { fprintf(stderr, "cannot open %s\n", argv[2]); return 2; }
  std::vector<int> cur; int x;
  while (fscanf(f, "%d", &x) == 1) { if (x) cur.push_back(x); else { cls.push_back(cur); cur.clear(); } }
  fclose(f);
  CaDiCaL::Solver S;
  S.set("quiet", 1);
  for (int l : cnf.lits) S.add(l);
  long n = (long) cls.size(), step = n > maxc ? n / maxc : 1;
  long implied = 0, counter = 0, unknown = 0, checked = 0, lits = 0, maxlen = 0;
  for (long i = 0; i < n; i += step) {
    for (int l : cls[i]) S.assume(-l);
    S.limit("conflicts", climit);
    int r = S.solve();
    checked++; lits += (long) cls[i].size();
    if ((long) cls[i].size() > maxlen) maxlen = (long) cls[i].size();
    if (r == 20) implied++;
    else if (r == 10) {
      counter++;
      if (counter <= 5) { printf("NOT IMPLIED (clause %ld):", i); for (int l : cls[i]) printf(" %d", l); printf("\n"); }
    } else unknown++;
  }
  printf("audit: %ld clauses in file, %ld checked, %ld implied, %ld NOT implied, %ld undecided; avg length %.2f, max %ld\n",
         n, checked, implied, counter, unknown, checked ? (double) lits / checked : 0.0, maxlen);
  return counter ? 1 : (unknown ? 3 : 0);
}
