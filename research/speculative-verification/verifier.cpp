// One row of the iid verifier. Compile as a C++17 shared library.
// Inputs p and q are normalized. ids holds k iid q draws.
// randoms supplies k + 2 independent uniforms on [0,1).
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace {
struct Token {
    double ratio = 0, rate = 0, used = 0;
    int bin = -1;
    std::vector<std::pair<double, int>> cuts;
};
// (right^k-left^k)/(right-left) without subtracting nearly equal powers.
double slope(double left, double right, int k) {
    if (k == 1) return 1;
    if (k == 2) return left + right;
    if (k == 4) return (left+right)*(left*left+right*right);
    if (!left) return std::pow(right, k-1);
    return std::pow(right,k-1)*(-std::expm1(k*std::log1p((left-right)/right)))
             /((right-left)/right);
}

int winning_position(int n, int k, const double* p, const double* q,
                          const int* ids, const double* randoms,
                          double* win) {
    std::vector<Token> t(n);
    std::vector<int> order, waiting;
    for (int i=0; i<n; ++i) {
        win[i] = 0;
        if (q[i] > 0) {
            t[i].ratio = p[i]/q[i];
            order.push_back(i);
        }
    }
    std::sort(order.begin(), order.end(), [&](int i, int j) {
        return t[i].ratio != t[j].ratio ? t[i].ratio < t[j].ratio : i < j;
    });
    size_t first = 0;
    double x = 0;
    for (int i : order) {
        double y = x+q[i];
        t[i].rate = (x==y) ? k*std::pow(x,k-1) : slope(x,y,k);
        x = y;
        win[i] = q[i]*t[i].rate;
        if (win[i] < p[i]) waiting.push_back(i);
        while (first < waiting.size() && win[i] > p[i]) {
            int j = waiting[first];
            double want=p[j]-win[j], extra=win[i]-p[i];
            double d=std::min(want,extra);
            double gap=t[i].rate-t[j].rate;
            if (gap<=0) break; // possible only from roundoff
            double z=d/gap;
            t[i].used += z;
            t[j].used += z;
            t[i].cuts.emplace_back(t[i].used,j);
            t[j].cuts.emplace_back(t[j].used,i);
            win[i] = extra<=want ? p[i] : win[i]-d;
            win[j] = want<=extra ? p[j] : win[j]+d;
            if (want<=extra) ++first;
        }
    }
    for (size_t j=0; j<order.size(); ++j) t[order[j]].bin = int(j);
    int best=-1, position=-1;
    for (int a=0; a<k; ++a) {
        int i = ids[a];
        auto& cuts=t[i].cuts;
        double u=randoms[a]*q[i];
        auto it=std::upper_bound(cuts.begin(),cuts.end(),u,
                                 [](double x, const auto& p) { return x < p.first; });
        int bin=t[it==cuts.end() ? i : it->second].bin;
        if (bin>best) { best=bin; position=a; }
    }
    return position;
}
}

extern "C" int verify_row(int n, int k, const double* p, const double* q,
                          const int* ids, const double* randoms,
                          double* win, int* hit) {
    const int token=ids[winning_position(n,k,p,q,ids,randoms,win)];
    *hit=1;
    if (randoms[k]*win[token] < p[token]) return token;
    *hit=0;
    double total=0;
    for (int i=0;i<n;++i) total+=std::max(0.,p[i]-win[i]);
    double u=total*randoms[k+1];
    int last=token;
    for (int i=0;i<n;++i) if (p[i]>win[i]) {
        last=i;
        u-=p[i]-win[i];
        if (u<0) return i;
    }
    return last;
}
