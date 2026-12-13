// Compile this translation unit instead of verifier.cpp for both entry points.
#include "verifier.cpp"

#ifndef BIN_COUNT
#define BIN_COUNT 256
#endif

// The flag indicates keeping the initial winner. A correction may hit another
// draft anyway. To count reuse, check membership of the returned token in ids.
extern "C" int verify_binned(int n, int k, const double* p, const double* q,
                             const int* ids, const double* randoms,
                             double* win, int* hit) {
    const int B=BIN_COUNT;
    auto group = [&](int i) {
        if (q[i]==0. || p[i] >= k*q[i]) return B;
        return std::min(B-1, int((p[i]/q[i])*(double(B)/k)));
    };
    std::vector<double> P(B+1), Q(B+1), rate(B+1);
    std::vector<int> draft(k);
    for (int i=0; i<n; ++i) {
        int g=group(i);
        P[g]+=p[i];
        Q[g]+=q[i];
    }
    for (int j=0; j<k; ++j) draft[j]=group(ids[j]);
    int pos=winning_position(B+1,k,P.data(),Q.data(),draft.data(),randoms,rate.data());
    for (int g=0; g<=B; ++g) if (Q[g]>0) rate[g]/=Q[g];
    auto mass = [&](int i) {return q[i]*rate[group(i)];};
    if (win) for (int i=0; i<n; ++i) win[i]=mass(i);
    const int token=ids[pos];
    *hit=1;
    if (randoms[k]*mass(token)<p[token]) return token;
    *hit=0;
    // Only needed on a rejection when the caller omits the full winner law.
    std::vector<double> residual(n);
    double total=0.;
    for (int i=0; i<n; ++i) {
        residual[i]=std::max(0.,p[i]-(win ? win[i] : mass(i)));
        total+=residual[i];
    }
    int last=token;
    double u=randoms[k+1]*total;
    for (int i=0; i<n; ++i) if (residual[i]>0) {
        last=i;
        u-=residual[i];
        if (u<0.) return i;
    }
    return last;
}
