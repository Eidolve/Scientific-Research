// Build with verifier.cpp. All draws and analytic hit calculations are untimed.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

extern "C" int verify_row(int, int, const double*, const double*, const int*,
                          const double*, double*, int*);

#ifdef BENCH_BINNED
extern "C" int verify_binned(int, int, const double*, const double*, const int*,
                             const double*, double*, int*);
#endif

using Vec = std::vector<double>;
using Real = long double;
struct Draw { std::array<int,8> id; std::array<double,10> u; };

void normalize(Vec& x) {
    const Real z = std::accumulate(x.begin(),x.end(),0.L);
    for (auto& a : x) a /= z;
}

// Recursive rejection. Keep the unnormalized residual and stop at first hit.
int recursive(const Vec& p, const Vec& q, int k, const Draw& d, Vec& buf) {
    const double* r = p.data();
    double mass = 1.;
    for (int a=0; a<k; ++a) {
        const int i = d.id[a];
        if (d.u[a]*q[i]*mass < r[i]) return i;
        double next = 0.;
        for (size_t j=0; j<p.size(); ++j) {
            buf[j] = std::max(0., r[j] - mass*q[j]);
            next += buf[j];
        }
        r = buf.data();
        mass = next;
    }
    double u = mass*d.u[k+1];
    int last = 0;
    for (size_t j=0; j<p.size(); ++j) {
        if (r[j]>0) last=int(j);
        u -= r[j];
        if (u<0) return int(j);
    }
    return last;
}

// Independent extended-precision upper bound from all likelihood prefixes.
Real optimum(const Vec& p, const Vec& q, int k) {
    std::vector<int> order;
    for (size_t i=0; i<q.size(); ++i) if (q[i]>0) order.push_back(int(i));
    std::sort(order.begin(),order.end(),[&](int i,int j) {
        return Real(p[i])*q[j] < Real(p[j])*q[i];
    });
    Real x=0, y=0, miss=0;
    for (int i:order) {
        x += q[i];
        y += p[i];
        miss = std::max(miss,std::pow(x,k)-y);
    }
    return 1-miss;
}

Real recursive_hit(const Vec& p, const Vec& q, int k) {
    std::vector<Real> r(p.begin(),p.end());
    Real mass=1;
    for (int a=0; a<k; ++a) {
        Real sum=0;
        for (size_t i=0; i<r.size(); ++i) {
            r[i]=std::max(0.L,r[i]-mass*q[i]);
            sum+=r[i];
        }
        mass=sum;
    }
    return 1-mass;
}

int main() {
    constexpr int contexts=6, trials=32;
    volatile unsigned sink=0;
#ifdef BENCH_BINNED
    std::cout << "vocab,draft_support,k,laws,rows,optimal_hit,recursive_hit,"
              << "max_winner_mass_error,max_keep_gap,binned_us,recursive_us,mean_keep\n"
              << std::setprecision(12);
#else
    std::cout << "vocab,draft_support,k,laws,rows,optimal_hit,recursive_hit,"
              << "max_winner_mass_error,max_hit_error,verifier_us,recursive_us\n"
              << std::setprecision(12);
#endif
    for (int v : {4096,32000,128000}) for (int support : {v,128})
    for (int k : {4,8}) {
        Real keep=0, best=0, baseline=0, mass_err=0, hit_err=0;
        double ms[2]={};
        Vec p(v),q(v),win(v),buf(v);
        for (int c=0; c<contexts; ++c) {
            std::mt19937_64 gen(60013+c);
            std::normal_distribution<double> noise(0,0.85);
            for (int i=0;i<v;++i) {
                p[i]=std::pow(i+5.,-1.12)*std::exp(noise(gen));
                q[i]=std::pow(i+5.,-1.01)*std::exp(noise(gen));
            }
            if (support<v) {
                auto sorted=q;
                auto cut=sorted.begin()+support-1;
                std::nth_element(sorted.begin(),cut,sorted.end(),std::greater<double>());
                for (auto& x:q) if (x<*cut) x=0;
            }
            normalize(p);
            normalize(q);
            std::discrete_distribution<int> proposal(q.begin(),q.end());
            std::uniform_real_distribution<double> uniform;
            std::array<Draw,trials> draws;
            for (auto& d:draws) {
                for (int& i:d.id) i=proposal(gen);
                for (double& u:d.u) u=uniform(gen);
            }
            // Alternate batch order and warm each method on the same law.
            for (int round=0;round<2;++round) {
                int mode=(round+c)%2;
                auto call = [&](const Draw& d) {
                    int hit;
                    return mode ? recursive(p,q,k,d,buf)
#ifdef BENCH_BINNED
                         : verify_binned(v,k,p.data(),q.data(),d.id.data(),d.u.data(),nullptr,&hit);
#else
                         : verify_row(v,k,p.data(),q.data(),d.id.data(),d.u.data(),win.data(),&hit);
#endif
                };
                sink += call(draws[0]);
                auto start=std::chrono::steady_clock::now();
                for (const auto& d:draws) sink += call(d);
                ms[mode]+=std::chrono::duration<double,std::micro>(
                       std::chrono::steady_clock::now()-start).count();
            }
#ifdef BENCH_BINNED
            int kept;
            verify_binned(v,k,p.data(),q.data(),draws[0].id.data(),draws[0].u.data(),win.data(),&kept);
#endif
            const Real opt = optimum(p,q,k);
            best += opt;
            baseline += recursive_hit(p,q,k);
            Real mass=0, hit=0;
            for (int i=0;i<v;++i) {
                if (!std::isfinite(win[i]) || win[i]<0) return 1;
                mass += win[i];
                hit += std::min(p[i],win[i]);
            }
            keep += hit;
            mass_err = std::max(mass_err,std::abs(mass-1));
            hit_err = std::max(hit_err,std::abs(hit-opt));
        }
        const int rows=contexts*trials;
        std::cout << v << ',' << support << ',' << k << ',' << contexts << ',' << rows
                  << ',' << best/contexts << ',' << baseline/contexts
                  << ',' << mass_err << ',' << hit_err
                  << ',' << ms[0]/rows << ',' << ms[1]/rows
#ifdef BENCH_BINNED
                  << ',' << keep/contexts
#endif
                  << std::endl;
    }
}
