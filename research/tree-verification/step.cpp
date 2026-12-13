// One level of iid path verification. The output 'post' is the law of how
// many drafts agree with the chosen TOKEN, conditional on that token winning.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace {
using Vec=std::vector<double>;
struct Token {
    double ratio=0, slope=0, left=0, moved=0;
    int rank=-1;
    std::vector<std::pair<int,double>> marks;
};

// Divided difference of G at endpoints x,y without subtracting close values.
double rate(double x, double y, const double* pi, int k) {
    double sum=0, power=1, v=0;
    for(int i=1;i<=k;++i) {
        v=y*v+power;
        sum+=pi[i]*v;
        power*=x;
    }
    return sum;
}

// Accumulate joint probability of winning at this bin and multiplicity m.
// A=a+bz records strictly smaller score, B=c+dz records smaller or equal.
// V_l=B V_{l-1}+A^{l-1}, giving the l possible locations of the first max.
void count_law(double a, double b, double c, double d, double mass,
               const double* pi, int k, double* post) {
    Vec power(k+1), v(k+1);
    power[0]=1;
    for(int l=1;l<=k;++l) {
        for(int r=l-1;r>=0;--r) {
            v[r]=power[r]+c*v[r]+(r?d*v[r-1]:0);
            post[r+1]+=mass*pi[l]*v[r];
        }
        for(int r=l;r>=0;--r)
            power[r]=a*power[r]+(r?b*power[r-1]:0);
    }
}
}

extern "C" int verification_level(int n, int k, int count, int exchange, double budget,
                    const double* p, const double* q, const double* pi,
                    const int* tokens, const double* uniforms,
                    double* winner, double* post) {
    std::vector<Token> t(n);
    std::vector<int> order, wait;
    std::fill(winner,winner+n,0.);
    std::fill(post,post+k+1,0.);
    for(int i=0;i<n;++i) if(q[i]>0) {
        t[i].ratio=p[i]/q[i];
        order.push_back(i);
    }
    std::sort(order.begin(),order.end(),[&](int a,int b) {
        return t[a].ratio==t[b].ratio?a<b:t[a].ratio<t[b].ratio;
    });
    size_t first=0;
    int rank=0;
    double left=0;
    for(int i:order) {
        auto& u=t[i];
        u.rank=rank++;
        u.left=left;
        u.slope=rate(left,left+q[i],pi,k);
        left+=q[i];
        winner[i]=q[i]*u.slope;
        if(!exchange) continue;
        if(winner[i]<budget*p[i]) wait.push_back(i);
        while(first<wait.size() && winner[i]>budget*p[i]) {
            int j=wait[first];
            auto& v=t[j];
            double need=budget*p[j]-winner[j], extra=winner[i]-budget*p[i];
            double delta=std::min(need,extra);
            if(u.slope<=v.slope) break; // Roundoff on an equal slope.
            double z=delta/(u.slope-v.slope);
            u.marks.emplace_back(j,z);
            v.marks.emplace_back(i,z);
            u.moved+=z;
            v.moved+=z;
            winner[i]=extra<=need?budget*p[i]:winner[i]-delta;
            winner[j]=need<=extra?budget*p[j]:winner[j]+delta;
            if(need<=extra) ++first;
        }
    }
    int best=-1, token=-1;
    for(int a=0;a<count;++a) {
        int i=tokens[a], mark=i;
        double z=uniforms[a]*q[i];
        for(auto [j,m]:t[i].marks) {
            z-=m;
            if(z<0) {mark=j;break;}
        }
        if(t[mark].rank>best) {best=t[mark].rank; token=i;}
    }
    auto& v=t[token];
    v.marks.emplace_back(token,std::max(0.,q[token]-v.moved));
    std::sort(v.marks.begin(),v.marks.end(),[&](auto a,auto b){
        return t[a.first].rank<t[b.first].rank;
    });
    double lower=0;
    for(auto [j,m]:v.marks) {
        double a=std::max(0.,t[j].left-lower);
        count_law(a,lower,std::max(0.,a+q[j]-m),lower+m,m,pi,k,post);
        lower+=m;
    }
    // Keep joint masses here. The caller compares their sum to winner[token].
    return token;
}
