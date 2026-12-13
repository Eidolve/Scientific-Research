// Fixed-width and fixed-depth tree inference. The independent implementations
// in paths.py and replay.py retain a readable reference.
#include "step.cpp"
#include <limits>
struct Trial {
    int k,L,n,history,window;
    std::vector<int> parent,tok,depth,path;
    Trial(int k_,int l_,int n_,int c_)
      : k(k_),L(l_),n(n_),history(c_-1),window(c_),
        parent(k*L+1),tok(k*L+1),depth(k*L+1),path(k*L){}
    int root;
    const double *draft;
    const double *q(int t) {
        int a=t?tok[parent[t]]:root;
        return draft+(a*n+tok[t])*n;
    }
    int build(int pre,int last,const double* table,const double* random,
              int* tokens,float* mask) {
        root=pre; tok[0]=last; draft=table;
        int size=1;
        for(int i=0;i<k;++i) {
            int node=0;
            for(int l=0;l<L;++l) {
                double z=*random++;
                auto row=q(node);
                int x=0;
                while(x<n-1 && (z-=row[x])>=0) ++x;
                int j=1;
                while(j<size && (parent[j]!=node || tok[j]!=x)) ++j;
                if(j==size) { ++size;parent[j]=node;tok[j]=x;depth[j]=l+1; }
                node=j; path[i*L+l]=j;
            }
        }
        std::copy(tok.begin(),tok.begin()+size,tokens);
        for(float slope: {-1.f,-.25f,-.0625f,-.015625f})
            for(int j=0;j<size;++j) {
                auto r=mask+(history+size)*j;
                std::fill(r,r+depth[j],-INFINITY);
                for(int b=depth[j];b<history;b++) r[b]=slope*(history+depth[j]-b);
                std::fill(r+history,r+history+size,-INFINITY);
                for(int x=j;x;x=parent[x]) r[history+x]=slope*(depth[j]-depth[x]);
                r[history]=slope*depth[j];
                if(j==size-1) mask+=(history+size)*size;
            }
        return size;
    }

    int verify(const double* probs,const double* random,int* chain,int* output,int mode) {
        Vec pi(k+1),winner(n),joint(k+1),stop(L),residual(L*n),total(L);
        pi[k]=1;
        int count=k,node=0;
        std::vector<int> left(k),ids(k);
        std::iota(left.begin(),left.end(),0);
        double s=1;
        chain[0]=0;
        for(int l=0;l<L;l++) {
            auto p=probs+node*n;
            for(int a=0;a<count;a++) ids[a]=tok[path[left[a]*L+l]];
            if(mode==1) {
                std::fill(pi.begin(),pi.end(),0.);
                pi[count]=1.;
            }
            int chosen=verification_level(n,k,count,mode!=0,s,p,q(node),pi.data(),ids.data(),random,
                            winner.data(),joint.data());
            random+=k;
            double mass=std::accumulate(joint.begin(),joint.end(),0.);
            for(int a=1;a<=k;a++) pi[a]=joint[a]/mass;
            int survivors=0;
            for(int a=0;a<count;a++) if(ids[a]==chosen) left[survivors++]=left[a];
            count=survivors;
            node=path[left[0]*L+l];
            chain[l+1]=node;
            output[l]=chosen;
            for(int a=0;a<n;a++) {
                residual[l*n+a]=std::max(0.,s*p[a]-winner[a]);
                total[l]+=residual[l*n+a];
            }
            stop[l]=s<1?total[l]/(1-s+total[l]):1;
            s=std::min(1.,s*p[chosen]/winner[chosen]);
        }
        int prefix=L;
        double mass=1;
        const double *corr=probs+n*node;
        if(*random++>=s) {
            while(prefix) {
                --prefix;
                if(prefix==0 || *random++<stop[prefix]) break;
            }
            corr=residual.data()+n*prefix;
            mass=total[prefix];
        }
        double u=*random*mass;
        int x=0;
        while(x<n-1 && (u-=corr[x])>=0) ++x;
        output[prefix]=x;
        return prefix+1;
    }
};

extern "C" Trial* create(int k,int l,int n,int c){return new Trial(k,l,n,c);}
extern "C" void destroy(Trial *t){delete t;}
extern "C" int build(Trial *t,int pre,int last,const double* table,const double* random,
                      int* tokens,float* mask) {return t->build(pre,last,table,random,tokens,mask);}
extern "C" int verify(Trial *t,const double* p,const double* random,int* chain,int* output,int mode){
    return t->verify(p,random,chain,output,mode);}
