#include <cuda_runtime_api.h>
#include <algorithm>
#include <atomic>
#include <climits>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <memory>
#include <sys/stat.h>
#include <stdexcept>
#include "muscle.h"
#include "mega.h"
#include "eacluster.h"
#include "hmmrolling.h"
#include "cuda_pairs.h"
#include "cuda_pair_types.h"
#include "cuda_consistency.h"
#include "large_consistency.h"
#include "large_buildpost.h"
#include "cuda_usorter.h"
#include "cuda_pprog.h"
#include "cuda_transaln.h"
#include "sparseposttranspose.h"

static void clearPProgWorkspace();

// The stock CPU option list is separate from the CUDA build's parser.
extern bool opt_gpu, optused_gpu;
extern uint opt_gpu_device;
extern bool optset_gpu_device;
extern uint opt_replicates;
extern bool optset_replicates;
extern string opt_perm;
extern bool optset_perm;

#if !defined(__GNUC__) || defined(__clang__) || !defined(__AVX2__) || !defined(__FMA__) || !defined(__FAST_MATH__)
#error "The CUDA protein backend requires the GCC AVX2/FMA fast-math CPU reference build"
#endif

namespace {
using namespace gpu_pairs;
struct Statistics {
    size_t gpu=0,candidates=0,attempts=0,retries=0;
};
Statistics postStats,centerStats,scoreStats;
unsigned directPasses=0;
size_t buildPostCalls=0,buildPostCandidates=0;
size_t bytesToDevice=0,bytesToHost=0;
int g_CudaDeviceId=0;
bool g_CudaDeviceEligible=true;
std::atomic<bool> g_CudaContextStarted{false};
std::atomic<bool> g_CudaDeviceValidated{false};

inline void safeCudaFree(void *p) noexcept
{
    if (!p) return;
    if (cudaFree(p)!=cudaSuccess) cudaGetLastError();
}
inline void safeCudaFreeHost(void *p) noexcept
{
    if (!p) return;
    if (cudaFreeHost(p)!=cudaSuccess) cudaGetLastError();
}

std::shared_future<cudaError_t> &contextWarmup()
{
    static std::shared_future<cudaError_t> ready;
    return ready;
}
double clockSeconds()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
void check(cudaError_t status)
{
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void ensureDeviceSelected()
{
    if (!g_CudaDeviceValidated.load(std::memory_order_relaxed)) {
        int devCount=0;
        check(cudaGetDeviceCount(&devCount));
        if (g_CudaDeviceId<0 || g_CudaDeviceId>=devCount)
            Die("Invalid -gpu_device %d (available CUDA devices: %d)",g_CudaDeviceId,devCount);
        g_CudaDeviceValidated.store(true,std::memory_order_relaxed);
    }
    check(cudaSetDevice(g_CudaDeviceId));
    g_CudaContextStarted.store(true, std::memory_order_relaxed);
}
template<class T> struct DeviceBuffer {
    T *ptr=nullptr;
    size_t capacity=0;
    DeviceBuffer()=default;
    DeviceBuffer(const DeviceBuffer &)=delete;
    ~DeviceBuffer() {if (ptr) safeCudaFree(ptr);}
    void clear() {
        if (ptr) {safeCudaFree(ptr);ptr=nullptr;capacity=0;}
    }
    void reserve(size_t n) {
        if (n<=capacity) return;
        ensureDeviceSelected();
        const size_t step=std::min(capacity/2,size_t(256*1024*1024)/sizeof(T));
        n=std::max(n,capacity+step);
        const size_t quantum=std::max(size_t(1),size_t(2*1024*1024)/sizeof(T));
        if (n>=quantum) n=((n+quantum-1)/quantum)*quantum;
        if (ptr) {check(cudaFree(ptr));ptr=nullptr;capacity=0;}
        check(cudaMalloc(reinterpret_cast<void **>(&ptr),n*sizeof(T))); capacity=n;
    }
    void upload(const T *host,size_t n) {
        reserve(n);check(cudaMemcpy(ptr,host,n*sizeof(T),cudaMemcpyHostToDevice));
        bytesToDevice+=n*sizeof(T);
    }
    void download(T *host,size_t n) const {
        if (n) check(cudaMemcpy(host,ptr,n*sizeof(T),cudaMemcpyDeviceToHost));
        bytesToHost+=n*sizeof(T);
    }
};

template<class T> struct PinnedStaging {
    T *ptr=nullptr;
    size_t capacity=0;
    bool pinned=false;
    PinnedStaging()=default;
    PinnedStaging(const PinnedStaging &)=delete;
    ~PinnedStaging() {clear();}
    void clear() {
        if (!ptr) return;
        if (pinned) safeCudaFreeHost(ptr);
        else std::free(ptr);
        ptr=nullptr;capacity=0;pinned=false;
    }
    void reserve(size_t n) {
        if (n<=capacity) return;
        const size_t grow=std::max(n,capacity+capacity/2);
        clear();
        void *p=nullptr;
        if (grow*sizeof(T)<=32ULL*1024*1024) {
            ensureDeviceSelected();
            if (cudaHostAlloc(&p,grow*sizeof(T),cudaHostAllocDefault)==cudaSuccess) {
                ptr=static_cast<T *>(p);capacity=grow;pinned=true;return;
            }
            cudaGetLastError();
        }
        p=std::malloc(grow*sizeof(T));
        if (!p) throw std::bad_alloc();
        ptr=static_cast<T *>(p);capacity=grow;pinned=false;
    }
};

struct SeqTableCache {
    const Sequence * const *dataPtr=nullptr;
    size_t count=0;
    const Sequence *firstSeq=nullptr;
    const Sequence *lastSeq=nullptr;
    vector<int> offsets;
    size_t totalLetters=0;
    DeviceBuffer<byte> seq;
    DeviceBuffer<Edge> edges;
    void clear() {
        dataPtr=nullptr;count=0;firstSeq=nullptr;lastSeq=nullptr;
        offsets.clear();totalLetters=0;
        seq.clear();edges.clear();
    }
};

struct Workspace {
    DeviceBuffer<Model> model;
    DeviceBuffer<byte> seq;
    DeviceBuffer<Edge> edges;
    DeviceBuffer<float> expTable, matrix, boundary;
    DeviceBuffer<unsigned> rows, used;
    DeviceBuffer<Job> jobs;
    DeviceBuffer<Result> results;
    DeviceBuffer<Entry> entries;
    DeviceBuffer<char> paths;
    Model hostModel{};
    bool hasHostModel=false;
    SeqTableCache seqCache;

    PinnedStaging<Result> hResults;
    PinnedStaging<unsigned> hRows;
    PinnedStaging<Entry> hEntries;
    PinnedStaging<char> hPaths;

    void initExp() {
        if (expTable.ptr) return;
        vector<float> lut(5*ExpScale+1);
        float (*volatile hostExp)(float)=::expf;
        for (unsigned k=0;k<lut.size();++k) lut[k]=hostExp(-float(k)/ExpScale);
        expTable.upload(lut.data(),lut.size());
    }
    void releaseScratch() {
        model.clear();hasHostModel=false;
        seq.clear();edges.clear();matrix.clear();boundary.clear();
        rows.clear();used.clear();jobs.clear();results.clear();
        entries.clear();paths.clear();seqCache.clear();
        hResults.clear();hRows.clear();hEntries.clear();hPaths.clear();
    }
    void releaseAll() {
        releaseScratch();
        expTable.clear();
    }
};
struct SavedCsr {
    struct Source {unsigned pair,rows,entries;};
    vector<Source> sources;
    DeviceBuffer<Entry> entries;
    DeviceBuffer<unsigned> rows;
};
struct RetainedPosteriors {
    const MPCFlat *model=nullptr;
    bool skipHostDownload=false;
    bool hostSkipped=false;
    size_t nnz=0,pairs=0,edgeLimit=0;
    vector<std::unique_ptr<SavedCsr>> chunks;
    void clear() {chunks.clear();model=nullptr;skipHostDownload=false;hostSkipped=false;nnz=pairs=edgeLimit=0;}
};
RetainedPosteriors retained;
Workspace &workspace()
{
    static Workspace ws;
    return ws;
}
struct ConsistencyWorkspace {
    DeviceBuffer<Link> links;
    DeviceBuffer<Neighbor> neighbors;
    DeviceBuffer<Term> terms;
    DeviceBuffer<float> a, b;
    DeviceBuffer<unsigned> ds, owner, weight, mate, active, bounds;
    DeviceBuffer<unsigned> termStarts[2];
    DeviceBuffer<unsigned> offsets, keys, ids, sortKeysOut, sortIdsOut;
    DeviceBuffer<byte> blocked, sortScratch;
    DeviceBuffer<CsrPair> descriptors;
    void clear() {
        links.clear(); neighbors.clear(); terms.clear();
        a.clear(); b.clear();
        ds.clear(); owner.clear(); weight.clear(); mate.clear(); active.clear(); bounds.clear();
        termStarts[0].clear(); termStarts[1].clear();
        offsets.clear(); keys.clear(); ids.clear(); sortKeysOut.clear(); sortIdsOut.clear();
        blocked.clear(); sortScratch.clear();
        descriptors.clear();
    }
};
ConsistencyWorkspace &consWorkspace()
{
    static ConsistencyWorkspace cw;
    return cw;
}
struct ResidueSpan {const byte *data; unsigned len;};
struct IdPair {unsigned a,b;};
struct Prepared {unsigned index; Job job; bool rolling;};
Model getModel()
{
#include "hmmscores.h"
    Model p{tSM,tSI,tSJ,tMM,tMI,tMJ,tIM,tII,tJM,tJJ,MIN_SPARSE_SCORE,{},{}};
    memcpy(p.ins,InsScore,sizeof(p.ins)); memcpy(p.match,MatchScore,sizeof(p.match));
    return p;
}
const Model &syncModel(Workspace &ws)
{
    const Model cur=getModel();
    if (!ws.model.ptr || !ws.hasHostModel || memcmp(&ws.hostModel,&cur,sizeof(Model))!=0) {
        ws.model.upload(&cur,1);
        ws.hostModel=cur;
        ws.hasHostModel=true;
        ws.seqCache.clear();
    }
    return ws.hostModel;
}
bool cudaGuardedPolicy()
{
    return optset_super5 && g_Alpha==ALPHA_Amino && !optset_hmmin &&
        (!optset_perturb || opt_perturb==0);
}
void makeEdges(const ResidueSpan &s,const Model &p,Edge *out)
{
    float fi=p.si+p.ins[s.data[0]], fj=p.sj+p.ins[s.data[0]];
    out[0].fI=fi;out[0].fJ=fj;
    for (unsigned i=1;i<s.len;++i) {
        volatile float di=p.ii+p.ins[s.data[i]], dj=p.jj+p.ins[s.data[i]];
        fi=di+fi; fj=dj+fj;out[i].fI=fi;out[i].fJ=fj;
    }
    Edge &last=out[s.len-1]; last.bM=p.sm;last.bI=p.si;last.bJ=p.sj;
    for (int i=int(s.len)-2;i>=0;--i) {
        const float e=p.ins[s.data[i+1]];
        const float bi=out[i+1].bI+e,bj=out[i+1].bJ+e;
        out[i].bM=LOG_ADD(p.mi+bi,p.mj+bj);out[i].bI=p.ii+bi;out[i].bJ=p.jj+bj;
    }
}
bool fitsFastDiagonal(int nx,int ny)
{
    if (nx<=0 || ny<=0 || nx>1024 || ny>=1024) return false;
    const int shorter=min(nx,ny), longer=max(nx,ny);
    if (longer>256 && shorter<32) return false;
    return true;
}
bool fitsRolling(int nx,int ny)
{
    if (nx<=0 || ny<=0 || nx>8192 || ny>8191) return false;
    if (uint64_t(nx)*uint64_t(ny)>16ULL*1024*1024) return false;
    return true;
}
bool fitsKernel(int nx,int ny)
{
    return fitsFastDiagonal(nx,ny) || fitsRolling(nx,ny);
}
bool usesCpuDiagonal(int nx,int ny)
{
    if (nx<=256 && ny<=256) return true;
    return nx>=32 && ny>=32 && nx<=1024 && ny<=1024;
}
unsigned rollingScratchFloats(int nx,int ny,bool band)
{
    const unsigned base=8u*unsigned(ny+1)+unsigned(nx);
    return band ? base+10u*unsigned(nx+ny+1) : base;
}
void assignSparse(MySparseMx &out,const Job &j,const Result &r,const unsigned *offsets,const Entry *entries)
{
    static_assert(sizeof(Entry)==8 && offsetof(Entry,col)==4,"sparse entry layout");
    out.AllocLX(j.nx);out.AllocVec(r.nnz);
    out.m_LX=j.nx;out.m_LY=j.ny;out.m_VecSize=r.nnz;
    memcpy(out.m_Offsets,offsets,(j.nx+1)*sizeof(unsigned));
    if (r.nnz) memcpy(out.m_ValueVec,entries,r.nnz*sizeof(Entry));
}
void materializeRetainedToHost(MPCFlat &m,RetainedPosteriors &ret)
{
    if (!ret.hostSkipped || ret.model!=&m) return;
    auto &ws=workspace();
    for (const auto &chunk : ret.chunks) {
        if (chunk->sources.empty()) continue;
        unsigned maxRowEnd=0,maxEntEnd=0;
        for (const auto &s : chunk->sources) {
            const auto ends=m.GetPair(s.pair);
            const unsigned lx=m.GetSeqLength(ends.first);
            const unsigned cnt=m.GetSparsePost(s.pair).m_VecSize;
            maxRowEnd=max(maxRowEnd,s.rows+lx+1u);
            maxEntEnd=max(maxEntEnd,s.entries+cnt);
        }
        ws.hRows.reserve(max<size_t>(1,maxRowEnd));
        ws.hEntries.reserve(max<size_t>(1,maxEntEnd));
        chunk->rows.download(ws.hRows.ptr,maxRowEnd);
        if (maxEntEnd) chunk->entries.download(ws.hEntries.ptr,maxEntEnd);
        for (const auto &s : chunk->sources) {
            const auto ends=m.GetPair(s.pair);
            auto &out=m.GetSparsePost(s.pair);
            const int nx=int(m.GetSeqLength(ends.first));
            const int ny=int(m.GetSeqLength(ends.second));
            Job j{0,0,nx,ny,0,s.rows,0,false,0};
            Result r{0.f,s.entries,out.m_VecSize,0,0,0};
            assignSparse(out,j,r,ws.hRows.ptr+s.rows,out.m_VecSize?ws.hEntries.ptr+s.entries:nullptr);
            out.m_X=m.GetBytePtr(ends.first);out.m_Y=m.GetBytePtr(ends.second);
        }
    }
    ret.hostSkipped=false;
}
void verifyPair(const ResidueSpan &x,const ResidueSpan &y,const Result &r,
    const unsigned *offsets,const Entry *entries,const char *path,bool allowBand,bool needSparse)
{
    vector<float> work((size_t(x.len)+1+FWD_INSERT_FLOATS_PER_COLUMN)*(y.len+1));
    CalcCudaReferencePost(x.data,x.len,y.data,y.len,work.data(),!path && allowBand);
    vector<float> dp(2*(y.len+1));
    if (path) {
        vector<char> tb((x.len+1)*(y.len+1));string reference;
        const float score=CalcAlnFlat(work.data(),x.len,y.len,dp.data(),tb.data(),reference);
        if (score!=r.score || reference.size()!=r.pathLength ||
            !std::equal(reference.rbegin(),reference.rend(),path))
            Die("CUDA verify: EA score or traceback for %ux%u",x.len,y.len);
        return;
    }
    const float score=CalcAlnScoreFlat(work.data(),x.len,y.len,dp.data());
    if (!needSparse) {
        if (score!=r.score) Die("CUDA verify: score-only EA %.9g vs %.9g for %ux%u",r.score,score,x.len,y.len);
        return;
    }
    MySparseMx expected;
    expected.FromPost(work.data(),x.len,y.len);
    if (r.nnz!=expected.m_VecSize || memcmp(offsets,expected.m_Offsets,(x.len+1)*4))
        Die("CUDA verify: sparse layout %ux%u, GPU nnz=%u CPU nnz=%u",x.len,y.len,r.nnz,expected.m_VecSize);
    for (unsigned k=0;k<r.nnz;++k)
        if (entries[k].col!=expected.GetCol_Offset(k) || entries[k].p!=expected.GetProb_Offset(k))
            Die("CUDA verify: entry %u in %ux%u, GPU=(%u,%.9g) CPU=(%u,%.9g)",k,x.len,y.len,
                entries[k].col,entries[k].p,expected.GetCol_Offset(k),expected.GetProb_Offset(k));
    if (score!=r.score) Die("CUDA verify: EA %.9g vs %.9g for %ux%u",r.score,score,x.len,y.len);
}
const SeqTableCache *ensureSeqTableCache(Workspace &ws,const vector<const Sequence *> &input)
{
    if (input.size()<64) return nullptr;
    auto &sc=ws.seqCache;
    try {
        if (contextWarmup().valid()) check(contextWarmup().get());
        ws.initExp();
        const Model &p=syncModel(ws);
        if (sc.dataPtr==input.data() && sc.count==input.size() &&
            sc.firstSeq==input.front() && sc.lastSeq==input.back() &&
            sc.seq.ptr && sc.edges.ptr)
            return &sc;
        size_t total=0;
        vector<int> offs(input.size());
        for (size_t i=0;i<input.size();++i) {
            const unsigned len=input[i]->GetLength();
            if (!len || total+len>size_t(INT_MAX)) return nullptr;
            offs[i]=int(total);
            total+=len;
        }
        vector<byte> lettersHost(total);
        vector<Edge> edgesHost(total);
        const int nSeq=int(input.size());
        const int nThreads=int(max(1u,GetRequestedThreadCount()));
#pragma omp parallel for num_threads(nThreads) schedule(static) if(nSeq>=64 && nThreads>1 && !omp_in_parallel())
        for (int i=0;i<nSeq;++i) {
            const byte *ptr=input[i]->GetBytePtr();
            const unsigned len=input[i]->GetLength();
            memcpy(lettersHost.data()+offs[i],ptr,len);
            makeEdges({ptr,len},p,edgesHost.data()+offs[i]);
        }
        sc.seq.upload(lettersHost.data(),total);
        sc.edges.upload(edgesHost.data(),total);
        sc.dataPtr=input.data();
        sc.count=input.size();
        sc.firstSeq=input.front();
        sc.lastSeq=input.back();
        sc.offsets.swap(offs);
        sc.totalLetters=total;
        return &sc;
    } catch (const std::exception &) {
        sc.clear();
        return nullptr;
    }
}

template<class Store>
void run(const vector<ResidueSpan> &seqs,const vector<IdPair> &pairs,vector<byte> &done,
    bool allowBand,bool needPath,bool needSparse,RetainedPosteriors *keep,Store store,
    unsigned minWorkPairs=8,const SeqTableCache *preloaded=nullptr,
    const vector<const Sequence *> *preloadedInput=nullptr)
{
    if (!CudaDeviceEligible()) return;
    const bool guarded=!needPath && allowBand;
    auto spanAt=[&](unsigned id) -> ResidueSpan {
        if (preloaded) {
            const Sequence *s=(*preloadedInput)[id];
            return {s->GetBytePtr(),s->GetLength()};
        }
        return seqs[id];
    };
    vector<int> offsets(preloaded?0:seqs.size(),-1);
    vector<Prepared> work;
    work.reserve(pairs.size());
    size_t letters=0;
    uint64_t workCells=0;
    for (unsigned k=0;k<pairs.size();++k) {
        const IdPair ids=pairs[k];
        const unsigned nx=spanAt(ids.a).len,ny=spanAt(ids.b).len;
        const bool fastDiag=fitsFastDiagonal(int(nx),int(ny));
        if (!fastDiag && !fitsRolling(int(nx),int(ny))) continue;
        int offA=0,offB=0;
        if (preloaded) {
            offA=preloaded->offsets[ids.a];
            offB=preloaded->offsets[ids.b];
        } else {
            for (unsigned i:{ids.a,ids.b}) {
                if (offsets[i]>=0) continue;
                if (letters+seqs[i].len>INT_MAX) return;
                offsets[i]=int(letters);letters+=seqs[i].len;
            }
            offA=offsets[ids.a];
            offB=offsets[ids.b];
        }
        const bool cpuDiag=usesCpuDiagonal(int(nx),int(ny));
        const bool band=guarded && cpuDiag && min(nx,ny)>=160 && 5*min(nx,ny)>=3*max(nx,ny);
        work.push_back({k,{offA,offB,int(nx),int(ny),0,0,0,band,0},!fastDiag});
        workCells+=uint64_t(nx+1u)*(ny+1u);
    }
    auto &stats=needPath?centerStats:(needSparse?postStats:scoreStats);
    stats.candidates+=pairs.size();
    if (work.size()<minWorkPairs) return;
    if (!CudaForceGpuKernels()) {
        const unsigned effThreads=min(32u,max(1u,GetRequestedThreadCount()));
        const uint64_t minCells=uint64_t((keep && keep->model!=nullptr)?2048u:4096u)*effThreads;
        if (workCells<minCells) return;
    }
    const bool trace=getenv("MUSCLE_CUDA_TIMING")!=nullptr;
    const double start=clockSeconds();
    double kernel=0,transfer=0,install=0;
    std::stable_sort(work.begin(),work.end(),[](const Prepared &a,const Prepared &b){
        if (a.rolling!=b.rolling) return !a.rolling;
        if (a.job.band!=b.job.band) return !a.job.band;
        return a.job.ny/32<b.job.ny/32;
    });
    try {
        Workspace &ws=workspace();
        if (contextWarmup().valid()) check(contextWarmup().get());
        ws.initExp();
        const Model &p=syncModel(ws);
        if (!preloaded) {
            vector<byte> lettersHost(letters);vector<Edge> edges(letters);
            const int nSeqs=int(seqs.size());
            const int nThreads=int(max(1u,GetRequestedThreadCount()));
#pragma omp parallel for num_threads(nThreads) schedule(static) if(nSeqs>=64 && nThreads>1 && !omp_in_parallel())
            for (int i=0;i<nSeqs;++i) if (offsets[i]>=0) {
                memcpy(lettersHost.data()+offsets[i],seqs[i].data,seqs[i].len);
                makeEdges(seqs[i],p,edges.data()+offsets[i]);
            }
            ws.seq.upload(lettersHost.data(),letters);ws.edges.upload(edges.data(),letters);
        }
        const byte *dSeq=preloaded?preloaded->seq.ptr:ws.seq.ptr;
        const Edge *dEdges=preloaded?preloaded->edges.ptr:ws.edges.ptr;
        done.assign(pairs.size(),0);
        const bool verify=getenv("MUSCLE_CUDA_VERIFY")!=nullptr;
        bool skipHostSparse=needSparse && !verify && keep && keep->model!=nullptr && keep->skipHostDownload;
        if (skipHostSparse) keep->hostSkipped=true;

        unsigned maxCells=256u*1024*1024;
        if (work.size()>=4096) {
            size_t freeBytes=0,totalBytes=0;
            if (cudaMemGetInfo(&freeBytes,&totalBytes)==cudaSuccess) {
                const size_t availCells=(freeBytes/3)/sizeof(float);
                maxCells=unsigned(min<size_t>(1024ULL*1024*1024,max<size_t>(128ULL*1024*1024,availCells)));
            }
        }
        const unsigned maxBoundaryFloats=256u*1024*1024;
        size_t begin=0;
        unsigned attempts=0,retries=0;
        while (begin<work.size()) {
            vector<Job> jobs;
            unsigned cells=0, rows=0, boundary=0,pathBytes=0;int maxX=0,maxY=0;
            const bool band=work[begin].job.band;
            const bool rolling=work[begin].rolling;
            while (begin+jobs.size()<work.size()) {
                const Prepared &cand=work[begin+jobs.size()];
                if (cand.rolling!=rolling || cand.job.band!=band) break;
                Job j=cand.job;
                const uint64_t n=uint64_t(tiles(j.nx))*tiles(j.ny)*Tile*Tile;
                const uint64_t bNeed=rolling ? rollingScratchFloats(j.nx,j.ny,band)
                    : (band ? uint64_t(10*(j.nx+j.ny+1)) : 0ULL);
                if (!jobs.empty() && (uint64_t(cells)+n>maxCells ||
                    uint64_t(boundary)+bNeed>maxBoundaryFloats || jobs.size()==8192))
                    break;
                j.cells=cells;j.rows=needSparse?rows:0;
                j.boundary=boundary;
                j.pathOffset=pathBytes;
                if (needPath) pathBytes+=j.nx+j.ny;
                boundary+=unsigned(bNeed);
                jobs.push_back(j);cells+=unsigned(n);
                if (needSparse) rows+=j.nx+1;
                maxX=max(maxX,j.nx);maxY=max(maxY,j.ny);
            }
            const unsigned count=unsigned(jobs.size()),zero=0;
            ws.jobs.upload(jobs.data(),count);ws.results.reserve(count);
            ws.matrix.reserve(cells);ws.boundary.reserve(max(1u,boundary));
            if (needSparse) {ws.rows.reserve(rows);ws.used.upload(&zero,1);}
            if (needPath) ws.paths.reserve(max(1u,pathBytes));
            DeviceBatch b{ws.model.ptr,dSeq,dEdges,ws.expTable.ptr,ws.jobs.ptr,
                ws.matrix.ptr,needSparse?ws.rows.ptr:nullptr,needSparse?ws.used.ptr:nullptr,
                ws.results.ptr,nullptr,ws.boundary.ptr,needPath?ws.paths.ptr:nullptr};
            const double before=trace?clockSeconds():0;
            if (rolling)
                launchRollingPosterior(b,count,maxY,band,needPath,needSparse);
            else
                launchPosterior(b,count,32*((maxY+32)/32),maxX,band,needPath,needSparse);
            check(cudaGetLastError());

            unsigned nnz=0;
            ws.hResults.reserve(count);
            if (!needSparse) ws.results.download(ws.hResults.ptr,count);
            else ws.used.download(&nnz,1);
            const double after=trace?clockSeconds():0;

            if (needPath) {
                ws.hPaths.reserve(max(1u,pathBytes));
                if (pathBytes) ws.paths.download(ws.hPaths.ptr,pathBytes);
            } else if (needSparse) {
                ws.entries.reserve(max(1u,nnz));b.entries=ws.entries.ptr;
                if (nnz) {launchPack(b,count);check(cudaGetLastError());}
                ws.results.download(ws.hResults.ptr,count);
                if (skipHostSparse && keep->nnz+nnz>keep->edgeLimit) {
                    materializeRetainedToHost(*const_cast<MPCFlat *>(keep->model),*keep);
                    keep->clear();
                    skipHostSparse=false;
                }
                for (unsigned k=0;skipHostSparse && k<count;++k) {
                    if (ws.hResults.ptr[k].retry) {
                        materializeRetainedToHost(*const_cast<MPCFlat *>(keep->model),*keep);
                        keep->clear();
                        skipHostSparse=false;
                    }
                }
                if (!skipHostSparse) {
                    ws.hRows.reserve(max(1u,rows));
                    ws.hEntries.reserve(max(1u,nnz));
                    ws.rows.download(ws.hRows.ptr,rows);
                    if (nnz) ws.entries.download(ws.hEntries.ptr,nnz);
                }
            }
            const double copied=trace?clockSeconds():0;
            const Result *res=ws.hResults.ptr;
            for (unsigned k=0;k<count;++k) {
                if (band) {++attempts;retries+=res[k].bandRetry;}
                if (res[k].retry) continue;
                const unsigned index=work[begin+k].index;
                const char *path=needPath?ws.hPaths.ptr+jobs[k].pathOffset:nullptr;
                const unsigned *off=(needSparse && !skipHostSparse)?ws.hRows.ptr+jobs[k].rows:nullptr;
                const Entry *ent=(needSparse && !skipHostSparse && res[k].nnz)?ws.hEntries.ptr+res[k].start:nullptr;
                if (verify) verifyPair(spanAt(pairs[index].a),spanAt(pairs[index].b),res[k],
                    off,ent,path,allowBand,needSparse);
                store(index,jobs[k],res[k],off,ent,path);
                done[index]=1;
            }
            if (needSparse && keep && keep->model) {
                if (keep->nnz+nnz>keep->edgeLimit) {
                    if (keep->hostSkipped)
                        materializeRetainedToHost(*const_cast<MPCFlat *>(keep->model),*keep);
                    keep->clear();
                    skipHostSparse=false;
                } else {
                    std::unique_ptr<SavedCsr> saved(new SavedCsr);
                    for (unsigned k=0;k<count;++k)
                        saved->sources.push_back({work[begin+k].index,jobs[k].rows,res[k].start});
                    swap(saved->entries.ptr,ws.entries.ptr);swap(saved->entries.capacity,ws.entries.capacity);
                    swap(saved->rows.ptr,ws.rows.ptr);swap(saved->rows.capacity,ws.rows.capacity);
                    keep->chunks.push_back(std::move(saved));keep->nnz+=nnz;keep->pairs+=count;
                }
            }
            begin+=count;
            if (trace) {kernel+=after-before;transfer+=copied-after;install+=clockSeconds()-copied;}
        }
        const unsigned nDone=unsigned(std::count(done.begin(),done.end(),1));
        if (trace) fprintf(stderr,"CUDA bands attempts=%u retries=%u\n",attempts,retries);
        if (trace) fprintf(stderr,"CUDA stages pairs=%u total=%.4f hmm_ea=%.4f pack_copy=%.4f install=%.4f\n",nDone,clockSeconds()-start,kernel,transfer,install);
        stats.attempts+=attempts;stats.retries+=retries;
    } catch (const std::runtime_error &e) {
        Log("CUDA posterior fallback: %s\n",e.what());
        if (keep && keep->hostSkipped && keep->model)
            materializeRetainedToHost(*const_cast<MPCFlat *>(keep->model),*keep);
        if (keep) keep->clear();
    } catch (const std::bad_alloc &) {
        Log("CUDA posterior fallback: host allocation failed\n");
        if (keep && keep->hostSkipped && keep->model)
            materializeRetainedToHost(*const_cast<MPCFlat *>(keep->model),*keep);
        if (keep) keep->clear();
    }
    stats.gpu+=std::count(done.begin(),done.end(),byte(1));
}
ResidueSpan globalSeq(const string &label) {
    return {GetGlobalByteSeqByLabel(label),GetSeqLengthByGlobalLabel(label)};
}
}
static void startCudaContext()
{
    if (!opt(gpu) || contextWarmup().valid()) return;
    const int devId=g_CudaDeviceId;
    try {
        contextWarmup()=std::async(std::launch::async,[devId]{
            int devCount=0;
            const auto cntStatus=cudaGetDeviceCount(&devCount);
            if (cntStatus!=cudaSuccess) return cntStatus;
            if (devId<0 || devId>=devCount) return cudaErrorInvalidDevice;
            g_CudaDeviceValidated.store(true,std::memory_order_relaxed);
            const auto status=cudaSetDevice(devId);
            if (status!=cudaSuccess) return status;
            g_CudaContextStarted.store(true,std::memory_order_relaxed);
            try { workspace().initExp(); }
            catch (const std::exception &) {return cudaErrorMemoryAllocation;}
            return cudaSuccess;
        }).share();
    } catch (const std::system_error &) {
    }
}
bool CudaForceGpuKernels()
{
    static const int cached=[]{
        return (getenv("MUSCLE_CUDA_VERIFY")!=nullptr ||
            getenv("MUSCLE_CUDA_VERIFY_CONS")!=nullptr ||
            getenv("MUSCLE_CUDA_FORCE_CLUST")!=nullptr ||
            getenv("MUSCLE_CUDA_FORCE_BUILDPOST")!=nullptr)?1:0;
    }();
    return cached!=0;
}
int GetCudaDeviceId()
{
    return g_CudaDeviceId;
}
void SetCudaDeviceId(int deviceId)
{
    g_CudaDeviceId=deviceId;
    g_CudaDeviceValidated.store(false,std::memory_order_relaxed);
}
void NoteCudaContextActive()
{
    g_CudaContextStarted.store(true,std::memory_order_relaxed);
}
bool CudaContextActive()
{
    return g_CudaContextStarted.load(std::memory_order_relaxed);
}
void ConfigureCudaWorkload(const MultiSequence &sequences)
{
    if (!opt(gpu) || (!optset_align && !optset_super5)) {
        g_CudaDeviceEligible=false;
        return;
    }
    if (optset_gpu_device) {
        int devCount=0;
        const auto st=cudaGetDeviceCount(&devCount);
        if (st!=cudaSuccess)
            Die("CUDA device query failed: %s",cudaGetErrorString(st));
        if (g_CudaDeviceId<0 || g_CudaDeviceId>=devCount)
            Die("Invalid -gpu_device %d (available CUDA devices: %d)",g_CudaDeviceId,devCount);
        g_CudaDeviceValidated.store(true,std::memory_order_relaxed);
    }
    const unsigned n=sequences.GetSeqCount();
    if (n<2) {
        g_CudaDeviceEligible=false;
        return;
    }
    if (CudaForceGpuKernels()) {
        g_CudaDeviceEligible=true;
        startCudaContext();
        return;
    }
    uint64_t totalLetters=0;
    unsigned maxLen=0;
    for (unsigned i=0;i<n;++i) {
        const unsigned len=sequences.GetSeqLength(i);
        totalLetters+=len;
        if (len>maxLen) maxLen=len;
    }
    const uint64_t avgLen=totalLetters/n;
    const unsigned effThreads=min(32u,max(1u,GetRequestedThreadCount()));
    uint64_t repMult=1ULL;
    if (optset_replicates && opt_replicates>0) repMult=opt_replicates;
    else if (optset_stratified) repMult=16ULL;
    else if (optset_diversified) repMult=100ULL;
    else if (optset_perm && opt_perm=="all") repMult=4ULL;

    const uint64_t cellUnit=(avgLen+1ULL)*(avgLen+1ULL);
    bool eligible=false;
    if (optset_super5) {
        const uint64_t estCells=32ULL*uint64_t(n)*cellUnit*repMult;
        eligible=(n>=32u) && (estCells>=100000000ULL*effThreads || maxLen>=200u);
    } else {
        const uint64_t pairs=(uint64_t(n)*(n-1ULL))/2ULL;
        const uint64_t estCells=pairs*cellUnit*repMult;
        eligible=(n>=12u && estCells>=4500000ULL*effThreads) || (n>=8u && maxLen>=512u);
    }
    g_CudaDeviceEligible=eligible;
    if (eligible)
        startCudaContext();
}
bool CudaProfileEnabled()
{
    return opt(gpu) && !omp_in_parallel() && (optset_align || optset_super5) &&
        (g_Alpha==ALPHA_Amino || g_Alpha==ALPHA_Nucleo) && !Mega::m_Loaded;
}
bool CudaDeviceEligible()
{
    return CudaProfileEnabled() && g_CudaDeviceEligible;
}
void CudaReleaseSeqCache()
{
    workspace().seqCache.clear();
}
void ReportCudaPairs()
{
    if (!opt(gpu)) return;
    if (contextWarmup().valid()) contextWarmup().wait();
    CudaReleaseBuildPost(nullptr);
    workspace().releaseAll();
    consWorkspace().clear();
    clearPProgWorkspace();
    CudaReleaseTransAln();
    CudaUSorterReleaseAll();
    if (buildPostCandidates)
        Log("CUDA profile buildpost: %zu/%zu joins on GPU\n",buildPostCalls,buildPostCandidates);
    if (scoreStats.candidates)
        Log("CUDA score batch: %zu/%zu pairs on GPU\n",scoreStats.gpu,scoreStats.candidates);
    Log("CUDA posterior batch: %zu/%zu pairs on GPU\n"
        "CUDA center trials: %zu/%zu; band attempts=%zu, full retries=%zu\n"
        "CUDA direct consistency iterations: %u\nCUDA transfer bytes: H2D %zu D2H %zu\n",postStats.gpu,postStats.candidates,
        centerStats.gpu,centerStats.candidates,postStats.attempts,postStats.retries,directPasses,bytesToDevice,bytesToHost);
}
static bool shouldKeepConsistencyInVram(const MPCFlat &m)
{
    const unsigned n=m.GetSeqCount();
    if (n<=192) return false;
    if (CudaForceGpuKernels()) return true;
    unsigned longest=0;
    size_t residues=0;
    for (unsigned i=0;i<n;++i) {
        const unsigned len=m.GetSeqLength(i);
        longest=max(longest,len);
        residues+=len;
    }
    const size_t avgLen=residues/n;
    return avgLen>=132u || longest>=230u || residues>=90000u;
}
static size_t consistencyTileCells(size_t residues, unsigned longest, bool indexed)
{
    const size_t usual = 128u * 1024 * 1024;
    return indexed ? max(usual, residues * longest) : usual;
}
static size_t consistencyEdgeLimit(MPCFlat &m)
{
    const unsigned n=m.GetSeqCount();
    if (m.m_ConsistencyIterCount!=2 || n<48) return 0;
    if (n<=192) {
        for (unsigned i=0;i<n;++i) {
            const unsigned length=m.GetSeqLength(i);
            if (!length || length>1024) return 0;
        }
        return 32000000;
    }
    if (n>1024 || GetRequestedThreadCount()<2) return 0;
    size_t residues=0;
    unsigned longest=0;
    for (unsigned i=0;i<n;++i) {
        const unsigned length=m.GetSeqLength(i);
        if (!length || length>1024) return 0;
        residues+=length;
        longest=max(longest,length);
    }
    size_t freeBytes,totalBytes;
    if (cudaMemGetInfo(&freeBytes,&totalBytes)!=cudaSuccess) return 0;
    const size_t lookup=consistencyTileCells(residues,longest,true)*sizeof(float);
    const size_t fixed=(size_t(1)<<29)+lookup+(residues*n+1)*sizeof(unsigned);
    const size_t budget=freeBytes-freeBytes/4;
    const size_t perEdge=sizeof(Link)+2*sizeof(Neighbor)+2*sizeof(Term)+2*sizeof(float);
    return budget>fixed ? min((budget-fixed)/perEdge,size_t(INT_MAX/2)) : 0;
}
void CudaMpcPosteriors(MPCFlat &m,vector<byte> &done)
{
    retained.clear();
    CudaReleaseBuildPost(&m);
    if (!CudaDeviceEligible() || m.m_Pairs.size()<16) return;
    vector<ResidueSpan> seqs;vector<IdPair> pairs;
    seqs.reserve(m.GetSeqCount());pairs.reserve(m.m_Pairs.size());
    for (unsigned i=0;i<m.GetSeqCount();++i) seqs.push_back(globalSeq(m.GetLabel(i)));
    for (auto p:m.m_Pairs) pairs.push_back({p.first,p.second});
    retained.edgeLimit=consistencyEdgeLimit(m);
    if (retained.edgeLimit && CudaDeviceEligible()) {
        retained.model=&m;
        retained.skipHostDownload=shouldKeepConsistencyInVram(m);
    }
    run(seqs,pairs,done,cudaGuardedPolicy(),false,true,&retained,[&](unsigned index,const Job &j,const Result &r,const unsigned *rows,const Entry *entries,const char *) {
        const auto p=pairs[index];
        auto &out=m.GetSparsePost(index);
        if (rows) assignSparse(out,j,r,rows,entries);
        else {out.m_LX=j.nx;out.m_LY=j.ny;out.m_VecSize=r.nnz;}
        out.m_X=m.GetBytePtr(p.a);out.m_Y=m.GetBytePtr(p.b);
        m.m_DistMx[p.a][p.b]=m.m_DistMx[p.b][p.a]=r.score/min(j.nx,j.ny);
    }, 16u);
    if (done.size()!=pairs.size() || find(done.begin(),done.end(),0)!=done.end()) {
        if (retained.hostSkipped) materializeRetainedToHost(m,retained);
        retained.clear();
    }
}
void CudaProfilePosteriors(const MultiSequence &a,const MultiSequence &b,
    const vector<unsigned> &rows,const vector<unsigned> &cols,
    vector<MySparseMx *> &posts, vector<float> &scores, vector<byte> &done)
{
    if (!CudaDeviceEligible() || rows.size()<16) return;
    vector<ResidueSpan> seqs;vector<IdPair> pairs;
    for (unsigned i=0;i<a.GetSeqCount();++i) seqs.push_back(globalSeq(a.GetLabelStr(i)));
    const unsigned split=unsigned(seqs.size());
    for (unsigned j=0;j<b.GetSeqCount();++j) seqs.push_back(globalSeq(b.GetLabelStr(j)));
    for (unsigned i=0;i<rows.size();++i) pairs.push_back({rows[i],split+cols[i]});
    scores.assign(rows.size(),0);
    run(seqs,pairs,done,cudaGuardedPolicy(),false,true,nullptr,[&](unsigned index,const Job &j,const Result &r,const unsigned *offsets,const Entry *entries,const char *) {
        std::unique_ptr<MySparseMx> out(new MySparseMx);
        assignSparse(*out,j,r,offsets,entries);
        scores[index]=r.score/min(j.nx,j.ny);posts[index]=out.release();
    }, 16u);
}
void CudaCentroidTrials(const vector<const Sequence *> &input,
    const vector<pair<unsigned,unsigned>> &ranked,vector<byte> &done,
    vector<float> &scores,vector<string> &paths)
{
    if (!CudaDeviceEligible() || ranked.size()<8) return;
    if (!CudaForceGpuKernels()) {
        const unsigned effThreads=min(32u,max(1u,GetRequestedThreadCount()));
        const uint64_t minCells=4096ULL*effThreads;
        uint64_t batchCells=0;
        for (const auto &p : ranked) {
            batchCells+=uint64_t(input[p.first]->GetLength()+1u)*(input[p.second]->GetLength()+1u);
            if (batchCells>=minCells) break;
        }
        if (batchCells<minCells) return;
    }
    auto storeFn=[&](unsigned idx,const Job &j,const Result &r,const unsigned *,const Entry *,const char *rev) {
        scores[idx]=r.score/min(j.nx,j.ny);
        paths[idx].assign(rev,rev+r.pathLength);
        std::reverse(paths[idx].begin(),paths[idx].end());
    };
    if (const SeqTableCache *cached=ensureSeqTableCache(workspace(),input)) {
        vector<ResidueSpan> dummy;
        vector<IdPair> pairs(ranked.size());
        for (size_t i=0;i<ranked.size();++i) pairs[i]={ranked[i].first,ranked[i].second};
        scores.resize(pairs.size());paths.resize(pairs.size());
        run(dummy,pairs,done,false,true,false,nullptr,storeFn,8u,cached,&input);
        return;
    }
    vector<ResidueSpan> seqs;vector<IdPair> pairs;
    unordered_map<unsigned,unsigned> index;
    auto compact=[&](unsigned id) {
        auto p=index.emplace(id,unsigned(seqs.size()));
        if (p.second) seqs.push_back({input[id]->GetBytePtr(),input[id]->GetLength()});
        return p.first->second;
    };
    for (const auto &p:ranked) pairs.push_back({compact(p.first),compact(p.second)});
    scores.resize(pairs.size());paths.resize(pairs.size());
    run(seqs,pairs,done,false,true,false,nullptr,storeFn,8u);
}
void CudaScorePairs(const vector<const Sequence *> &input,
    const vector<pair<unsigned,unsigned>> &inPairs,vector<byte> &done,
    vector<float> &scores)
{
    if (!CudaDeviceEligible() || inPairs.size()<8) return;
    if (!CudaForceGpuKernels()) {
        const unsigned effThreads=min(32u,max(1u,GetRequestedThreadCount()));
        const uint64_t minCells=4096ULL*effThreads;
        uint64_t batchCells=0;
        for (const auto &p : inPairs) {
            batchCells+=uint64_t(input[p.first]->GetLength()+1u)*(input[p.second]->GetLength()+1u);
            if (batchCells>=minCells) break;
        }
        if (batchCells<minCells) return;
    }
    auto storeFn=[&](unsigned idx,const Job &j,const Result &r,const unsigned *,const Entry *,const char *) {
        scores[idx]=r.score/min(j.nx,j.ny);
    };
    if (const SeqTableCache *cached=ensureSeqTableCache(workspace(),input)) {
        vector<ResidueSpan> dummy;
        vector<IdPair> pairs(inPairs.size());
        for (size_t i=0;i<inPairs.size();++i) pairs[i]={inPairs[i].first,inPairs[i].second};
        scores.assign(pairs.size(),0.f);
        run(dummy,pairs,done,false,false,false,nullptr,storeFn,8u,cached,&input);
        return;
    }
    vector<ResidueSpan> seqs;vector<IdPair> pairs;
    unordered_map<unsigned,unsigned> index;
    auto compact=[&](unsigned id) {
        auto p=index.emplace(id,unsigned(seqs.size()));
        if (p.second) seqs.push_back({input[id]->GetBytePtr(),input[id]->GetLength()});
        return p.first->second;
    };
    for (const auto &p:inPairs) pairs.push_back({compact(p.first),compact(p.second)});
    scores.assign(pairs.size(),0.f);
    run(seqs,pairs,done,false,false,false,nullptr,storeFn,8u);
}

#include "large_consistency.inc"
#include "large_buildpost.inc"
#include "cuda_pprog.inc"
#include "cuda_small_clusters.inc"

static bool cudaBlockedConsistency(MPCFlat &m);
static void publishIteration(MPCFlat &m,const vector<float> &values,unsigned iter,bool blocked)
{
    size_t k=0;
    for (unsigned p=0;p<m.m_Pairs.size();++p) {
        auto &src=m.GetSparsePost(p);
        auto &dst=iter?src:m.GetUpdatedSparsePost(p);
        const unsigned entries=src.m_Offsets[src.m_LX];
        if (!iter) {
            if (blocked) ReserveSparseRows(dst,max(src.m_LX,src.m_LY));
            else dst.AllocLX(src.m_LX);
            dst.AllocVec(entries);dst.m_LX=src.m_LX;dst.m_LY=src.m_LY;
            dst.m_X=src.m_X;dst.m_Y=src.m_Y;
            memcpy(dst.m_Offsets,src.m_Offsets,(src.m_LX+1)*sizeof(unsigned));
            if (entries) memcpy(dst.m_ValueVec,src.m_ValueVec,entries*sizeof(Entry));
        }
        for (unsigned j=0;j<entries;++j) dst.SetProb_Offset(j,values[k++]);
    }
}
bool CudaDirectConsistency(MPCFlat &m)
{
    if (!CudaDeviceEligible()) {
        if (retained.hostSkipped && retained.model==&m) materializeRetainedToHost(m,retained);
        return false;
    }
    const unsigned n=m.GetSeqCount(), iterations=m.m_ConsistencyIterCount;
    if (iterations!=2) {
        if (retained.hostSkipped && retained.model==&m) materializeRetainedToHost(m,retained);
        return false;
    }
    if (contextWarmup().valid() && contextWarmup().get()!=cudaSuccess) {
        if (retained.hostSkipped && retained.model==&m) materializeRetainedToHost(m,retained);
        return false;
    }
    CudaReleaseBuildPost(&m);
    if (n>1024 && optset_align) {consWorkspace().clear();return CudaLargeConsistency(m);}
    if (n>=48) return cudaBlockedConsistency(m);
    if (n<12 && !contextWarmup().valid()) return false;
    vector<unsigned> starts(n+1);
    size_t count=0;
    for (unsigned i=0;i<n;++i) {
        const size_t next=size_t(starts[i])+m.GetSeqLength(i);
        if (next>10000) return false;
        starts[i+1]=unsigned(next);
    }
    for (unsigned k=0;k<m.m_Pairs.size();++k) count+=m.GetSparsePost(k).m_VecSize;
    if (!count || count>2*1024*1024) return false;
    const bool verify=getenv("MUSCLE_CUDA_VERIFY") || getenv("MUSCLE_CUDA_VERIFY_CONS");
    unsigned checked=0;
    try {
        const unsigned residues=starts[n], nnz=unsigned(count);
        vector<Link> links(nnz);
        vector<float> prob(nnz);
        vector<unsigned> offsets(residues+1,0);
        unsigned e=0;
        for (unsigned p=0;p<m.m_Pairs.size();++p) {
            const auto pair=m.GetPair(p);
            const auto &xy=m.GetSparsePost(p);
            for (unsigned i=0;i<xy.m_LX;++i) {
                const unsigned x=starts[pair.first]+i;
                for (unsigned j=xy.m_Offsets[i];j<xy.m_Offsets[i+1];++j) {
                    const unsigned y=starts[pair.second]+xy.GetCol_Offset(j);
                    links[e]={x,y};prob[e++]=xy.GetProb_Offset(j);
                    ++offsets[x+1];++offsets[y+1];
                }
            }
        }
        for (unsigned i=0;i<residues;++i) offsets[i+1]+=offsets[i];
        vector<unsigned> cursor=offsets;
        vector<Neighbor> neighbors(2*nnz);
        for (unsigned k=0;k<nnz;++k) {
            const Link l=links[k];
            neighbors[cursor[l.x]++]={l.y,k};neighbors[cursor[l.y]++]={l.x,k};
        }
        auto &ws=workspace();ws.matrix.reserve(size_t(residues)*residues);
        check(cudaMemset(ws.matrix.ptr,0,size_t(residues)*residues*sizeof(float)));
        auto &cw=consWorkspace();
        auto &dl=cw.links;auto &dn=cw.neighbors;
        auto &dr=cw.ds;auto &a=cw.a;auto &b=cw.b;
        dl.upload(links.data(),nnz);dn.upload(neighbors.data(),neighbors.size());
        dr.upload(offsets.data(),offsets.size());a.upload(prob.data(),nnz);b.reserve(nnz);
        for (unsigned iter=0;iter<iterations;++iter) {
            const unsigned pairs=unsigned(m.m_Pairs.size());
            if (!verify) ProgressStep(0,pairs,"Consistency (%u/%u)",iter+1,iterations);
            DeviceBuffer<float> &src=iter%2?b:a, &dst=iter%2?a:b;
            runDirectIteration(dl.ptr,dn.ptr,dr.ptr,src.ptr,dst.ptr,ws.matrix.ptr,residues,nnz,1.f/n);
            check(cudaGetLastError());
            if (!verify) {
                check(cudaDeviceSynchronize());
                ProgressStep(pairs-1,pairs,"Consistency (%u/%u)",iter+1,iterations);
            }
            if (!verify && iter==0 && iterations==2) {
                continue;
            }
            dst.download(prob.data(),nnz);
            if (verify) {
                m.ConsIter(iter);++checked;
                unsigned k=0;
                for (unsigned p=0;p<m.m_Pairs.size();++p) {
                    const auto &xy=m.GetSparsePost(p);
                    for (unsigned j=0;j<xy.m_Offsets[xy.m_LX];++j,++k)
                        if (xy.GetProb_Offset(j)!=prob[k]) Die("CUDA consistency: iter %u pair %u entry %u %.9g vs CPU %.9g",
                            iter,p,j,prob[k],xy.GetProb_Offset(j));
                }
            } else if (iter==1 && iterations==2) {
                size_t cur=0;
                for (unsigned p=0;p<m.m_Pairs.size();++p) {
                    auto &act=m.GetSparsePost(p);
                    auto &sp=m.GetUpdatedSparsePost(p);
                    sp.AllocLX(act.m_LX);
                    sp.AllocVec(act.m_VecSize);
                    for (unsigned j=0;j<act.m_VecSize;++j) act.SetProb_Offset(j,prob[cur++]);
                }
            } else publishIteration(m,prob,iter,false);
        }
        directPasses+=iterations;
        return true;
    } catch (const std::exception &e) {
        if (checked) Die("CUDA consistency verification interrupted: %s",e.what());
        Log("CUDA consistency fallback: %s\n",e.what());return false;
    }
}

template<class Visit>
static void visitRetainedCsr(const MPCFlat &m, const vector<unsigned> &start,
    const vector<unsigned> &edgeBase, Visit visit)
{
    auto &descriptors=consWorkspace().descriptors;
    vector<CsrPair> pairs;
    for (const auto &chunk : retained.chunks) {
        pairs.clear();
        for (const auto &v : chunk->sources) {
            const auto p=m.GetPair(v.pair);
            pairs.push_back({start[p.first],start[p.second],m.GetSeqLength(p.first),
                v.rows,v.entries,edgeBase[v.pair],m.GetSeqLength(p.second)});
        }
        descriptors.upload(pairs.data(),pairs.size());
        visit(descriptors.ptr,unsigned(pairs.size()),chunk->rows.ptr,chunk->entries.ptr);
    }
}

static void downloadIndexedPass(MPCFlat &m, const DeviceBuffer<float> &src,
    const vector<unsigned> &edgeBase, vector<float> &tile, unsigned iter, bool verify)
{
    const unsigned pairs=unsigned(m.m_Pairs.size());
    for (unsigned first=0;first<pairs;) {
        unsigned end=first+1;
        while (end<pairs && edgeBase[end+1]-edgeBase[first]<=tile.size()) ++end;
        const size_t count=edgeBase[end]-edgeBase[first];
        asserta(count<=tile.size());
        if (count) {
            check(cudaMemcpy(tile.data(),src.ptr+edgeBase[first],count*sizeof(float),cudaMemcpyDeviceToHost));
            bytesToHost+=count*sizeof(float);
        }
        for (unsigned p=first;p<end;++p) {
            const auto &active=m.GetSparsePost(p);
            const unsigned entries=edgeBase[p+1]-edgeBase[p];
            const float *values=tile.data()+(edgeBase[p]-edgeBase[first]);
            if (verify) {
                for (unsigned j=0;j<entries;++j) {
                    const float expected=active.GetProb_Offset(j);
                    if (memcmp(&expected,values+j,sizeof(float)))
                        Die("CUDA indexed consistency: iter %u pair %u entry %u: %.9g vs CPU %.9g",
                            iter,p,j,values[j],expected);
                }
                continue;
            }
            auto &dst=m.GetUpdatedSparsePost(p);
            ReserveSparseRows(dst,max(active.m_LX,active.m_LY));
            dst.AllocVec(entries);
            dst.m_LX=active.m_LX;dst.m_LY=active.m_LY;dst.m_X=active.m_X;dst.m_Y=active.m_Y;
            memcpy(dst.m_Offsets,active.m_Offsets,(active.m_LX+1)*sizeof(unsigned));
            for (unsigned j=0;j<entries;++j) {
                dst.SetCol_Offset(j,active.GetCol_Offset(j));
                dst.SetProb_Offset(j,values[j]);
            }
        }
        first=end;
    }
    if (!verify) swap(m.m_ptrSparsePosts,m.m_ptrUpdatedSparsePosts);
}

static bool cudaBlockedConsistency(MPCFlat &m)
{
    struct Release {
        MPCFlat &model;
        ~Release() {
            if (retained.hostSkipped && retained.model==&model)
                materializeRetainedToHost(model,retained);
            retained.clear();
        }
    } release{m};

    const unsigned n=m.GetSeqCount();
    if (retained.model!=&m || retained.pairs!=m.m_Pairs.size()) return false;
    CudaBridgeSchedule plan[2];
    if (!BuildCudaBridgeSchedule(m,0,plan[0]) || !BuildCudaBridgeSchedule(m,1,plan[1])) return false;
    vector<unsigned> start(n+1), firstEdge(n+1);
    for (unsigned x=0;x<n;++x) start[x+1]=start[x]+m.GetSeqLength(x);
    const unsigned residues=start[n];
    size_t count=0;
    vector<unsigned> edgeBase(m.m_Pairs.size()+1);
    for (unsigned k=0;k<m.m_Pairs.size();++k) {
        const auto pair=m.GetPair(k);
        const auto &mx=m.GetSparsePost(k);
        const unsigned cnt=mx.m_Offsets ? mx.m_Offsets[mx.m_LX] : mx.m_VecSize;
        edgeBase[k]=unsigned(count);count+=cnt;
        if (count>retained.edgeLimit) return false;
        firstEdge[pair.first+1]=unsigned(count);
    }
    if (!count || count!=retained.nnz) return false;
    firstEdge[n]=edgeBase.back()=unsigned(count);
    const unsigned nnz=unsigned(count);
    const bool indexed=n>192;
    const bool verify=getenv("MUSCLE_CUDA_VERIFY") || getenv("MUSCLE_CUDA_VERIFY_CONS");
    if (verify && retained.hostSkipped)
        materializeRetainedToHost(m,retained);

    unsigned checked=0,committed=0;
    try {
        unsigned longest=0;
        for (unsigned x=0;x<n;++x) longest=max(longest,m.GetSeqLength(x));
        const unsigned tileRows=unsigned(consistencyTileCells(residues,longest,indexed)/residues);
        if (longest>tileRows) return false;
        vector<unsigned> owners(residues);
        for (unsigned x=0;x<n;++x) fill(owners.begin()+start[x],owners.begin()+start[x+1],x);
        auto &cw=consWorkspace();
        auto &links=cw.links;auto &neighbors=cw.neighbors;
        auto &terms=cw.terms;auto &a=cw.a;auto &b=cw.b;
        auto &ds=cw.ds;auto &owner=cw.owner;auto &weight=cw.weight;
        auto &mate=cw.mate;auto &active=cw.active;auto &bounds=cw.bounds;
        auto &blocked=cw.blocked;
        auto &dense=workspace().matrix;
        dense.reserve(size_t(min(tileRows,residues))*residues);
        a.reserve(nnz);links.reserve(nnz);neighbors.reserve(2*nnz);
        ds.reserve(residues+1);owner.upload(owners.data(),owners.size());
        Graph g{links.ptr,neighbors.ptr,nullptr,ds.ptr,owner.ptr,nullptr,nullptr,nullptr,nullptr,
            nullptr,dense.ptr,residues,n,0};
        auto &termStarts=cw.termStarts;
        unsigned termCapacity=2*nnz;
        if (indexed) {
            auto &offsets=cw.offsets;
            const size_t cells=size_t(residues)*n+1;
            offsets.reserve(cells);
            check(cudaMemset(offsets.ptr,0,cells*sizeof(unsigned)));
            visitRetainedCsr(m,start,edgeBase,[&](const CsrPair *d,unsigned size,
                const unsigned *rows,const Entry *entries) {
                countCsrRows(g,d,size,rows,entries,offsets.ptr);
            });
            prefixCsrRows(offsets.ptr,ds.ptr,n,residues);
            termCapacity=0;
            for (unsigned iter=0;iter<2;++iter) {
                const auto &ids=plan[iter].active;
                active.upload(ids.data(),ids.size());
                termStarts[iter].reserve(residues+1);
                const unsigned used=activeTermStarts(offsets.ptr,termStarts[iter].ptr,n,
                    residues,active.ptr,unsigned(ids.size()));
                bytesToHost+=sizeof(used);
                termCapacity=max(termCapacity,used);
            }
            visitRetainedCsr(m,start,edgeBase,[&](const CsrPair *d,unsigned size,
                const unsigned *rows,const Entry *entries) {
                scatterCsrRows(g,d,size,rows,entries,offsets.ptr,a.ptr);
            });
        } else {
            auto &keys=cw.keys;auto &ids=cw.ids;
            keys.reserve(2*nnz);ids.reserve(2*nnz);
            visitRetainedCsr(m,start,edgeBase,[&](const CsrPair *d,unsigned size,
                const unsigned *rows,const Entry *entries) {
                indexCsr(g,d,size,rows,entries,a.ptr,keys.ptr,ids.ptr);
                check(cudaGetLastError());
            });
            cw.sortKeysOut.reserve(2*nnz);cw.sortIdsOut.reserve(2*nnz);
            const size_t tempBytes=sortNeighborsTempBytes(nnz,residues);
            cw.sortScratch.reserve(max<size_t>(1,tempBytes));
            sortNeighbors(g,nnz,keys.ptr,ids.ptr,cw.sortKeysOut.ptr,cw.sortIdsOut.ptr,
                cw.sortScratch.ptr,cw.sortScratch.capacity,ds.ptr);
        }

        // For n > 192 (`indexed`) with sufficiently wide profiles or large residue totals,
        // keep `retained` alive through both passes so `CachedBuildPost` is populated D2D.
        bool keepInVram = indexed && !verify && CudaDeviceEligible() && shouldKeepConsistencyInVram(m);
        if (keepInVram) {
            size_t freeB=0,totalB=0;
            const size_t needMore=size_t(nnz)*sizeof(float)+size_t(termCapacity)*sizeof(Term)+(512ULL<<20);
            if (cudaMemGetInfo(&freeB,&totalB)!=cudaSuccess || freeB<needMore) {
                if (retained.hostSkipped) materializeRetainedToHost(m,retained);
                retained.clear();
                keepInVram=false;
            }
        } else {
            if (retained.hostSkipped) materializeRetainedToHost(m,retained);
            retained.clear();
        }

        b.reserve(nnz);terms.reserve(termCapacity);g.terms=terms.ptr;
        vector<float> download(keepInVram ? 0 : (indexed?min(nnz,2u*1024*1024):nnz));
        for (unsigned iter=0;iter<2;++iter) {
            const unsigned pairs=unsigned(m.m_Pairs.size());
            if (!verify) ProgressStep(0,pairs,"Consistency (%u/%u)",iter+1,2u);
            auto &ps=plan[iter];auto &src=iter?b:a;auto &dst=iter?a:b;
            weight.upload(ps.weight.data(),n);mate.upload(ps.mate.data(),n);
            active.upload(ps.active.data(),ps.active.size());blocked.upload(ps.blocked.data(),ps.blocked.size());
            g.weight=weight.ptr;g.mate=mate.ptr;g.active=active.ptr;g.blocked=blocked.ptr;
            g.activeCount=unsigned(ps.active.size());bounds.reserve(residues*((g.activeCount+23)/24+1));
            g.bounds=bounds.ptr;
            groupTerms(g,src.ptr,indexed?termStarts[iter].ptr:nullptr);check(cudaGetLastError());
            for (unsigned lo=0;lo+1<n;) {
                unsigned hi=lo+1;
                while (hi+1<n && start[hi+1]-start[lo]<=tileRows) ++hi;
                const unsigned rows=start[hi]-start[lo],edges=firstEdge[hi]-firstEdge[lo];
                if (edges) {
                    check(cudaMemset(dense.ptr,0,size_t(rows)*residues*sizeof(float)));
                    updateTile(g,src.ptr,dst.ptr,start[lo],rows,firstEdge[lo],edges);check(cudaGetLastError());
                }
                lo=hi;
            }
            check(cudaDeviceSynchronize());
            if (!verify) ProgressStep(pairs-1,pairs,"Consistency (%u/%u)",iter+1,2u);

            if (keepInVram) {
                if (iter==0) {
                    ++committed;
                    continue;
                }
                // Pass 2 complete in `dst`: populate `CachedBuildPost` directly in VRAM!
                if (populateBuildPostFromRetainedDevice(m,retained,dst.ptr,edgeBase,!retained.hostSkipped)) {
                    bool weightsOne=true;
                    for (float w : m.m_Weights) if (w!=1.0f) weightsOne=false;
                    const bool prep=(m.m_RefineIterCount>=8 && n>=32 && GetRequestedThreadCount()>=2 &&
                        weightsOne && nnz>=500000);
                    CudaNotePreparedRowPosts(&m,prep);
                    retained.hostSkipped=false;
                    retained.clear();
                    ++committed;
                    continue;
                }
                // Fallback if D2D cache allocation failed: materialize retained CSR + download Pass 2.
                if (retained.hostSkipped) materializeRetainedToHost(m,retained);
                retained.clear();
                download.resize(indexed?min(nnz,2u*1024*1024):nnz);
            }

            if (!verify && !indexed && iter==0) {
                ++committed;
                continue;
            }
            if (verify) {m.ConsIter(iter);++checked;}
            if (indexed) {
                downloadIndexedPass(m,dst,edgeBase,download,iter,verify);
                ++committed;
                continue;
            }
            dst.download(download.data(),nnz);
            if (!verify) {
                if (iter==1) {
                    // iter==0 host swap was skipped; write Pass 2 directly into active bank + reserve Spare.
                    size_t cur=0;
                    for (unsigned p=0;p<m.m_Pairs.size();++p) {
                        auto &act=m.GetSparsePost(p);
                        auto &sp=m.GetUpdatedSparsePost(p);
                        ReserveSparseRows(sp,max(act.m_LX,act.m_LY));
                        sp.AllocVec(act.m_VecSize);
                        for (unsigned j=0;j<act.m_VecSize;++j) act.SetProb_Offset(j,download[cur++]);
                    }
                } else {
                    publishIteration(m,download,iter,true);
                }
                ++committed;
                continue;
            }
            unsigned edge=0;
            for (unsigned k=0;k<m.m_Pairs.size();++k) {
                auto &xy=m.GetSparsePost(k);
                for (unsigned j=0;j<xy.m_Offsets[xy.m_LX];++j,++edge) {
                    const float value=download[edge];
                    if (xy.GetProb_Offset(j)!=value) {
                        const auto p=m.GetPair(k);
                        Die("CUDA blocked consistency: iter %u pair %u,%u route %u entry %u %.9g vs CPU %.9g",
                            iter,p.first,p.second,unsigned(ps.blocked[p.first*n+p.second]),j,value,xy.GetProb_Offset(j));
                    }
                }
            }
        }
        Log("CUDA %s consistency: %u sequences, %u entries, 2 iterations\n",indexed?"indexed":"blocked",n,nnz);
        return true;
    } catch (const std::exception &e) {
        if (checked) Die("CUDA consistency check interrupted: %s",e.what());
        if (retained.hostSkipped) materializeRetainedToHost(m,retained);
        retained.clear();
        Log("CUDA blocked consistency fallback after %u passes: %s\n",committed,e.what());
        if (!committed) return false;
        for (unsigned iter=committed;iter<2;++iter) m.ConsIter(iter);
        return true;
    }
}

static void clearPProgWorkspace()
{
    pprogWorkspace().clear();
}
