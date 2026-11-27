#include <cuda_runtime_api.h>
#include <algorithm>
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
#include "hmmrolling.h"
#include "cuda_pairs.h"
#include "cuda_pair_types.h"
#include "cuda_consistency.h"
#include "large_consistency.h"
#include "large_buildpost.h"
#include "sparseposttranspose.h"

// The stock CPU option list is separate from the CUDA build's parser.
extern bool opt_gpu, optused_gpu;

#if !defined(__GNUC__) || defined(__clang__) || !defined(__AVX2__) || !defined(__FMA__) || !defined(__FAST_MATH__)
#error "The CUDA protein backend requires the GCC AVX2/FMA fast-math CPU reference build"
#endif

namespace {
using namespace gpu_pairs;
struct Statistics {
    size_t gpu=0,candidates=0,attempts=0,retries=0;
};
Statistics postStats,centerStats;
unsigned directPasses=0;
size_t buildPostCalls=0,buildPostCandidates=0;
size_t bytesToDevice=0,bytesToHost=0;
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
template<class T> struct DeviceBuffer {
    T *ptr=nullptr;
    size_t capacity=0;
    DeviceBuffer()=default;
    DeviceBuffer(const DeviceBuffer &)=delete;
    ~DeviceBuffer() {if (ptr) cudaFree(ptr);}
    void clear() {
        if (ptr) {cudaFree(ptr);ptr=nullptr;capacity=0;}
    }
    void reserve(size_t n) {
        if (n<=capacity) return;
        // Successive batches often differ by only a few rows. Avoid tearing
        // down nearly identical allocations at every batch boundary.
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
    void initExp() {
        if (expTable.ptr) return;
        vector<float> lut(5*ExpScale+1);
        float (*volatile hostExp)(float)=::expf;
        for (unsigned k=0;k<lut.size();++k) lut[k]=hostExp(-float(k)/ExpScale);
        expTable.upload(lut.data(),lut.size());
    }
    void releaseScratch() {
        seq.clear();edges.clear();matrix.clear();boundary.clear();
        rows.clear();used.clear();jobs.clear();results.clear();
        entries.clear();paths.clear();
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
    size_t nnz=0,pairs=0,edgeLimit=0;
    vector<std::unique_ptr<SavedCsr>> chunks;
    void clear() {chunks.clear();model=nullptr;nnz=pairs=edgeLimit=0;}
};
RetainedPosteriors retained;
Workspace &workspace()
{
    static Workspace ws;
    return ws;
}
struct ResidueSpan {const byte *data; unsigned len;};
struct IdPair {unsigned a,b;};
struct Prepared {unsigned index; Job job;};
Model getModel()
{
#include "hmmscores.h"
    Model p{tSM,tSI,tSJ,tMM,tMI,tMJ,tIM,tII,tJM,tJJ,MIN_SPARSE_SCORE,{},{}};
    memcpy(p.ins,InsScore,sizeof(p.ins)); memcpy(p.match,MatchScore,sizeof(p.match));
    return p;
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
bool fitsKernel(int nx,int ny)
{
    if (nx<=0 || ny<=0 || nx>1024 || ny>=1024) return false;
    const int shorter=min(nx,ny), longer=max(nx,ny);
    if (longer>256 && shorter<32) return false; // Different CPU recurrence.
    return true;
}
void verifyPair(const ResidueSpan &x,const ResidueSpan &y,const Result &r,
    const unsigned *offsets,const Entry *entries,const char *path)
{
    vector<float> work((size_t(x.len)+1+FWD_INSERT_FLOATS_PER_COLUMN)*(y.len+1));
    CalcCudaReferencePost(x.data,x.len,y.data,y.len,work.data(),!path && optset_super5);
    vector<float> dp(2*(y.len+1));
    if (path) {
        vector<char> tb((x.len+1)*(y.len+1));string reference;
        const float score=CalcAlnFlat(work.data(),x.len,y.len,dp.data(),tb.data(),reference);
        if (score!=r.score || reference.size()!=r.pathLength ||
            !std::equal(reference.rbegin(),reference.rend(),path))
            Die("CUDA verify: EA score or traceback for %ux%u",x.len,y.len);
        return;
    }
    MySparseMx expected;
    expected.FromPost(work.data(),x.len,y.len);
    const float score=CalcAlnScoreFlat(work.data(),x.len,y.len,dp.data());
    if (r.nnz!=expected.m_VecSize || memcmp(offsets,expected.m_Offsets,(x.len+1)*4))
        Die("CUDA verify: sparse layout %ux%u, GPU nnz=%u CPU nnz=%u",x.len,y.len,r.nnz,expected.m_VecSize);
    for (unsigned k=0;k<r.nnz;++k)
        if (entries[k].col!=expected.GetCol_Offset(k) || entries[k].p!=expected.GetProb_Offset(k))
            Die("CUDA verify: entry %u in %ux%u, GPU=(%u,%.9g) CPU=(%u,%.9g)",k,x.len,y.len,
                entries[k].col,entries[k].p,expected.GetCol_Offset(k),expected.GetProb_Offset(k));
    if (score!=r.score) Die("CUDA verify: EA %.9g vs %.9g for %ux%u",r.score,score,x.len,y.len);
}
template<class Store>
void run(const vector<ResidueSpan> &seqs,const vector<IdPair> &pairs,vector<byte> &done,
    bool needPath,RetainedPosteriors *keep,Store store)
{
    const bool guarded=!needPath && optset_super5;
    vector<int> offsets(seqs.size(),-1);
    vector<Prepared> work;
    size_t letters=0;
    for (unsigned k=0;k<pairs.size();++k) {
        const IdPair ids=pairs[k];
        const unsigned nx=seqs[ids.a].len,ny=seqs[ids.b].len;
        if (!fitsKernel(nx,ny)) continue;
        for (unsigned i:{ids.a,ids.b}) {
            if (offsets[i]>=0) continue;
            if (letters+seqs[i].len>INT_MAX) return;
            offsets[i]=int(letters);letters+=seqs[i].len;
        }
        const bool band=guarded && min(nx,ny)>=160 && 5*min(nx,ny)>=3*max(nx,ny);
        work.push_back({k,{offsets[ids.a],offsets[ids.b],int(nx),int(ny),0,0,0,band,0}});
    }
    auto &stats=needPath?centerStats:postStats;
    stats.candidates+=pairs.size();
    if (work.size()<64) return;
    const bool trace=getenv("MUSCLE_CUDA_TIMING")!=nullptr;
    const double start=clockSeconds();
    double kernel=0,transfer=0,install=0;
    // Group similar column counts so a single block width fits each batch.
    std::stable_sort(work.begin(),work.end(),[](const Prepared &a,const Prepared &b){
        return a.job.ny/32<b.job.ny/32;
    });
    std::stable_partition(work.begin(),work.end(),[](const Prepared &a){return !a.job.band;});
    try {
        Workspace &ws=workspace();
        if (contextWarmup().valid()) check(contextWarmup().get());
        ws.initExp();
        const Model p=getModel();ws.model.upload(&p,1);
        vector<byte> lettersHost(letters);vector<Edge> edges(letters);
        for (unsigned i=0;i<seqs.size();++i) if (offsets[i]>=0) {
            memcpy(lettersHost.data()+offsets[i],seqs[i].data,seqs[i].len);
            makeEdges(seqs[i],p,edges.data()+offsets[i]);
        }
        ws.seq.upload(lettersHost.data(),letters);ws.edges.upload(edges.data(),letters);
        done.assign(pairs.size(),0);
        const bool verify=getenv("MUSCLE_CUDA_VERIFY")!=nullptr;
        const unsigned maxCells=128u*1024*1024; // 512 MiB of reusable dense scratch.
        size_t begin=0;
        unsigned attempts=0,retries=0;
        while (begin<work.size()) {
            vector<Job> jobs;
            unsigned cells=0, rows=0, boundary=0,pathBytes=0;int maxX=0,maxY=0;
            const bool band=work[begin].job.band;
            while (begin+jobs.size()<work.size()) {
                Job j=work[begin+jobs.size()].job;
                const unsigned n=tiles(j.nx)*tiles(j.ny)*Tile*Tile;
                if (cells+n>maxCells || jobs.size()==8192 || j.band!=band) break;
                j.cells=cells;j.rows=rows;
                j.boundary=boundary;
                j.pathOffset=pathBytes;
                if (needPath) pathBytes+=j.nx+j.ny;
                if (band) boundary+=10*(j.nx+j.ny+1);
                jobs.push_back(j);cells+=n;rows+=j.nx+1;
                maxX=max(maxX,j.nx);maxY=max(maxY,j.ny);
            }
            const unsigned count=unsigned(jobs.size()),zero=0;
            ws.jobs.upload(jobs.data(),count);ws.results.reserve(count);
            ws.matrix.reserve(cells);ws.boundary.reserve(boundary);ws.rows.reserve(rows);ws.used.upload(&zero,1);
            ws.paths.reserve(pathBytes);
            DeviceBatch b{ws.model.ptr,ws.seq.ptr,ws.edges.ptr,ws.expTable.ptr,ws.jobs.ptr,
                ws.matrix.ptr,ws.rows.ptr,ws.used.ptr,ws.results.ptr,nullptr,ws.boundary.ptr,ws.paths.ptr};
            const double before=trace?clockSeconds():0;
            launchPosterior(b,count,32*((maxY+32)/32),maxX,band,needPath);
            check(cudaGetLastError());
            unsigned nnz=0;
            vector<Result> res(count);
            if (needPath) ws.results.download(res.data(),count);
            else ws.used.download(&nnz,1);
            const double after=trace?clockSeconds():0;
            vector<unsigned> rowOffsets(needPath?0:rows);vector<Entry> entries(nnz);
            vector<char> paths(pathBytes);
            if (needPath) ws.paths.download(paths.data(),pathBytes);
            else {
                ws.entries.reserve(nnz);b.entries=ws.entries.ptr;
                launchPack(b,count);check(cudaGetLastError());
                ws.results.download(res.data(),count);ws.rows.download(rowOffsets.data(),rows);
                ws.entries.download(entries.data(),entries.size());
            }
            const double copied=trace?clockSeconds():0;
            for (unsigned k=0;k<count;++k) {
                if (band) {++attempts;retries+=res[k].bandRetry;}
                if (res[k].retry) continue;
                const unsigned index=work[begin+k].index;
                const char *path=needPath?paths.data()+jobs[k].pathOffset:nullptr;
                const unsigned *off=needPath?nullptr:rowOffsets.data()+jobs[k].rows;
                const Entry *ent=!needPath && res[k].nnz?entries.data()+res[k].start:nullptr;
                if (verify) verifyPair(seqs[pairs[index].a],seqs[pairs[index].b],res[k],
                    off,ent,path);
                store(index,jobs[k],res[k],off,ent,path);
                done[index]=1;
            }
            if (keep && keep->model) {
                if (keep->nnz+nnz>keep->edgeLimit) keep->clear();
                else {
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
    } catch (const std::bad_alloc &) {
        Log("CUDA posterior fallback: host allocation failed\n");
    }
    stats.gpu+=std::count(done.begin(),done.end(),byte(1));
}
void assignSparse(MySparseMx &out,const Job &j,const Result &r,const unsigned *offsets,const Entry *entries)
{
    static_assert(sizeof(Entry)==8 && offsetof(Entry,col)==4,"sparse entry layout");
    out.AllocLX(j.nx);out.AllocVec(r.nnz);
    out.m_LX=j.nx;out.m_LY=j.ny;out.m_VecSize=r.nnz;
    memcpy(out.m_Offsets,offsets,(j.nx+1)*sizeof(unsigned));
    if (r.nnz) memcpy(out.m_ValueVec,entries,r.nnz*sizeof(Entry));
}
ResidueSpan globalSeq(const string &label) {
    return {GetGlobalByteSeqByLabel(label),GetSeqLengthByGlobalLabel(label)};
}
}
static void startCudaContext()
{
    if (!opt(gpu) || contextWarmup().valid()) return;
    // The CUDA primary context is process-wide. Its startup can overlap
    // deduplication, tree setup and, in Super5, the CPU clustering front end.
    try {
        contextWarmup()=std::async(std::launch::async,[]{
            const auto status=cudaSetDevice(0);
            if (status!=cudaSuccess) return status;
            try { workspace().initExp(); }
            catch (const std::exception &) {return cudaErrorMemoryAllocation;}
            return cudaSuccess;
        }).share();
    } catch (const std::system_error &) {
        // The synchronous first call still initializes CUDA.
    }
}
void WarmCudaPairs(unsigned n)
{
    if (n>=12) startCudaContext();
}
void WarmCudaInput()
{
    if (!opt(gpu) || (!optset_align && !optset_super5)) return;
    const string &path=optset_align?opt_align:opt_super5;
    struct stat s;
    if (stat(path.c_str(),&s)==0 && S_ISREG(s.st_mode) && s.st_size>=32768)
        startCudaContext();
}
bool CudaProfileEnabled()
{
    return opt(gpu) && !omp_in_parallel() && (optset_align || optset_super5) && g_Alpha==ALPHA_Amino && !Mega::m_Loaded && !optset_hmmin &&
        (!optset_perturb || opt_perturb==0) && !opt(stratified) && !opt(diversified) && !optset_replicates;
}
void ReportCudaPairs()
{
    if (!opt(gpu)) return;
    if (contextWarmup().valid()) contextWarmup().wait();
    CudaReleaseBuildPost(nullptr);
    if (buildPostCandidates)
        Log("CUDA profile buildpost: %zu/%zu joins on GPU\n",buildPostCalls,buildPostCandidates);
    Log("CUDA posterior batch: %zu/%zu pairs on GPU\n"
        "CUDA center trials: %zu/%zu; band attempts=%zu, full retries=%zu\n"
        "CUDA direct consistency iterations: %u\nCUDA transfer bytes: H2D %zu D2H %zu\n",postStats.gpu,postStats.candidates,
        centerStats.gpu,centerStats.candidates,postStats.attempts,postStats.retries,directPasses,bytesToDevice,bytesToHost);
}
// The consistency lookup is tiled by whole left sequences. One long
// sequence must fit even when it spans more than the HMM's 512 MiB scratch.
static size_t consistencyTileCells(size_t residues, unsigned longest, bool indexed)
{
    const size_t usual = 128u * 1024 * 1024;
    return indexed ? max(usual, residues * longest) : usual;
}
static size_t consistencyEdgeLimit(MPCFlat &m)
{
    const unsigned n=m.GetSeqCount();
    if (m.m_ConsistencyIterCount!=2 || n<48) return 0;
    if (n<=192) return 32000000;
    if (!optset_align || n>1024 || GetRequestedThreadCount()<2) return 0;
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
    // The count/scatter index is released before allocating weighted terms.
    // Allow for the HMM workspace, row tables and other live device allocations.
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
    if (m.m_Pairs.size()<64) return;
    vector<ResidueSpan> seqs;vector<IdPair> pairs;
    for (unsigned i=0;i<m.GetSeqCount();++i) seqs.push_back(globalSeq(m.GetLabel(i)));
    for (auto p:m.m_Pairs) pairs.push_back({p.first,p.second});
    retained.edgeLimit=consistencyEdgeLimit(m);
    if (retained.edgeLimit) retained.model=&m;
    run(seqs,pairs,done,false,&retained,[&](unsigned index,const Job &j,const Result &r,const unsigned *rows,const Entry *entries,const char *) {
        const auto p=pairs[index];
        auto &out=m.GetSparsePost(index); assignSparse(out,j,r,rows,entries);
        out.m_X=m.GetBytePtr(p.a);out.m_Y=m.GetBytePtr(p.b);
        m.m_DistMx[p.a][p.b]=m.m_DistMx[p.b][p.a]=r.score/min(j.nx,j.ny);
    });
    if (done.size()!=pairs.size() || find(done.begin(),done.end(),0)!=done.end()) retained.clear();
}
void CudaProfilePosteriors(const MultiSequence &a,const MultiSequence &b,
    const vector<unsigned> &rows,const vector<unsigned> &cols,
    vector<MySparseMx *> &posts, vector<float> &scores, vector<byte> &done)
{
    if (rows.size()<64) return;
    vector<ResidueSpan> seqs;vector<IdPair> pairs;
    for (unsigned i=0;i<a.GetSeqCount();++i) seqs.push_back(globalSeq(a.GetLabelStr(i)));
    const unsigned split=unsigned(seqs.size());
    for (unsigned j=0;j<b.GetSeqCount();++j) seqs.push_back(globalSeq(b.GetLabelStr(j)));
    for (unsigned i=0;i<rows.size();++i) pairs.push_back({rows[i],split+cols[i]});
    scores.assign(rows.size(),0);
    run(seqs,pairs,done,false,nullptr,[&](unsigned index,const Job &j,const Result &r,const unsigned *offsets,const Entry *entries,const char *) {
        std::unique_ptr<MySparseMx> out(new MySparseMx);
        assignSparse(*out,j,r,offsets,entries);
        scores[index]=r.score/min(j.nx,j.ny);posts[index]=out.release();
    });
}
void CudaCentroidTrials(const vector<const Sequence *> &input,
    const vector<pair<unsigned,unsigned>> &ranked,vector<byte> &done,
    vector<float> &scores,vector<string> &paths)
{
    if (ranked.size()<64) return;
    vector<ResidueSpan> seqs;vector<IdPair> pairs;
    unordered_map<unsigned,unsigned> index;
    auto compact=[&](unsigned id) {
        auto p=index.emplace(id,unsigned(seqs.size()));
        if (p.second) seqs.push_back({input[id]->GetBytePtr(),input[id]->GetLength()});
        return p.first->second;
    };
    for (const auto &p:ranked) pairs.push_back({compact(p.first),compact(p.second)});
    scores.resize(pairs.size());paths.resize(pairs.size());
    run(seqs,pairs,done,true,nullptr,[&](unsigned idx,const Job &j,const Result &r,const unsigned *,const Entry *,const char *rev) {
        scores[idx]=r.score/min(j.nx,j.ny);
        paths[idx].assign(rev,rev+r.pathLength);
        std::reverse(paths[idx].begin(),paths[idx].end());
    });
}

static bool cudaBlockedConsistency(MPCFlat &m);
static void publishIteration(MPCFlat &m,const vector<float> &values,unsigned iter,bool blocked)
{
    size_t k=0;
    for (unsigned p=0;p<m.m_Pairs.size();++p) {
        auto &src=m.GetSparsePost(p);
        auto &dst=iter?src:m.GetUpdatedSparsePost(p);
        const unsigned entries=src.m_Offsets[src.m_LX];
        if (!iter) {
            // The next refinement stage inspects the inactive matrix's
            // capacity to choose its transpose cache and convergence rule.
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
    const unsigned n=m.GetSeqCount(), iterations=m.m_ConsistencyIterCount;
    // At 48 sequences the CPU may use its eight-way blocked reduction.
    // Larger batches must follow the corresponding bridge schedule.
    if (iterations!=2) return false;
    if (contextWarmup().valid() && contextWarmup().get()!=cudaSuccess) return false;
    CudaReleaseBuildPost(&m);
    if (n>1024 && optset_align) return CudaLargeConsistency(m);
    if (n>=48) return cudaBlockedConsistency(m);
    if (n<12 && !contextWarmup().valid()) return false;
    vector<unsigned> starts(n+1);
    size_t count=0;
    for (unsigned i=0;i<n;++i) {
        const size_t next=size_t(starts[i])+m.GetSeqLength(i);
        if (next>10000) return false; // Bound the dense lookup to 382 MiB.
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
        DeviceBuffer<Link> dl;DeviceBuffer<Neighbor> dn;
        DeviceBuffer<unsigned> dr;DeviceBuffer<float> a,b;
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
    DeviceBuffer<CsrPair> descriptors;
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

// A failed copy can only partially fill an inactive matrix. Switch banks
// after the last tile, just as the CPU does at the end of a consistency pass.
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
    struct Release {~Release(){retained.clear();}} release;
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
        edgeBase[k]=unsigned(count);count+=mx.m_Offsets[mx.m_LX];
        if (count>retained.edgeLimit) return false;
        firstEdge[pair.first+1]=unsigned(count);
    }
    if (!count || count!=retained.nnz) return false;
    firstEdge[n]=edgeBase.back()=unsigned(count);
    const unsigned nnz=unsigned(count);
    const bool indexed=n>192;
    unsigned checked=0,committed=0;
    try {
        unsigned longest=0;
        for (unsigned x=0;x<n;++x) longest=max(longest,m.GetSeqLength(x));
        const unsigned tileRows=unsigned(consistencyTileCells(residues,longest,indexed)/residues);
        if (longest>tileRows) return false;
        vector<unsigned> owners(residues);
        for (unsigned x=0;x<n;++x) fill(owners.begin()+start[x],owners.begin()+start[x+1],x);
        DeviceBuffer<Link> links;DeviceBuffer<Neighbor> neighbors;
        DeviceBuffer<Term> terms;DeviceBuffer<float> a,b;
        DeviceBuffer<unsigned> ds,owner,weight,mate,active,bounds;
        DeviceBuffer<byte> blocked;
        auto &dense=workspace().matrix;
        dense.reserve(size_t(min(tileRows,residues))*residues);
        a.reserve(nnz);links.reserve(nnz);neighbors.reserve(2*nnz);
        ds.reserve(residues+1);owner.upload(owners.data(),owners.size());
        Graph g{links.ptr,neighbors.ptr,nullptr,ds.ptr,owner.ptr,nullptr,nullptr,nullptr,nullptr,
            nullptr,dense.ptr,residues,n,0};
        DeviceBuffer<unsigned> termStarts[2];
        unsigned termCapacity=2*nnz;
        if (indexed) {
            DeviceBuffer<unsigned> offsets;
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
            retained.clear();
        } else {
            DeviceBuffer<unsigned> keys,ids;
            keys.reserve(2*nnz);ids.reserve(2*nnz);
            visitRetainedCsr(m,start,edgeBase,[&](const CsrPair *d,unsigned size,
                const unsigned *rows,const Entry *entries) {
                indexCsr(g,d,size,rows,entries,a.ptr,keys.ptr,ids.ptr);
                check(cudaGetLastError());
            });
            retained.clear();
            sortNeighbors(g,nnz,keys.ptr,ids.ptr,ds.ptr);
        }
        b.reserve(nnz);terms.reserve(termCapacity);g.terms=terms.ptr;
        const bool verify=getenv("MUSCLE_CUDA_VERIFY") || getenv("MUSCLE_CUDA_VERIFY_CONS");
        vector<float> download(indexed?min(nnz,2u*1024*1024):nnz);
        for (unsigned iter=0;iter<2;++iter) {
            const unsigned pairs=unsigned(m.m_Pairs.size());
            if (!verify) ProgressStep(0,pairs,"Consistency (%u/%u)",iter+1,2u);
            auto &ps=plan[iter];auto &src=iter?b:a;auto &dst=iter?a:b;
            weight.upload(ps.weight.data(),n);mate.upload(ps.mate.data(),n);
            active.upload(ps.active.data(),ps.active.size());blocked.upload(ps.blocked.data(),ps.blocked.size());
            g.weight=weight.ptr;g.mate=mate.ptr;g.active=active.ptr;g.blocked=blocked.ptr;
            g.activeCount=unsigned(ps.active.size());bounds.reserve(residues*((g.activeCount+23)/24+1));
            g.bounds=bounds.ptr;
            groupTerms(g,src.ptr,termStarts[iter].ptr);check(cudaGetLastError());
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
            if (verify) {m.ConsIter(iter);++checked;}
            if (indexed) {
                downloadIndexedPass(m,dst,edgeBase,download,iter,verify);
                ++committed;
                continue;
            }
            // Complete the transfer before modifying any active CPU matrix.
            dst.download(download.data(),nnz);
            if (!verify) {publishIteration(m,download,iter,true);continue;}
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
        Log("CUDA blocked consistency fallback after %u passes: %s\n",committed,e.what());
        if (!committed) return false;
        for (unsigned iter=committed;iter<2;++iter) m.ConsIter(iter);
        return true;
    }
}

#include "large_consistency.inc"
#include "large_buildpost.inc"
