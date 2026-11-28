#pragma once
namespace gpu_pairs {
struct Link {unsigned x,y;};
struct BatchLink {
    unsigned denseRowOffset;
    unsigned denseSymOffset;
    unsigned lx;
    unsigned ly;
    unsigned globalY;
    float invN;
};
struct Neighbor {unsigned residue,edge;};
struct Entry;
struct CsrPair {unsigned x,y,nx,row,entries,first,ny;};
struct Term {unsigned residue;float probability;};
struct Graph {
    Link *links;
    Neighbor *neighbors;
    Term *terms;
    const unsigned *offsets,*owner,*weight,*mate,*active;
    const unsigned char *blocked;
    unsigned *bounds;
    float *dense;
    unsigned residues,n,activeCount;
};
void indexCsr(Graph,const CsrPair *,unsigned count,const unsigned *rows,const Entry *,
    float *prob,unsigned *keys,unsigned *ids);
std::size_t sortNeighborsTempBytes(unsigned edges,unsigned residues);
void sortNeighbors(Graph,unsigned edges,unsigned *keys,unsigned *ids,
    unsigned *keysOut,unsigned *idsOut,void *scratch,std::size_t scratchBytes,unsigned *offsets);
void countCsrRows(Graph, const CsrPair *, unsigned count, const unsigned *rows,
    const Entry *, unsigned *offsets);
void prefixCsrRows(unsigned *offsets, unsigned *rowStarts, unsigned n, unsigned residues);
unsigned activeTermStarts(const unsigned *offsets, unsigned *starts, unsigned n,
    unsigned residues, const unsigned *active, unsigned activeCount);
void scatterCsrRows(Graph, const CsrPair *, unsigned count, const unsigned *rows,
    const Entry *, const unsigned *offsets, float *prob);
void groupTerms(Graph,const float *,const unsigned *termStarts);
void updateTile(Graph,const float *,float *,unsigned row0,unsigned rows,unsigned edge0,unsigned edges);
void runDirectIteration(const Link *links,const Neighbor *neighbors,const unsigned *offsets,
    const float *prob,float *updated,float *dense,unsigned residues,unsigned edges,float invN);
void runBatchedDirectIteration(const BatchLink *links,const Neighbor *neighbors,
    const unsigned *offsets,const float *prob,float *updated,float *dense,unsigned edges);
}
