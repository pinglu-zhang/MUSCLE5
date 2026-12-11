#pragma once
#include <cstddef>
namespace gpu_pairs {
constexpr unsigned Bridges = 24;
struct Link {unsigned x,y;};
struct Neighbor {unsigned residue,edge;};
struct Entry;
struct CsrPair {unsigned x,y,nx,row,entries,first,ny;};
struct alignas(8) Term {unsigned residue;float probability;};
struct Graph {
    Link *links;
    Neighbor *neighbors;
    Term *terms;
    const unsigned *offsets,*owner,*weight,*mate,*active;
    const unsigned char *blocked;
    unsigned *bounds;
    float *dense;
    unsigned residues,n,activeCount;
    unsigned panelRows;
    const unsigned *panelStarts;
};
void indexCsr(Graph,const CsrPair *,unsigned count,const unsigned *rows,const Entry *,
    float *prob,unsigned *keys,unsigned *ids);
std::size_t sortNeighborsTempBytes(unsigned edges,unsigned residues);
void sortNeighbors(Graph,unsigned edges,unsigned *keys,unsigned *ids,
    unsigned *keysOut,unsigned *idsOut,void *scratch,std::size_t scratchBytes,unsigned *offsets);
void countCsrRows(Graph, const CsrPair *, unsigned count, const unsigned *rows,
    const Entry *, unsigned *offsets);
std::size_t csrScanBytes(unsigned count);
void prefixCsrRows(unsigned *offsets, unsigned *rowStarts, unsigned n, unsigned residues,
    void *scratch, std::size_t bytes);
unsigned activeTermStarts(const unsigned *offsets, unsigned *starts, unsigned n,
    unsigned residues, const unsigned *active, unsigned activeCount, void *scratch, std::size_t bytes);
void scatterCsrRows(Graph, const CsrPair *, unsigned count, const unsigned *rows,
    const Entry *, const unsigned *offsets, float *prob);
void groupTerms(Graph,const float *,const unsigned *termStarts,const unsigned *bySequence);
void updateTile(Graph,const float *,float *,unsigned row0,unsigned rows,unsigned edge0,unsigned edges,
    const unsigned *bySequence, bool hasBlocked, bool hasPooled, std::size_t l2Budget);
void gatherExactTerms(Graph, const float *p, unsigned neighbors);
void clearConsistencyTile(Graph g, unsigned row0, unsigned rows, bool exact);
void updateExactTile(Graph, const float *p, float *out, unsigned seqLo, unsigned seqHi,
    unsigned row0, unsigned rows, const unsigned *bySequence, std::size_t l2Budget);
void runDirectIteration(const Link *links,const Neighbor *neighbors,const unsigned *offsets,
    const float *prob,float *updated,float *dense,unsigned residues,unsigned edges,float invN);
void runClusterIteration(Graph graph, const float *invSize, const float *prob, float *updated,
    unsigned edges);
void replaceCsrProbabilities(const CsrPair *pairs, unsigned count, const unsigned *rows,
    Entry *entries, const float *prob);
}
