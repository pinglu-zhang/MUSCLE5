#pragma once
namespace gpu_pairs {
struct Link {unsigned x,y;};
struct Neighbor {unsigned residue,edge;};
struct Entry;
struct CsrPair {unsigned x,y,nx,row,entries,first;};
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
void sortNeighbors(Graph,unsigned edges,unsigned *keys,unsigned *ids,unsigned *offsets);
void groupTerms(Graph,const float *);
void updateTile(Graph,const float *,float *,unsigned row0,unsigned rows,unsigned edge0,unsigned edges);
void runDirectIteration(const Link *links,const Neighbor *neighbors,const unsigned *offsets,
    const float *prob,float *updated,float *dense,unsigned residues,unsigned edges,float invN);
}
