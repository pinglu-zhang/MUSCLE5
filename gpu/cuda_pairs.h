#pragma once
class MPCFlat;
class MultiSequence;
class MySparseMx;

bool CudaProfileEnabled();
bool CudaDeviceEligible();
bool CudaContextActive();
bool CudaForceGpuKernels();
int GetCudaDeviceId();
void SetCudaDeviceId(int deviceId);
void NoteCudaContextActive();
bool ConfigureCudaBackend(int deviceId, bool explicitDevice, bool workloadEligible);
void ReportCudaPairs();

void CalcCudaReferencePost(const byte *x, unsigned lx, const byte *y, unsigned ly,
    float *work, bool guarded);
bool CudaDirectConsistency(MPCFlat &model);
bool CudaBuildPost(MPCFlat &model, const MultiSequence &msa1, const MultiSequence &msa2, float *post);
void CudaEnsureHostSparsePosts(MPCFlat &model);
void CudaReleaseBuildPost(const MPCFlat *model);
void CudaReleaseSeqCache();

struct CudaBridgeSchedule {
    vector<unsigned> weight, mate, active;
    vector<byte> blocked;
};
bool BuildCudaBridgeSchedule(MPCFlat &model, unsigned iter, CudaBridgeSchedule &out);

void CudaCentroidTrials(const vector<const Sequence *> &seqs,
    const vector<pair<unsigned, unsigned>> &ranked, vector<byte> &done,
    vector<float> &scores, vector<string> &paths);
void CudaScorePairs(const vector<const Sequence *> &seqs,
    const vector<pair<unsigned, unsigned>> &pairs, vector<byte> &done,
    vector<float> &scores);
void CudaMpcPosteriors(MPCFlat &model, vector<unsigned char> &done, bool showStartProgress = false);
void CudaProfilePosteriors(const MultiSequence &a, const MultiSequence &b,
    const vector<unsigned> &rows, const vector<unsigned> &cols,
    vector<MySparseMx *> &posts, vector<float> &scores, vector<unsigned char> &done,
    const char *progressDesc = nullptr);
