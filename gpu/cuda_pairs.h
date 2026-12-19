#pragma once
#include <cstdlib>

#ifndef MUSCLE_CUDA_ENV_FLAG_DEFINED
#define MUSCLE_CUDA_ENV_FLAG_DEFINED
inline bool CudaEnvFlag(const char *name)
{
    const char *v = std::getenv(name);
    return v && *v && !(v[0] == '0' && v[1] == '\0');
}
#endif

class MPCFlat;
class MultiSequence;
class MySparseMx;

bool CudaResidentWorker();
bool CudaProfileEnabled();
bool CudaDeviceEligible();
bool CudaBatchDeviceEligible();
bool CudaContextActive();
bool CudaForceGpuKernels();
int GetCudaDeviceId();
void SetCudaDeviceId(int deviceId);
void NoteCudaContextActive();
bool ConfigureCudaBackend(int deviceId, bool explicitDevice);
void ReportCudaPairs();

void CalcCudaReferencePost(const byte *x, unsigned lx, const byte *y, unsigned ly,
    float *work, bool guarded);
bool CudaDirectConsistency(MPCFlat &model);
bool CudaBuildPost(MPCFlat &model, const MultiSequence &msa1, const MultiSequence &msa2, float *post);
void CudaEnsureHostSparsePosts(MPCFlat &model);
bool CudaResidentRefinementPosts(MPCFlat &model, bool &prepared);
void CudaReleaseBuildPost(const MPCFlat *model);

struct CudaBridgeSchedule {
    vector<unsigned> weight, mate, active;
    vector<byte> blocked;
};
bool BuildCudaBridgeSchedule(MPCFlat &model, unsigned iter, CudaBridgeSchedule &out);

void CudaMpcPosteriors(MPCFlat &model, vector<unsigned char> &done, bool showStartProgress = false);
void CudaProfilePosteriors(const MultiSequence &a, const MultiSequence &b,
    const vector<unsigned> &rows, const vector<unsigned> &cols,
    vector<MySparseMx *> &posts, vector<float> &scores, vector<unsigned char> &done,
    const char *progressDesc = nullptr);

// Published on the parent thread for the lifetime of a parallel cluster pass.
struct CudaSharedInputScope {
    explicit CudaSharedInputScope(bool enable);
    ~CudaSharedInputScope();
    CudaSharedInputScope(const CudaSharedInputScope &) = delete;
    CudaSharedInputScope &operator=(const CudaSharedInputScope &) = delete;
private:
    bool owner = false;
};
