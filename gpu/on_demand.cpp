#include <cstdlib>

using Initializer = void (*)();
extern "C" {
extern Initializer muscle_cuda_init_begin[], muscle_cuda_init_end[];
extern Initializer muscle_cuda_fini_begin[], muscle_cuda_fini_end[];
}

static void FinishCudaRuntime()
{
    for (auto entry = muscle_cuda_fini_end; entry != muscle_cuda_fini_begin; )
        (*--entry)();
}

bool ActivateCudaRuntime()
{
    // Called once on the main thread after a -gpu input passes dispatch.
    // Destructors registered by the constructors must run before the runtime
    // finalizers, as they would with ordinary ELF startup and shutdown.
    if (std::atexit(FinishCudaRuntime) != 0)
        return false;
    for (auto entry = muscle_cuda_init_begin; entry != muscle_cuda_init_end; ++entry)
        (*entry)();
    return true;
}
