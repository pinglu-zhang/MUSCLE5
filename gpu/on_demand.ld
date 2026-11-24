/* nvcc and the static CUDA runtime normally register kernels before main.
   Keep their constructors and finalizers in the binary, outside the arrays
   called by the ELF loader. ActivateCudaRuntime runs them only on request. */
SECTIONS
{
  .muscle_cuda_init :
  {
    HIDDEN(muscle_cuda_init_begin = .);
    KEEP(*/gpu/*.o(.init_array .init_array.*))
    KEEP(*libcudart_static.a:*(.init_array .init_array.*))
    HIDDEN(muscle_cuda_init_end = .);
  }
  .muscle_cuda_fini :
  {
    HIDDEN(muscle_cuda_fini_begin = .);
    KEEP(*/gpu/*.o(.fini_array .fini_array.*))
    KEEP(*libcudart_static.a:*(.fini_array .fini_array.*))
    HIDDEN(muscle_cuda_fini_end = .);
  }
}
INSERT BEFORE .init_array;
