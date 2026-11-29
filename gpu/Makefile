# One Linux executable for the default CPU path and opt-in single-device CUDA.
GPU_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ROOT_DIR := $(abspath $(GPU_DIR)/..)
SRC_DIR := $(ROOT_DIR)/src
CUDA_HOME ?= /usr/local/cuda
CUDA_ARCH ?= 80
GIT ?= git
ifeq ($(origin BUILD),undefined)
BUILD := $(ROOT_DIR)/obj/muscle
TARGET ?= $(ROOT_DIR)/bin/muscle
endif
OBJ := $(abspath $(BUILD))
HOST := $(OBJ)/host
CLI := $(OBJ)/cli
DEVICE := $(OBJ)/gpu
INTEGRATION := $(OBJ)/integration
TARGET ?= $(OBJ)/muscle
PROJECT_SOURCES := $(shell sed -n 's/.*<ClCompile Include="\([^"]*\.cpp\)".*/\1/p' "$(SRC_DIR)/muscle.vcxproj")
ifeq ($(strip $(PROJECT_SOURCES)),)
$(error No host sources found in $(SRC_DIR)/muscle.vcxproj)
endif
HOST_OBJECTS := $(addprefix $(HOST)/,$(PROJECT_SOURCES:.cpp=.o))
CLI_OBJECTS := $(addprefix $(CLI)/,dispatch.o on_demand.o)
GPU_OBJECTS := $(addprefix $(DEVICE)/,cuda_pairs.o cuda_posteriors.o cuda_consistency.o cuda_consistency_index.o large_consistency.o large_buildpost.o cuda_usorter.o cuda_clustering.o cuda_pprog.o cuda_transaln.o)
PATCHED := $(addprefix $(HOST)/,mpcflat.o getpostpairsalignedflat.o uclust.o buildpostflat.o usorter.o eacluster.o eadistmx.o alnmsasflat.o pprog2.o alnalnsflat.o transaln.o super5.o refineflat.o super4.o derep.o upgma5.o align.o)
CXXFLAGS += -std=c++14 -O3 -g -ffast-math -march=native -DNDEBUG -fopenmp
CPPFLAGS += -I$(SRC_DIR) -I$(GPU_DIR)
NVFLAGS := -O3 -lineinfo -std=c++14 -I$(SRC_DIR) -I$(GPU_DIR) -diag-suppress 186,815 -gencode arch=compute_$(CUDA_ARCH),code=sm_$(CUDA_ARCH) -gencode arch=compute_$(CUDA_ARCH),code=compute_$(CUDA_ARCH)

.PHONY: all FORCE
.DELETE_ON_ERROR:
all: $(TARGET)

$(TARGET): $(HOST_OBJECTS) $(CLI_OBJECTS) $(GPU_OBJECTS) $(GPU_DIR)/on_demand.ld
	@mkdir -p "$(dir $@)"
	$(CXX) $(CXXFLAGS) $(HOST_OBJECTS) $(CLI_OBJECTS) $(GPU_OBJECTS) -Wl,-T,$(GPU_DIR)/on_demand.ld -L$(CUDA_HOME)/lib64 -L$(CUDA_HOME)/lib -lcudart_static -ldl -lrt -pthread -o $@

$(OBJ) $(HOST) $(CLI) $(DEVICE) $(INTEGRATION):
	mkdir -p "$@"

FORCE:
$(OBJ)/gitver.txt: FORCE | $(OBJ)
	@printf '"%s"\n' "$(shell $(GIT) -C "$(ROOT_DIR)" rev-parse --short HEAD 2>/dev/null)" > "$@.tmp"
	@if cmp -s "$@.tmp" "$@"; then rm -f "$@.tmp"; else mv -f "$@.tmp" "$@"; fi

# Only these three private copies need hooks inside a CPU loop. A changed
# hunk fails the GPU build without writing to the source checkout.
$(INTEGRATION)/%.cpp: $(SRC_DIR)/%.cpp $(GPU_DIR)/integration/%.patch | $(INTEGRATION)
	sed 's/\r$$//' "$<" > "$@.tmp"
	sed 's/\r$$//' "$(word 2,$^)" > "$@.patch.tmp"
	if patch --batch --forward --fuzz=0 --no-backup-if-mismatch --reject-file=- "$@.tmp" "$@.patch.tmp"; then rm -f "$@.patch.tmp" && mv -f "$@.tmp" "$@"; else rm -f "$@.tmp" "$@.patch.tmp"; exit 1; fi

$(INTEGRATION)/myutils.cpp: $(SRC_DIR)/myutils.cpp | $(INTEGRATION)
	cp "$<" "$@"
$(INTEGRATION)/myopts.h: $(GPU_DIR)/integration/myopts.h | $(INTEGRATION)
	cp "$<" "$@"

# Reuse the stock option parser with its extra option list in the build tree.
$(HOST)/myutils.o: private CPPFLAGS := -I$(OBJ) -I$(ROOT_DIR) $(CPPFLAGS)
$(HOST)/myutils.o: $(INTEGRATION)/myutils.cpp $(INTEGRATION)/myopts.h $(OBJ)/gitver.txt | $(HOST)
	$(COMPILE.cpp) -MMD -MP "$<" -o "$@"

$(HOST)/main.o: private CPPFLAGS += -DMyCmdLine=ParseBackendOptions -DCheckUsedOpts=FinishBackendOptions
$(HOST)/align.o $(HOST)/super5.o: private CPPFLAGS += -DLoadInput=LoadBackendInput
$(HOST)/main.o $(HOST)/align.o $(HOST)/super5.o: $(GPU_DIR)/Makefile
$(PATCHED): $(HOST)/%.o: $(INTEGRATION)/%.cpp | $(HOST)
	$(COMPILE.cpp) -MMD -MP "$<" -o "$@"
$(HOST)/calcpost.o: $(GPU_DIR)/reference_post.cpp | $(HOST)
	$(COMPILE.cpp) -MMD -MP "$<" -o "$@"
$(HOST)/consflat.o: $(GPU_DIR)/bridge_schedule.cpp | $(HOST)
	$(COMPILE.cpp) -MMD -MP "$<" -o "$@"
$(HOST)/%.o: $(SRC_DIR)/%.cpp | $(HOST)
	$(COMPILE.cpp) -MMD -MP "$<" -o "$@"

$(CLI)/%.o: $(GPU_DIR)/%.cpp | $(CLI)
	$(COMPILE.cpp) -MMD -MP "$<" -o "$@"

# Initializers from every object in this directory are opt-in via on_demand.ld.
$(DEVICE)/cuda_pairs.o: private CPPFLAGS += -I$(CUDA_HOME)/include
$(DEVICE)/%.o: $(GPU_DIR)/%.cpp | $(DEVICE)
	$(COMPILE.cpp) -MMD -MP "$<" -o "$@"
$(DEVICE)/%.o: $(GPU_DIR)/%.cu | $(DEVICE)
	$(CUDA_HOME)/bin/nvcc $(NVFLAGS) -MMD -MP -c "$<" -o "$@"

-include $(HOST_OBJECTS:.o=.d) $(CLI_OBJECTS:.o=.d) $(GPU_OBJECTS:.o=.d)
