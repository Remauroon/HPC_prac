ARCH ?= sm_35
export OMPI_CXX = g++
HOST_COMP ?= mpicxx

NVCC = nvcc
NVCC_FLAGS = -O3 -arch=$(ARCH) -std=c++11 -ccbin=$(HOST_COMP)
LD_FLAGS = -lstdc++ -lm

TARGET = poisson_mpi_cuda
SRC = main.cu

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(NVCC_FLAGS) $(SRC) -o $(TARGET) $(LD_FLAGS)

clean:
	rm -f $(TARGET) *.o
