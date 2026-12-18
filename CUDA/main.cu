#include <mpi.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <vector>
#include <functional>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            MPI_Abort(MPI_COMM_WORLD, 1); \
        } \
    } while (0)

__device__ inline double atomicAddDouble(double* address, double val)
{
    unsigned long long int* address_ull = (unsigned long long int*) address;
    unsigned long long int old = *address_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(address_ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
    return __longlong_as_double(old);
}

__device__ inline double warpReduceSum(double val) 
{
#if __CUDACC_VER_MAJOR__ >= 9
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
#else
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down(val, offset);
    }
#endif
    return val;
}

struct Point {
    double x;
    double y;
    __host__ __device__ Point(double x_ = 0.0, double y_ = 0.0) : x(x_), y(y_) {}
};

__host__ __device__ inline double f(Point a)
{
    return 1.0;
}

__host__ __device__ inline double phi(Point a)
{
    return sin(a.x + a.y);
}

__host__ __device__ inline bool isDomain(Point a)
{
    return (a.x > 0.0) && (a.y > 0.0) && ((a.y < 3.0 - 2.0 * a.x) || (a.x < 3.0 - 2.0 * a.y));
}

__host__ __device__ inline double left_line(double x)
{
    return 3.0 - 2.0 * x;
}

__host__ __device__ inline double right_line(double x)
{
    return 1.5 - 0.5 * x;
}

__host__ __device__ double S(Point bottom_left, Point top_right)
{
    bottom_left = Point(fmax(0.0, bottom_left.x), fmax(0.0, bottom_left.y));
    if (top_right.x <= 0.0 || top_right.y <= 0.0 || (bottom_left.x > 0.0 && bottom_left.y > 0.0 && !isDomain(bottom_left)))
    {
        return 0.0;
    }
    if (isDomain(top_right))
    {
        return (top_right.y - bottom_left.y) * (top_right.x - bottom_left.x);
    }
    if (top_right.x <= 1.0)
    {
        double y_left_line = left_line(bottom_left.x);
        if (y_left_line <= top_right.y)
        {
            double x_left_line = right_line(bottom_left.y);
            if (x_left_line <= top_right.x)
            {
                return 0.5 * (y_left_line - bottom_left.y) * (x_left_line - bottom_left.x);
            }
            return 0.5 * (y_left_line - left_line(top_right.x)) * (top_right.x - bottom_left.x) + (top_right.x - bottom_left.x) * (left_line(top_right.x) - bottom_left.y);
        }
        double x_left_line = right_line(top_right.y);
        double x_end = right_line(bottom_left.y);
        if (x_end <= top_right.x)
        {
            return (x_left_line - bottom_left.x) * (top_right.y - bottom_left.y) + 0.5 * (top_right.y - bottom_left.y) * (x_end - x_left_line);
        }
        return (x_left_line - bottom_left.x) * (top_right.y - bottom_left.y) + 0.5 * (top_right.x - x_left_line) * ((top_right.y - bottom_left.y) + left_line(top_right.x) - bottom_left.y);
    }
    if (bottom_left.x >= 1.0)
    {
        double y_right_line = right_line(bottom_left.x);
        if (y_right_line <= top_right.y)
        {
            double x_right_line = left_line(bottom_left.y);
            if (x_right_line <= top_right.x)
            {
                return 0.5 * (y_right_line - bottom_left.y) * (x_right_line - bottom_left.x);
            }
            return 0.5 * (y_right_line - right_line(top_right.x)) * (top_right.x - bottom_left.x) + (top_right.x - bottom_left.x) * (right_line(top_right.x) - bottom_left.y);
        }
        double x_right_line = left_line(top_right.y);
        double x_end = left_line(bottom_left.y);
        if (x_end <= top_right.x)
        {
            return (x_right_line - bottom_left.x) * (top_right.y - bottom_left.y) + 0.5 * (top_right.y - bottom_left.y) * (x_end - x_right_line);
        }
        return (x_right_line - bottom_left.x) * (top_right.y - bottom_left.y) + 0.5 * (top_right.x - x_right_line) * ((top_right.y - bottom_left.y) + right_line(top_right.x) - bottom_left.y);
    }
    return S(bottom_left, Point(1.0, top_right.y)) + S(Point(1.0, bottom_left.y), top_right);
}

// 1. Построение F, Q, B на GPU
__global__ void buildSystemKernel(double* F, double* Q, double* B, int local_M, int local_N, int offset_i, int offset_j, double A1, double A2, double h1, double h2, double scale, double eps)
{
    int local_i = blockIdx.y * blockDim.y + threadIdx.y;
    int local_j = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_i >= local_M || local_j >= local_N) return;

    int global_i = offset_i + local_i;
    int global_j = offset_j + local_j;

    double cur_x = A1 + (global_i + 1) * h1;
    double cur_y = A2 + (global_j + 1) * h2;

    Point bottom_left(cur_x - 0.5 * h1, cur_y - 0.5 * h2);
    Point top_right(cur_x + 0.5 * h1, cur_y + 0.5 * h2);

    double Sij = S(bottom_left, top_right);
    Point bottom_right_positive(fmax(0.0, bottom_left.x), fmax(0.0, bottom_left.y));

    double f_val = scale * f(bottom_right_positive) * Sij;
    double q_val = scale * (h1 * h2 - Sij) * eps;
    double b_val = f_val + q_val * phi(Point(cur_x, cur_y));

    int idx = local_i * local_N + local_j;
    F[idx] = f_val;
    Q[idx] = q_val;
    B[idx] = b_val;
}

__global__ void packVerticalKernel(const double* w, double* send_left, double* send_right, int local_M, int local_N, int pitch)
{ // упаковка вертикальных столбцов для отправки, т.к. разбросаны в памяти
    int local_i = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_i >= local_M) return;

    send_left[local_i]  = w[(local_i + 1) * pitch + 1];
    send_right[local_i] = w[(local_i + 1) * pitch + local_N];
}

__global__ void unpackVerticalKernel(double* __restrict__ w, const double* __restrict__ recv_left, const double* __restrict__ recv_right, int local_M, int local_N, int pitch, bool has_left, bool has_right)
{ // распаковка вертикальных столбцов для отправки, т.к. разбросаны в памяти
    int local_i = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_i >= local_M) return;

    w[(local_i + 1) * pitch] = has_left ? recv_left[local_i]  : 0.0;
    w[(local_i + 1) * pitch + local_N + 1] = has_right ? recv_right[local_i] : 0.0;
}

__global__ void AKernel(const double* w_halo, const double* Q, double* __restrict__ Aw, int local_M, int local_N, int pitch, double inv_h1_sq, double inv_h2_sq)
{ // приминение А, w с галослями
    int local_j = blockIdx.x * blockDim.x + threadIdx.x;
    int local_i = blockIdx.y * blockDim.y + threadIdx.y;
    if (local_i >= local_M || local_j >= local_N) return;

    int hi = local_i + 1;
    int hj = local_j + 1;
    int hidx = hi * pitch + hj;

    double wc = w_halo[hidx];
    double wl = w_halo[hidx - 1];
    double wr = w_halo[hidx + 1];
    double wu = w_halo[hidx - pitch];
    double wd = w_halo[hidx + pitch];
    double value = (2.0 * wc - wu - wd) * inv_h1_sq + (2.0 * wc - wl - wr) * inv_h2_sq;
    int idx = local_i * local_N + local_j;
    Aw[idx] = value + Q[idx] * wc;
}

__global__ void DinvAndDotrzKernel(const double* r, const double* Q, double* z, double* d_dot, int total_local, double h_sum, double cell_area)
{ // совмещаем D_inv и скалярное произведение r и z для эффективности
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double prod = 0.0;
    if (idx < total_local)
    {
        double r_val = r[idx];
        double z_val = r_val / (h_sum + Q[idx]);
        z[idx] = z_val;
        prod = r_val * z_val * cell_area;
    }

    prod = warpReduceSum(prod);
    if ((threadIdx.x & 31) == 0) // одна нить агрегирует данные
    {
        atomicAddDouble(d_dot, prod);
    }
}

__global__ void dotKernel(const double* a, const double* b, double* d_dot, int total_local, double cell_area)
{ // скалярное произведение
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double prod = 0.0;
    if (idx < total_local) {
        prod = a[idx] * b[idx] * cell_area;
    }

    prod = warpReduceSum(prod);
    if ((threadIdx.x & 31) == 0)
    {
        atomicAddDouble(d_dot, prod);
    }
}

__global__ void dotProductHaloKernel(const double* w_halo, const double* b, double* d_dot, int local_M, int local_N, int pitch, double cell_area)
{ // скалярное w и b
    int local_j = blockIdx.x * blockDim.x + threadIdx.x;
    int local_i = blockIdx.y * blockDim.y + threadIdx.y;

    double prod = 0.0;
    if (local_i < local_M && local_j < local_N)
    {
        int idx = local_i * local_N + local_j;
        int hidx = (local_i + 1) * pitch + (local_j + 1);
        prod = w_halo[hidx] * b[idx] * cell_area;
    }

    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    prod = warpReduceSum(prod);
    if ((tid & 31) == 0)
    {
        atomicAddDouble(d_dot, prod);
    }
}

__global__ void updatePKernel(const double* z, double* p_halo, double beta, int local_M, int local_N, int pitch)
{ // обновить направление спуска 
    int local_j = blockIdx.x * blockDim.x + threadIdx.x;
    int local_i = blockIdx.y * blockDim.y + threadIdx.y;
    if (local_i >= local_M || local_j >= local_N) return;

    int idx = local_i * local_N + local_j;
    int hidx = (local_i + 1) * pitch + (local_j + 1);
    p_halo[hidx] = z[idx] + beta * p_halo[hidx];
}

__global__ void updateResAndRKernel(double* Res_halo, double* r, const double* p_halo, const double* Ap, double* d_err_sq, double alpha, int local_M, int local_N, int pitch, double cell_area)
{ // шаг спуска + невязка и норма разности
    int local_i = blockIdx.y * blockDim.y + threadIdx.y;
    int local_j = blockIdx.x * blockDim.x + threadIdx.x;

    double diff_sq = 0.0;
    if (local_i < local_M && local_j < local_N)
    {
        int idx = local_i * local_N + local_j;
        int hidx = (local_i + 1) * pitch + (local_j + 1);

        double step = alpha * p_halo[hidx];
        Res_halo[hidx] += step;
        r[idx] -= alpha * Ap[idx];
        diff_sq = step * step * cell_area;
    }

    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    diff_sq = warpReduceSum(diff_sq);
    if ((tid & 31) == 0)
    {
        atomicAddDouble(d_err_sq, diff_sq);
    }
}

__global__ void JKernel(const double* ARes, const double* Res_halo, const double* B, double* d_J, int local_M, int local_N, int pitch, double cell_area)
{ // функционал
    int local_i = blockIdx.y * blockDim.y + threadIdx.y;
    int local_j = blockIdx.x * blockDim.x + threadIdx.x;

    double val = 0.0;
    if (local_i < local_M && local_j < local_N)
    {
        int idx = local_i * local_N + local_j;
        int hidx = (local_i + 1) * pitch + (local_j + 1);
        double res_v = Res_halo[hidx];
        val = (0.5 * ARes[idx] * res_v - B[idx] * res_v) * cell_area;
    }

    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    val = warpReduceSum(val);
    if ((tid & 31) == 0)
    {
        atomicAddDouble(d_J, val);
    }
}

__global__ void initrKernel(const double* B, const double* ARes, double* r, int total_local)
{ // r = B - Aw
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_local)
    {
        r[idx] = B[idx] - ARes[idx];
    }
}

struct Timers { // замеры по требованию задачи
    double t_total = 0.0;
    double t_init = 0.0;
    double t_build_gpu = 0.0;
    double t_solve_total = 0.0;
    double t_gpu_kernels = 0.0;
    double t_gpu_memcpy = 0.0;
    double t_mpi_halo = 0.0;
    double t_mpi_reduce = 0.0;
    double t_finalize = 0.0;
};

class MpiCudaSolver {
public:
    int rank, size;
    MPI_Comm cart_comm;
    int dims[2], coords[2];
    int nbr_up, nbr_down, nbr_left, nbr_right;

    int M, N;
    int local_M, local_N;
    int offset_i, offset_j;
    int pitch;
    int total_local;
    int total_halo;

    double A1, B1, A2, B2;
    double h1, h2, eps, scale, cell_area;
    double inv_h1_sq, inv_h2_sq, h_sum;

    // Указатели на память GPU
    double *d_F, *d_Q, *d_B;
    double *d_r, *d_z, *d_Ap;
    double *d_p_halo, *d_Res_halo;
    double *d_scalar;

    // Буферы для галообменов
    double *d_send_left, *d_send_right, *d_recv_left, *d_recv_right;
    double *h_send_left, *h_send_right, *h_recv_left, *h_recv_right;
    double *h_send_up, *h_send_down, *h_recv_up, *h_recv_down;

    cudaEvent_t ev_start, ev_stop;
    Timers timers;

    MpiCudaSolver(int M_, int N_, double eps_ = 0.0001, double A1_ = 0.0, double B1_ = 3.0, double A2_ = 0.0, double B2_ = 3.0)
    {
        double t0 = MPI_Wtime();

        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);

        MPI_Comm local_comm;
	MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local_comm);
	int local_rank = 0;
	MPI_Comm_rank(local_comm, &local_rank);
	MPI_Comm_free(&local_comm);

	int device_count = 0;
	CUDA_CHECK(cudaGetDeviceCount(&device_count));
	if (device_count == 0)
	{
    	    if (rank == 0) std::cerr << "No CUDA devices found!\n";
    	    MPI_Abort(MPI_COMM_WORLD, 1);
	}
	CUDA_CHECK(cudaSetDevice(local_rank % device_count));

        dims[0] = dims[1] = 0;
        MPI_Dims_create(size, 2, dims);
        int periods[2] = {0, 0};
        MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &cart_comm);
        MPI_Comm_rank(cart_comm, &rank);
        MPI_Cart_coords(cart_comm, rank, 2, coords);
        MPI_Cart_shift(cart_comm, 0, 1, &nbr_up, &nbr_down);
        MPI_Cart_shift(cart_comm, 1, 1, &nbr_left, &nbr_right);

        M = M_ - 1;
        N = N_ - 1;
        eps = 1.0 / (eps_ * eps_);
        A1 = A1_; B1 = B1_;
        A2 = A2_; B2 = B2_;

        h1 = (B1 - A1) / (M + 1);
        h2 = (B2 - A2) / (N + 1);
        scale = 1.0 / (h1 * h2);
        cell_area = h1 * h2;
        inv_h1_sq = 1.0 / (h1 * h1);
        inv_h2_sq = 1.0 / (h2 * h2);
        h_sum = 2.0 * inv_h1_sq + 2.0 * inv_h2_sq;

        int base_M = M / dims[0], rem_M = M % dims[0];
        local_M = base_M + (coords[0] < rem_M ? 1 : 0);
        offset_i = coords[0] * base_M + fmin((float) coords[0], (float) rem_M);

        int base_N = N / dims[1], rem_N = N % dims[1];
        local_N = base_N + (coords[1] < rem_N ? 1 : 0);
        offset_j = coords[1] * base_N + fmin((float) coords[1], (float) rem_N);

        pitch = local_N + 2;
        total_local = local_M * local_N;
        total_halo = (local_M + 2) * pitch;

        CUDA_CHECK(cudaMalloc(&d_F, total_local * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_Q, total_local * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_B, total_local * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_r, total_local * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_z, total_local * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_Ap, total_local * sizeof(double)));

        CUDA_CHECK(cudaMalloc(&d_p_halo, total_halo * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_Res_halo, total_halo * sizeof(double)));
        CUDA_CHECK(cudaMemset(d_p_halo, 0, total_halo * sizeof(double)));
        CUDA_CHECK(cudaMemset(d_Res_halo, 0, total_halo * sizeof(double)));

        CUDA_CHECK(cudaMalloc(&d_scalar, sizeof(double)));

        CUDA_CHECK(cudaMalloc(&d_send_left, local_M * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_send_right, local_M * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_recv_left, local_M * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_recv_right, local_M * sizeof(double)));

        CUDA_CHECK(cudaMallocHost(&h_send_left, local_M * sizeof(double)));
        CUDA_CHECK(cudaMallocHost(&h_send_right, local_M * sizeof(double)));
        CUDA_CHECK(cudaMallocHost(&h_recv_left, local_M * sizeof(double)));
        CUDA_CHECK(cudaMallocHost(&h_recv_right, local_M * sizeof(double)));

        CUDA_CHECK(cudaMallocHost(&h_send_up, local_N * sizeof(double)));
        CUDA_CHECK(cudaMallocHost(&h_send_down, local_N * sizeof(double)));
        CUDA_CHECK(cudaMallocHost(&h_recv_up, local_N * sizeof(double)));
        CUDA_CHECK(cudaMallocHost(&h_recv_down, local_N * sizeof(double)));

        CUDA_CHECK(cudaEventCreate(&ev_start));
        CUDA_CHECK(cudaEventCreate(&ev_stop));

        CUDA_CHECK(cudaDeviceSynchronize());

        timers.t_init = MPI_Wtime() - t0;
    }

    ~MpiCudaSolver()
    {
        double t0 = MPI_Wtime();
        cudaFree(d_F); cudaFree(d_Q); cudaFree(d_B);
        cudaFree(d_r); cudaFree(d_z); cudaFree(d_Ap);
        cudaFree(d_p_halo); cudaFree(d_Res_halo);
        cudaFree(d_scalar);
        cudaFree(d_send_left); cudaFree(d_send_right);
        cudaFree(d_recv_left); cudaFree(d_recv_right);
        cudaFreeHost(h_send_left); cudaFreeHost(h_send_right);
        cudaFreeHost(h_recv_left); cudaFreeHost(h_recv_right);
        cudaFreeHost(h_send_up); cudaFreeHost(h_send_down);
        cudaFreeHost(h_recv_up); cudaFreeHost(h_recv_down);
        cudaEventDestroy(ev_start);
        cudaEventDestroy(ev_stop);
        MPI_Comm_free(&cart_comm);

        timers.t_finalize = MPI_Wtime() - t0;
    }

    float recordKernelTime(std::function<void()> launch)
    {
        CUDA_CHECK(cudaEventRecord(ev_start));
        launch();
        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        return ms / 1000.0;
    }

    void buildSystem()
    {
        dim3 block(32, 8);
        dim3 grid((local_N + block.x - 1) / block.x, (local_M + block.y - 1) / block.y);
        timers.t_build_gpu += recordKernelTime([&]() {
            buildSystemKernel<<<grid, block>>>(
                d_F, d_Q, d_B, local_M, local_N, offset_i, offset_j,
                A1, A2, h1, h2, scale, eps
            );
        });
    }

    void exchangeHalos(double* d_w_halo)
    { // обмен словями на ГПУ
        int threads = 256;
        int blocks_M = (local_M + threads - 1) / threads;

        timers.t_gpu_kernels += recordKernelTime([&]() {
            packVerticalKernel<<<blocks_M, threads>>>(
                d_w_halo, d_send_left, d_send_right, local_M, local_N, pitch
            );
        });

        double t_cp0 = MPI_Wtime();
        if (nbr_left != MPI_PROC_NULL) {
            CUDA_CHECK(cudaMemcpy(h_send_left, d_send_left, local_M * sizeof(double), cudaMemcpyDeviceToHost));
        }
        if (nbr_right != MPI_PROC_NULL) {
            CUDA_CHECK(cudaMemcpy(h_send_right, d_send_right, local_M * sizeof(double), cudaMemcpyDeviceToHost));
        }
        if (nbr_up != MPI_PROC_NULL) {
            CUDA_CHECK(cudaMemcpy(h_send_up, d_w_halo + 1 * pitch + 1, local_N * sizeof(double), cudaMemcpyDeviceToHost));
        }
        if (nbr_down != MPI_PROC_NULL) {
            CUDA_CHECK(cudaMemcpy(h_send_down, d_w_halo + local_M * pitch + 1, local_N * sizeof(double), cudaMemcpyDeviceToHost));
        }
        timers.t_gpu_memcpy += MPI_Wtime() - t_cp0;

        double t_mpi0 = MPI_Wtime();
        MPI_Request reqs[8];
        int req_cnt = 0;

        if (nbr_up != MPI_PROC_NULL) {
            MPI_Irecv(h_recv_up, local_N, MPI_DOUBLE, nbr_up, 0, cart_comm, &reqs[req_cnt++]);
            MPI_Isend(h_send_up, local_N, MPI_DOUBLE, nbr_up, 1, cart_comm, &reqs[req_cnt++]);
        }
        if (nbr_down != MPI_PROC_NULL) {
            MPI_Irecv(h_recv_down, local_N, MPI_DOUBLE, nbr_down, 1, cart_comm, &reqs[req_cnt++]);
            MPI_Isend(h_send_down, local_N, MPI_DOUBLE, nbr_down, 0, cart_comm, &reqs[req_cnt++]);
        }
        if (nbr_left != MPI_PROC_NULL) {
            MPI_Irecv(h_recv_left, local_M, MPI_DOUBLE, nbr_left, 2, cart_comm, &reqs[req_cnt++]);
            MPI_Isend(h_send_left, local_M, MPI_DOUBLE, nbr_left, 3, cart_comm, &reqs[req_cnt++]);
        }
        if (nbr_right != MPI_PROC_NULL) {
            MPI_Irecv(h_recv_right, local_M, MPI_DOUBLE, nbr_right, 3, cart_comm, &reqs[req_cnt++]);
            MPI_Isend(h_send_right, local_M, MPI_DOUBLE, nbr_right, 2, cart_comm, &reqs[req_cnt++]);
        }
        if (req_cnt > 0) {
            MPI_Waitall(req_cnt, reqs, MPI_STATUSES_IGNORE);
        }
        timers.t_mpi_halo += MPI_Wtime() - t_mpi0;

        double t_cp1 = MPI_Wtime();
        if (nbr_up != MPI_PROC_NULL) {
            CUDA_CHECK(cudaMemcpy(d_w_halo + 0 * pitch + 1, h_recv_up, local_N * sizeof(double), cudaMemcpyHostToDevice));
        }
        if (nbr_down != MPI_PROC_NULL) {
            CUDA_CHECK(cudaMemcpy(d_w_halo + (local_M + 1) * pitch + 1, h_recv_down, local_N * sizeof(double), cudaMemcpyHostToDevice));
        }
        if (nbr_left != MPI_PROC_NULL) {
            CUDA_CHECK(cudaMemcpy(d_recv_left, h_recv_left, local_M * sizeof(double), cudaMemcpyHostToDevice));
        }
        if (nbr_right != MPI_PROC_NULL) {
            CUDA_CHECK(cudaMemcpy(d_recv_right, h_recv_right, local_M * sizeof(double), cudaMemcpyHostToDevice));
        }
        timers.t_gpu_memcpy += MPI_Wtime() - t_cp1;

        timers.t_gpu_kernels += recordKernelTime([&]() {
            unpackVerticalKernel<<<blocks_M, threads>>>(
                d_w_halo, d_recv_left, d_recv_right, local_M, local_N, pitch,
                nbr_left != MPI_PROC_NULL, nbr_right != MPI_PROC_NULL
            );
        });
    }

    double reduceGlobalScalar()
    {
        double local_val = 0.0, global_val = 0.0;
        double t_cp = MPI_Wtime();
        CUDA_CHECK(cudaMemcpy(&local_val, d_scalar, sizeof(double), cudaMemcpyDeviceToHost));
        timers.t_gpu_memcpy += MPI_Wtime() - t_cp;

        double t_red = MPI_Wtime();
        MPI_Allreduce(&local_val, &global_val, 1, MPI_DOUBLE, MPI_SUM, cart_comm);
        timers.t_mpi_reduce += MPI_Wtime() - t_red;
        return global_val;
    }

    double computeDot(const double* d_a, const double* d_b)
    {
        int threads = 256;
        int blocks = (total_local + threads - 1) / threads;
        CUDA_CHECK(cudaMemset(d_scalar, 0, sizeof(double)));
        timers.t_gpu_kernels += recordKernelTime([&]() {
            dotKernel<<<blocks, threads>>>(d_a, d_b, d_scalar, total_local, cell_area);
        });
        return reduceGlobalScalar();
    }

    double computeDotwb(const double* d_w_halo, const double* d_b)
    {
        dim3 block(32, 8);
        dim3 grid((local_N + block.x - 1) / block.x, (local_M + block.y - 1) / block.y);
        CUDA_CHECK(cudaMemset(d_scalar, 0, sizeof(double)));
        timers.t_gpu_kernels += recordKernelTime([&]() {
            dotProductHaloKernel<<<grid, block>>>(d_w_halo, d_b, d_scalar, local_M, local_N, pitch, cell_area);
        });
        return reduceGlobalScalar();
    }

    double computeDinvAndDotzr() {
        int threads = 256;
        int blocks = (total_local + threads - 1) / threads;
        CUDA_CHECK(cudaMemset(d_scalar, 0, sizeof(double)));
        timers.t_gpu_kernels += recordKernelTime([&]() {
            DinvAndDotrzKernel<<<blocks, threads>>>(d_r, d_Q, d_z, d_scalar, total_local, h_sum, cell_area);
        });
        return reduceGlobalScalar();
    }

    void applyA(double* d_w_halo, double* d_out) {
        exchangeHalos(d_w_halo);
        dim3 block(32, 8);
        dim3 grid((local_N + block.x - 1) / block.x, (local_M + block.y - 1) / block.y);
        timers.t_gpu_kernels += recordKernelTime([&]() {
            AKernel<<<grid, block>>>(d_w_halo, d_Q, d_out, local_M, local_N, pitch, inv_h1_sq, inv_h2_sq);
        });
    }

    double computeJ() {
        applyA(d_Res_halo, d_Ap);
        dim3 block(32, 8);
        dim3 grid((local_N + block.x - 1) / block.x, (local_M + block.y - 1) / block.y);
        CUDA_CHECK(cudaMemset(d_scalar, 0, sizeof(double)));
        timers.t_gpu_kernels += recordKernelTime([&]() {
            JKernel<<<grid, block>>>(d_Ap, d_Res_halo, d_B, d_scalar, local_M, local_N, pitch, cell_area);
        });
        return reduceGlobalScalar();
    }

    void solve(double tol, int maxIter, int& out_iters, double& out_J) {
        double t_solve0 = MPI_Wtime();

        int threads = 256;
        int blocks_1d = (total_local + threads - 1) / threads;
        dim3 block2d(32, 8);
        dim3 grid2d((local_N + block2d.x - 1) / block2d.x, (local_M + block2d.y - 1) / block2d.y);

        CUDA_CHECK(cudaMemcpy(d_r, d_B, total_local * sizeof(double), cudaMemcpyDeviceToDevice));
        double zr = computeDinvAndDotzr();
        timers.t_gpu_kernels += recordKernelTime([&]() {
            updatePKernel<<<grid2d, block2d>>>(d_z, d_p_halo, 0.0, local_M, local_N, pitch);
        });

        applyA(d_p_halo, d_Ap);
        double pAp = computeDot(d_z, d_Ap);
        double alpha = zr / pAp;

        CUDA_CHECK(cudaMemset(d_scalar, 0, sizeof(double)));
        timers.t_gpu_kernels += recordKernelTime([&]() {
            updateResAndRKernel<<<grid2d, block2d>>>(
                d_Res_halo, d_r, d_p_halo, d_Ap, d_scalar, alpha, local_M, local_N, pitch, cell_area
            );
        });
        double J = computeJ();

        int iters = 0;
        for (; iters < maxIter; ++iters)
        {
            double zr_next = computeDinvAndDotzr();
            double beta = zr_next / zr;
            zr = zr_next;

            timers.t_gpu_kernels += recordKernelTime([&]() {
                updatePKernel<<<grid2d, block2d>>>(d_z, d_p_halo, beta, local_M, local_N, pitch);
            });

            applyA(d_p_halo, d_Ap);
            pAp = computeDotwb(d_p_halo, d_Ap);
            alpha = zr / pAp;

            CUDA_CHECK(cudaMemset(d_scalar, 0, sizeof(double)));
            timers.t_gpu_kernels += recordKernelTime([&]() {
                updateResAndRKernel<<<grid2d, block2d>>>(
                    d_Res_halo, d_r, d_p_halo, d_Ap, d_scalar, alpha, local_M, local_N, pitch, cell_area
                );
            });

            double err_sq = reduceGlobalScalar();
            double error = sqrt(err_sq);
            double J_next = computeJ();

            if (J_next > J) {
                applyA(d_Res_halo, d_Ap);
                timers.t_gpu_kernels += recordKernelTime([&]() {
                    initrKernel<<<blocks_1d, threads>>>(d_B, d_Ap, d_r, total_local);
                });
                zr = computeDinvAndDotzr();
                timers.t_gpu_kernels += recordKernelTime([&]() {
                    updatePKernel<<<grid2d, block2d>>>(d_z, d_p_halo, 0.0, local_M, local_N, pitch);
                });
                applyA(d_p_halo, d_Ap);
                pAp = computeDot(d_z, d_Ap);
                alpha = zr / pAp;
                CUDA_CHECK(cudaMemset(d_scalar, 0, sizeof(double)));
                timers.t_gpu_kernels += recordKernelTime([&]() {
                    updateResAndRKernel<<<grid2d, block2d>>>(
                        d_Res_halo, d_r, d_p_halo, d_Ap, d_scalar, alpha, local_M, local_N, pitch, cell_area
                    );
                });
                J = computeJ();
            } else
            {
                J = J_next;
            }

            if (error < tol) {
                ++iters;
                break;
            }
        }

        out_iters = iters;
        out_J = J;
        timers.t_solve_total = MPI_Wtime() - t_solve0;
    }
};

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    double t_prog_start = MPI_Wtime();

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 5) {
        if (rank == 0) {
            std::cerr << "Usage: " << argv[0] << " M N tol maxIter\n";
        }
        MPI_Finalize();
        return 1;
    }

    int M = std::atoi(argv[1]);
    int N = std::atoi(argv[2]);
    double tol = std::atof(argv[3]);
    int maxIter = std::atoi(argv[4]);

    Timers final_timers;
    int iters = 0;
    double J_res = 0.0;
    int dims[2] = {0, 0};

    {
        MpiCudaSolver solver(M, N);
        dims[0] = solver.dims[0];
        dims[1] = solver.dims[1];

        solver.buildSystem();
        solver.solve(tol, maxIter, iters, J_res);

        final_timers = solver.timers;
    }

    double t_prog_end = MPI_Wtime();
    final_timers.t_total = t_prog_end - t_prog_start;

    // Худшие показатели
    Timers max_timers;
    MPI_Reduce(&final_timers.t_total, &max_timers.t_total, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&final_timers.t_init, &max_timers.t_init, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&final_timers.t_build_gpu, &max_timers.t_build_gpu,   1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&final_timers.t_solve_total, &max_timers.t_solve_total, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&final_timers.t_gpu_kernels, &max_timers.t_gpu_kernels, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&final_timers.t_gpu_memcpy, &max_timers.t_gpu_memcpy,  1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&final_timers.t_mpi_halo, &max_timers.t_mpi_halo,    1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&final_timers.t_mpi_reduce, &max_timers.t_mpi_reduce,  1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&final_timers.t_finalize, &max_timers.t_finalize,    1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        std::cout << std::fixed << std::setprecision(6);
        std::cout << "MPI Processes: " << size << " (" << dims[0] << " x " << dims[1] << ")\n";
        std::cout << "Grid: M=" << M << " N=" << N << "\n";
        std::cout << "Iteration count: " << iters << "\n";
        std::cout << "Minimization result J: " << J_res << "\n";
        std::cout << "Total execution time:      " << max_timers.t_total << " s\n";
        std::cout << "Initialization time:       " << max_timers.t_init << " s\n";
        std::cout << "Build system time:   " << max_timers.t_build_gpu << " s\n";
        std::cout << "Solve total time:          " << max_timers.t_solve_total << " s\n";
        std::cout << "  - GPU kernels time:      " << max_timers.t_gpu_kernels << " s\n";
        std::cout << "  - HostDevice memcpy:  " << max_timers.t_gpu_memcpy << " s\n";
        std::cout << "  - MPI Halo exchange:     " << max_timers.t_mpi_halo << " s\n";
        std::cout << "  - MPI Allreduce time:    " << max_timers.t_mpi_reduce << " s\n";
        std::cout << "Finalization time:         " << max_timers.t_finalize << " s\n";
    }

    MPI_Finalize();
    return 0;
}
