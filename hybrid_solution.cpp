// Computers.cpp : Этот файл содержит функцию "main". Здесь начинается и заканчивается выполнение программы.
//

#include <cmath>
#include <vector>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <omp.h>
#include <stdlib.h>
#include <mpi.h>

struct Point
{
    double x;
    double y;

    Point(double x_ = 0, double y_ = 0) : x(x_), y(y_) {}
};

struct MeshFunc
{
    int M, N;
    std::vector<double> values;

    MeshFunc(int M_ = 0, int N_ = 0) : M(M_), N(N_), values(M_ * N_, 0.0) {}

    inline int idx(int i, int j) const
    {
        return i + j * M;
    }

    inline double& operator[](size_t index)
    {
        return values[index];
    }

    inline const double& operator[](size_t index) const
    {
        return values[index];
    }

    inline double& value(int i, int j)
    {
        return values[idx(i, j)];
    }

    inline const double& value(int i, int j) const
    {
        return values[idx(i, j)];
    }

    // Обновление на месте: this = this + alpha * other
    void add_scaled(double alpha, const MeshFunc& other)
    {
        size_t total = values.size();
#pragma omp parallel for schedule(static)
        for (size_t k = 0; k < total; ++k)
        {
            values[k] += alpha * other[k];
        }
    }

    // Обновление на месте: this = z + beta * this
    void update_p(const MeshFunc& z, double beta)
    {
        size_t total = values.size();
#pragma omp parallel for schedule(static)
        for (size_t k = 0; k < total; ++k)
        {
            values[k] = z[k] + beta * values[k];
        }
    }
};

std::ostream& operator<<(std::ostream& os, const MeshFunc& w)
{
    os << "\n";
    for (int i = 0; i < w.N; ++i)
    {
        for (int j = 0; j < w.M; ++j)
        {
            os << w.value(j, i) << " ";
        }
        os << "\n";
    }
    return os;
}

struct Problem
{
    int M, N;
    double A1, B1, A2, B2, h1, h2, h, eps, scale, alpha, J, beta;
    double dot_zr;

    // Рабочие сеточные функции и предварительно выделенные буферы Ap, ARes
    MeshFunc F, Q, B, r, z, p, Res, Ap, ARes;

    int process, process_count;

    int x_dom_count, y_dom_count;
    int x_dom_min_size, y_dom_min_size;

    int p_x, p_y;
    int x_offset, y_offset;
    int x_dom_size, y_dom_size;

    std::vector<double> top_buf;
    std::vector<double> bottom_buf;
    std::vector<double> left_buf;
    std::vector<double> right_buf;

    std::vector<double> top_info;
    std::vector<double> bottom_info;
    std::vector<double> left_info;
    std::vector<double> right_info;

    MPI_Comm comm;

    Problem(MPI_Comm comm_, int M_, int N_, double eps_ = 0.0001, double A1_ = 0.0, double B1_ = 3.0, double A2_ = 0.0, double B2_ = 3.0)
    {
        M = M_ - 1;
        N = N_ - 1;
        eps = 1.0 / (eps_ * eps_);
        A1 = A1_;
        B1 = B1_;
        A2 = A2_;
        B2 = B2_;

        h1 = (B1 - A1) / (M + 1);
        h2 = (B2 - A2) / (N + 1);
        h = std::max(h1, h2);
        scale = 1.0 / (h1 * h2);
        alpha = 0.0;
        beta = 0.0;
        J = 0.0;
        dot_zr = 0.0;

        comm = comm_;

        x_dom_count = 0;
        y_dom_count = 0;
        x_dom_min_size = 0;
        y_dom_min_size = 0;

        x_offset = 0;
        y_offset = 0;
        x_dom_size = 0;
        y_dom_size = 0;

        p_x = 0;
        p_y = 0;

        MPI_Comm_size(comm, &process_count);
        MPI_Comm_rank(comm, &process);

        if (!constructDoms())
        {
            MPI_Abort(comm, 1);
        }

        Q = MeshFunc(x_dom_size, y_dom_size);
        F = MeshFunc(x_dom_size, y_dom_size);
        B = MeshFunc(x_dom_size, y_dom_size);
        r = MeshFunc(x_dom_size, y_dom_size);
        z = MeshFunc(x_dom_size, y_dom_size);
        p = MeshFunc(x_dom_size, y_dom_size);
        Res = MeshFunc(x_dom_size, y_dom_size);
        Ap = MeshFunc(x_dom_size, y_dom_size);
        ARes = MeshFunc(x_dom_size, y_dom_size);

        top_buf.assign(x_dom_size, 0.0);
        bottom_buf.assign(x_dom_size, 0.0);
        left_buf.assign(y_dom_size, 0.0);
        right_buf.assign(y_dom_size, 0.0);

        top_info.assign(x_dom_size, 0.0);
        bottom_info.assign(x_dom_size, 0.0);
        left_info.assign(y_dom_size, 0.0);
        right_info.assign(y_dom_size, 0.0);
    }

    inline double f(Point a) const // Правая часть уравнения Пуассона
    {
        return 1.0;
    }

    inline double phi(Point a) const // Начальное условие
    {
        return std::sin(a.x + a.y);
    }

    inline bool isDomain(Point a) const // Область D задаём функцией принадлежности
    {
        return (a.x > 0) && (a.y > 0) && ((a.y < 3.0 - 2.0 * a.x) || (a.x < 3.0 - 2.0 * a.y));
    }

    inline double left_line(double x) const
    {
        return 3.0 - 2.0 * x;
    }

    inline double right_line(double x) const
    {
        return 1.5 - 0.5 * x;
    }

    double dot(const MeshFunc& a, const MeshFunc& b) const
    {
        double sum = 0.0;
        size_t total = a.values.size();
#pragma omp parallel for reduction(+:sum) schedule(static)
        for (size_t k = 0; k < total; ++k)
        {
            sum += a[k] * b[k];
        }
        return sum * h1 * h2;
    }

    inline double x_i(int i) const
    {
        return A1 + (i + 1) * h1;
    }

    inline double y_j(int j) const
    {
        return A2 + (j + 1) * h2;
    }

    double S(Point bottom_left, Point top_right) const
    {
        bottom_left = Point(std::max(0.0, bottom_left.x), std::max(0.0, bottom_left.y));
        if (top_right.x <= 0.0 || top_right.y <= 0.0 || (bottom_left.x > 0 && bottom_left.y > 0 && !isDomain(bottom_left)))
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

    bool constructDoms() // process_count = 2^k
    {
        x_dom_count = 1;
        y_dom_count = process_count;
        double relation = 0.0;
        for (; x_dom_count <= process_count; x_dom_count *= 2, y_dom_count /= 2)
        {
            x_dom_min_size = M / x_dom_count;
            y_dom_min_size = N / y_dom_count;

            relation = double(x_dom_min_size) / double(y_dom_min_size);

            if (relation >= 0.48 && relation <= 2.08)
            {
                p_x = process % x_dom_count;
                p_y = process / x_dom_count;

                x_dom_size = x_dom_min_size + (p_x < (M % x_dom_count));
                y_dom_size = y_dom_min_size + (p_y < (N % y_dom_count));

                x_offset = (x_dom_min_size + 1) * std::min(p_x, M % x_dom_count) + x_dom_min_size * std::max(p_x - M % x_dom_count, 0);
                y_offset = (y_dom_min_size + 1) * std::min(p_y, N % y_dom_count) + y_dom_min_size * std::max(p_y - N % y_dom_count, 0);

                return true;
            }
        }
        return false;
    }

    inline int process_number(int px, int py) const
    {
        return py * x_dom_count + px;
    }

    // Объединенное кэш-дружественное построение F, Q и B за один проход
    void buildSystem()
    {
        const double cell_area = h1 * h2;
        const double half_h1 = 0.5 * h1;
        const double half_h2 = 0.5 * h2;

#pragma omp parallel for schedule(dynamic, 4)
        for (int v = 0; v < y_dom_size; ++v)
        {
            const double cur_y = y_j(v + y_offset);
            const double y_bot = std::max(0.0, cur_y - half_h2);
            const double y_top = cur_y + half_h2;

            for (int q = 0; q < x_dom_size; ++q)
            {
                const double cur_x = x_i(q + x_offset);
                const double x_left = std::max(0.0, cur_x - half_h1);
                const double x_right = cur_x + half_h1;

                const double s_ij = S(Point(x_left, y_bot), Point(x_right, y_top));

                double f_val, q_val, b_val;

                if (s_ij == cell_area) // Ячейка полностью внутри области D
                {
                    f_val = f(Point(x_left, y_bot));
                    q_val = 0.0;
                    b_val = f_val;
                }
                else if (s_ij == 0.0) // Ячейка полностью в фиктивной области
                {
                    f_val = 0.0;
                    q_val = eps;
                    b_val = eps * phi(Point(cur_x, cur_y));
                }
                else // Граничная ячейка
                {
                    f_val = scale * f(Point(x_left, y_bot)) * s_ij;
                    q_val = scale * (cell_area - s_ij) * eps;
                    b_val = f_val + q_val * phi(Point(cur_x, cur_y));
                }

                const int idx = q + v * x_dom_size;
                F[idx] = f_val;
                Q[idx] = q_val;
                B[idx] = b_val;
            }
        }
    }

    void D_inv(const MeshFunc& w, MeshFunc& res) const
    {
        const double h_sum = 2.0 / (h1 * h1) + 2.0 / (h2 * h2);
        const size_t total = w.values.size();
#pragma omp parallel for schedule(static)
        for (size_t k = 0; k < total; ++k)
        {
            res[k] = w[k] / (h_sum + Q[k]);
        }
    }

    void apply_A(const MeshFunc& w, MeshFunc& res)
    {
        MPI_Request reqs[8];
        int req_count = 0;

        // 1. Сначала выставляем неблокирующий прием (MPI_Irecv)
        if (p_x > 0)
            MPI_Irecv(left_buf.data(), y_dom_size, MPI_DOUBLE, process_number(p_x - 1, p_y), 52, comm, &reqs[req_count++]);
        else
            std::fill(left_buf.begin(), left_buf.end(), 0.0);

        if (p_x < x_dom_count - 1)
            MPI_Irecv(right_buf.data(), y_dom_size, MPI_DOUBLE, process_number(p_x + 1, p_y), 51, comm, &reqs[req_count++]);
        else
            std::fill(right_buf.begin(), right_buf.end(), 0.0);

        if (p_y > 0)
            MPI_Irecv(bottom_buf.data(), x_dom_size, MPI_DOUBLE, process_number(p_x, p_y - 1), 54, comm, &reqs[req_count++]);
        else
            std::fill(bottom_buf.begin(), bottom_buf.end(), 0.0);

        if (p_y < y_dom_count - 1)
            MPI_Irecv(top_buf.data(), x_dom_size, MPI_DOUBLE, process_number(p_x, p_y + 1), 53, comm, &reqs[req_count++]);
        else
            std::fill(top_buf.begin(), top_buf.end(), 0.0);

        // 2. Упаковка границ и неблокирующая отправка (MPI_Isend)
        if (p_x > 0)
        {
            for (int v = 0; v < y_dom_size; ++v) left_info[v] = w.value(0, v);
            MPI_Isend(left_info.data(), y_dom_size, MPI_DOUBLE, process_number(p_x - 1, p_y), 51, comm, &reqs[req_count++]);
        }
        if (p_x < x_dom_count - 1)
        {
            for (int v = 0; v < y_dom_size; ++v) right_info[v] = w.value(x_dom_size - 1, v);
            MPI_Isend(right_info.data(), y_dom_size, MPI_DOUBLE, process_number(p_x + 1, p_y), 52, comm, &reqs[req_count++]);
        }
        if (p_y > 0)
        {
            for (int q = 0; q < x_dom_size; ++q) bottom_info[q] = w.value(q, 0);
            MPI_Isend(bottom_info.data(), x_dom_size, MPI_DOUBLE, process_number(p_x, p_y - 1), 53, comm, &reqs[req_count++]);
        }
        if (p_y < y_dom_count - 1)
        {
            for (int q = 0; q < x_dom_size; ++q) top_info[q] = w.value(q, y_dom_size - 1);
            MPI_Isend(top_info.data(), x_dom_size, MPI_DOUBLE, process_number(p_x, p_y + 1), 54, comm, &reqs[req_count++]);
        }

        // Ждем только завершения обменов с соседями
        MPI_Waitall(req_count, reqs, MPI_STATUSES_IGNORE);

        const double inv_h1_sq = 1.0 / (h1 * h1);
        const double inv_h2_sq = 1.0 / (h2 * h2);

        // 3. Кэш-дружественный обход: внешний по v (y), внутренний по q (x)
#pragma omp parallel for schedule(static)
        for (int v = 0; v < y_dom_size; ++v)
        {
            for (int q = 0; q < x_dom_size; ++q)
            {
                const double w_center = w.value(q, v);

                const double w_left_val   = (q > 0) ? w.value(q - 1, v) : left_buf[v];
                const double w_right_val  = (q < x_dom_size - 1) ? w.value(q + 1, v) : right_buf[v];
                const double w_bottom_val = (v > 0) ? w.value(q, v - 1) : bottom_buf[q];
                const double w_top_val    = (v < y_dom_size - 1) ? w.value(q, v + 1) : top_buf[q];

                const double laplace = (2.0 * w_center - w_left_val - w_right_val) * inv_h1_sq
                                     + (2.0 * w_center - w_bottom_val - w_top_val) * inv_h2_sq;

                res.value(q, v) = laplace + Q.value(q, v) * w_center;
            }
        }
    }

    void local_decent_init_first_step(const MeshFunc& w0, double& local_dot_zr, double& local_dot_App)
    {
        apply_A(w0, Ap); // Используем Ap как временный буфер для A(w0)
        const size_t total = r.values.size();
#pragma omp parallel for schedule(static)
        for (size_t k = 0; k < total; ++k)
        {
            r[k] = B[k] - Ap[k];
        }

        D_inv(r, z);
        p = z;
        apply_A(p, Ap);

        local_dot_zr = dot(z, r);
        local_dot_App = dot(Ap, p);
        Res = p;
    }

    // Слияние циклов: обновление r, предобуславливание z и скалярное произведение (z, r) за один проход
    void local_decent_step_first(double& local_dot_znrn)
    {
        double sum = 0.0;
        const double h_sum = 2.0 / (h1 * h1) + 2.0 / (h2 * h2);
        const size_t total = r.values.size();

#pragma omp parallel for reduction(+:sum) schedule(static)
        for (size_t k = 0; k < total; ++k)
        {
            const double r_new = r[k] - alpha * Ap[k];
            const double z_new = r_new / (h_sum + Q[k]);
            r[k] = r_new;
            z[k] = z_new;
            sum += z_new * r_new;
        }
        local_dot_znrn = sum * h1 * h2;
    }

    void local_decent_step_second(double& local_dot_App)
    {
        p.update_p(z, beta);
        apply_A(p, Ap);
        local_dot_App = dot(Ap, p);
    }

    double compute_local_J()
    {
        apply_A(Res, ARes);
        double sum = 0.0;
        const size_t total = Res.values.size();
#pragma omp parallel for reduction(+:sum) schedule(static)
        for (size_t k = 0; k < total; ++k)
        {
            sum += 0.5 * ARes[k] * Res[k] - B[k] * Res[k];
        }
        return sum * h1 * h2;
    }
};

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    if (argc < 6)
    {
        std::cerr << "Usage: " << argv[0]
                  << " M N tol maxIter nThreads\n";
        MPI_Finalize();
        return 1;
    }

    MPI_Comm comm = MPI_COMM_WORLD;
    MPI_Status status;

    int rank, process_count;
    MPI_Comm_size(comm, &process_count);
    MPI_Comm_rank(comm, &rank);

    int M = atoi(argv[1]);
    int N = atoi(argv[2]);
    double tol = atof(argv[3]);
    int maxIter = atoi(argv[4]);
    int nThreads = atoi(argv[5]);

    omp_set_num_threads(nThreads);

    Problem problem(comm, M, N);

    double t_build_start = MPI_Wtime();
    problem.buildSystem();
    double t_build_end = MPI_Wtime();

    MeshFunc w0(problem.x_dom_size, problem.y_dom_size);

    double t_solve_start = MPI_Wtime();
    double local_dots[2] = {0.0, 0.0};
    double global_dots[2] = {0.0, 0.0};

    problem.local_decent_init_first_step(w0, local_dots[0], local_dots[1]);
    MPI_Allreduce(local_dots, global_dots, 2, MPI_DOUBLE, MPI_SUM, comm);

    problem.dot_zr = global_dots[0];
    problem.alpha = global_dots[0] / global_dots[1];

    const size_t total_elems = problem.Res.values.size();
#pragma omp parallel for schedule(static)
    for (size_t k = 0; k < total_elems; ++k)
    {
        problem.Res[k] *= problem.alpha;
    }

    double local_J = problem.compute_local_J();
    MPI_Allreduce(&local_J, &problem.J, 1, MPI_DOUBLE, MPI_SUM, comm);

    int iters = 0;
    for (; iters < maxIter; ++iters)
    {
        double local_dot_znrn = 0.0, dot_znrn = 0.0;
        problem.local_decent_step_first(local_dot_znrn);
        MPI_Allreduce(&local_dot_znrn, &dot_znrn, 1, MPI_DOUBLE, MPI_SUM, comm);

        problem.beta = dot_znrn / problem.dot_zr;
        problem.dot_zr = dot_znrn;

        double local_dot_App = 0.0, dot_App = 0.0;
        problem.local_decent_step_second(local_dot_App);
        MPI_Allreduce(&local_dot_App, &dot_App, 1, MPI_DOUBLE, MPI_SUM, comm);

        problem.alpha = problem.dot_zr / dot_App;
        problem.Res.add_scaled(problem.alpha, problem.p);

        double J = 0.0;
        local_J = problem.compute_local_J();
        MPI_Allreduce(&local_J, &J, 1, MPI_DOUBLE, MPI_SUM, comm);

        if (J > problem.J) // Рестарт
        {
            problem.Res.add_scaled(-problem.alpha, problem.p);

            problem.local_decent_init_first_step(problem.Res, local_dots[0], local_dots[1]);
            MPI_Allreduce(local_dots, global_dots, 2, MPI_DOUBLE, MPI_SUM, comm);

            problem.dot_zr = global_dots[0];
            problem.alpha = global_dots[0] / global_dots[1];

#pragma omp parallel for schedule(static)
            for (size_t k = 0; k < total_elems; ++k)
            {
                problem.Res[k] *= problem.alpha;
            }

            local_J = problem.compute_local_J();
            MPI_Allreduce(&local_J, &problem.J, 1, MPI_DOUBLE, MPI_SUM, comm);
            continue;
        }
        else
        {
            problem.J = J;
        }

        double local_delta = problem.dot(problem.p, problem.p);
        double delta = 0.0;
        MPI_Allreduce(&local_delta, &delta, 1, MPI_DOUBLE, MPI_SUM, comm);

        double error = std::abs(problem.alpha) * std::sqrt(delta);
        if (error < tol)
        {
            ++iters;
            break;
        }
    }

    MPI_Barrier(comm);
    double t_solve_end = MPI_Wtime();
    double solve_time = t_solve_end - t_solve_start;

    if (rank)
    {
        int info_size = problem.x_dom_size * problem.y_dom_size;
        int config[4] = {problem.x_offset, problem.y_offset, problem.x_dom_size, problem.y_dom_size};

        MPI_Send(config, 4, MPI_INT, 0, 21, comm);
        MPI_Send(problem.Res.values.data(), info_size, MPI_DOUBLE, 0, 20, comm);

        MPI_Barrier(comm);
        MPI_Finalize();
        return 0;
    }

    // Дальше только главный процесс: аккумулируем решение
    MeshFunc Res(problem.M, problem.N);
    for (int j = 0; j < problem.y_dom_size; ++j)
    {
        for (int i = 0; i < problem.x_dom_size; ++i)
        {
            Res.value(i, j) = problem.Res.value(i, j);
        }
    }

    int max_info_size = (problem.x_dom_min_size + 1) * (problem.y_dom_min_size + 1);
    std::vector<double> dom_info(max_info_size, 0.0);
    int config[4] = {0, 0, 0, 0};

    for (int proc = 1; proc < process_count; ++proc)
    {
        MPI_Recv(config, 4, MPI_INT, proc, 21, comm, &status);
        int recv_size = config[2] * config[3];
        MPI_Recv(dom_info.data(), recv_size, MPI_DOUBLE, proc, 20, comm, &status);

        int x_off = config[0];
        int y_off = config[1];
        int x_sz = config[2];
        int y_sz = config[3];

        for (int j = 0; j < y_sz; ++j)
        {
            for (int i = 0; i < x_sz; ++i)
            {
                Res.value(x_off + i, y_off + j) = dom_info[i + x_sz * j];
            }
        }
    }

    MPI_Barrier(comm);

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "Grid: M=" << M << " N=" << N << "\n";
    std::cout << "Process count: " << process_count << "\n";
    std::cout << "Build time: " << (t_build_end - t_build_start) << " s\n";
    std::cout << "Iteration count: " << iters << "\n";
    std::cout << "Solve time: " << solve_time << " s\n";
    std::cout << "Minimization result: " << problem.J << "\n";

    MPI_Finalize();
    return 0;
}
