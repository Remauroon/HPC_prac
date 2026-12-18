// Computers.cpp : Этот файл содержит функцию "main". Здесь начинается и заканчивается выполнение программы.
//

#include <cmath>
#include <vector>
#include <iostream>
#include <iomanip>
#include <omp.h>
#include <stdlib.h>
#include <mpi.h>

struct Point
{
    double x;
    double y;

    Point(double x_ = 0, double y_ = 0)
    {
        x = x_;
        y = y_;
    }
};


struct MeshFunc
{
    int M, N;
    std::vector<double> values;

    MeshFunc(int M_ = 0, int N_ = 0)
    {
        M = M_;
        N = N_;
        values.assign(M * N, 0.0);
    }

    int idx(int i, int j)
    {
        return i + j * M;
    }

    double& operator[](int index)
    {
        return values[index];
    }

    double& value(int i, int j)
    {
        return values[idx(i, j)];
    }

    MeshFunc operator-(MeshFunc other) {
        MeshFunc res(M, N);
        for (int i = 0; i < M; ++i)
        {
            for (int j = 0; j < N; ++j)
            {
                res.value(i, j) = value(i, j) - other.value(i, j);
            }
        }
        return res;
    }

    MeshFunc operator+(MeshFunc other) {
        MeshFunc res(M, N);
        for (int i = 0; i < M; ++i)
        {
            for (int j = 0; j < N; ++j)
            {
                res.value(i, j) = value(i, j) + other.value(i, j);
            }
        }
        return res;
    }

    friend MeshFunc operator*(const double alpha, MeshFunc w);
};

MeshFunc operator*(const double alpha, MeshFunc w)
{
    MeshFunc res(w.M, w.N);
    for (int i = 0; i < w.M; ++i)
    {
        for (int j = 0; j < w.N; ++j)
        {
            res.value(i, j) = alpha * w.value(i, j);
        }
    }
    return res;
}

std::ostream& operator <<(std::ostream& os, MeshFunc& w)
{
    os << "\n";
    for (int i = 0; i < w.N; ++i)
    {
        for (int j = 0; j < w.N; ++j)
        {
            os << w.value(i, j) << " ";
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

    MeshFunc F, Q, B, r, z, p, Res;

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
        eps = 1 / (eps_ * eps_);
        A1 = A1_;
        B1 = B1_;
        A2 = A2_;
        B2 = B2_;

        h1 = (B1 - A1) / (M + 1);
        h2 = (B2 - A2) / (N + 1);
        h = std::max(h1, h2);
        scale = 1 / (h1 * h2);
        alpha = 0;
        beta = 0;
        J = 0;

        dot_zr = 0;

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

        top_buf.assign(x_dom_size, 0.0);
        bottom_buf.assign(x_dom_size, 0.0);
        left_buf.assign(y_dom_size, 0.0);
        right_buf.assign(y_dom_size, 0.0);

        top_info.assign(x_dom_size, 0.0);
        bottom_info.assign(x_dom_size, 0.0);
        left_info.assign(y_dom_size, 0.0);
        right_info.assign(y_dom_size, 0.0);
    }

    inline double f(Point a) // Правая часть уравнения Пуассона
    {
        return 1.0;
    }

    inline double phi(Point a) // Начальное условие
    {
        return sin(a.x + a.y);
    }

    inline bool isDomain(Point a) // Область D задаём функцией принадлежности
    {
        return (a.x > 0) && (a.y > 0) && ((a.y < 3 - 2 * a.x) || (a.x < 3 - 2 * a.y));
    }

    double left_line(double x)
    {
        return 3.0 - 2 * x;
    }

    double right_line(double x)
    {
        return 1.5 - 0.5 * x;
    }

    /*
    double Q(Point& a)
    {
        return isDomain(a) ? 0 : 1 / eps;
    }
    */

    /*
    double F(Point& a)
    {
        return isDomain(a) ? f(a) : 0;
    }
    */

    double dot(MeshFunc a, MeshFunc b)
    {
        double sum = 0.0;
        if (a.M != b.M || a.N != b.N)
        {
            std::cout << "Mesh functions' axes do not align.";
            exit(0);
        }
        for (long long k = 0; k < a.M * a.N; ++k)
        {
            sum += a[k] * b[k];
        }
        return sum * h1 * h2;
    }

    double x_i(int i)
    {
        return A1 + (i + 1) * h1;
    }

    double y_j(int j)
    {
        return A2 + (j + 1) * h2;
    }

    double S(Point bottom_left, Point top_right)
    {
        bottom_left = Point(std::max(0.0, bottom_left.x), std::max(0.0, bottom_left.y));
        if (top_right.x <= 0.0 || top_right.y <= 0.0 || (bottom_left.x > 0 && bottom_left.y > 0 && !isDomain(bottom_left))) // Прямоугольник полностью лежит в фиктивной области 
        {
            return 0.0;
        }
        if (isDomain(top_right)) // Обрубленный прямоугольник лежит внутри заданной области
        {
            return (top_right.y - bottom_left.y) * (top_right.x - bottom_left.x);
        }
        if (top_right.x <= 1.0) // Прямоугольник пересекает только левую линию
        {
            double y_left_line = left_line(bottom_left.x);
            if (y_left_line <= top_right.y) // Левая линяя пересекает левую грань прямоугольника
            {
                double x_left_line = right_line(bottom_left.y);
                if (x_left_line <= top_right.x) // Левая линия пересекает нижнюю грань прямоугольника
                {
                    return 0.5 * (y_left_line - bottom_left.y) * (x_left_line - bottom_left.x);
                }
                // Левая линяя пересекает правю грань прямоугольника
                return 0.5 * (y_left_line - left_line(top_right.x)) * (top_right.x - bottom_left.x) + (top_right.x - bottom_left.x) * (left_line(top_right.x) - bottom_left.y);
            }
            // Левая линия пересекает верхнюю грань прямоугольника
            double x_left_line = right_line(top_right.y);
            double x_end = right_line(bottom_left.y);
            if (x_end <= top_right.x) // Левая линяя пересекает нижнюю грань прямоугольника
            {
                return (x_left_line - bottom_left.x) * (top_right.y - bottom_left.y) + 0.5 * (top_right.y - bottom_left.y) * (x_end - x_left_line);
            }
            // Левая линяя пересекает правую грань прямоугольника
            return (x_left_line - bottom_left.x) * (top_right.y - bottom_left.y) + 0.5 * (top_right.x - x_left_line) * ((top_right.y - bottom_left.y) + left_line(top_right.x) - bottom_left.y);
        }
        if (bottom_left.x >= 1.0) // Прямоугольник пересекает только правую линию
        {
            double y_right_line = right_line(bottom_left.x);
            if (y_right_line <= top_right.y) // Левая линяя пересекает левую грань прямоугольника
            {
                double x_right_line = left_line(bottom_left.y);
                if (x_right_line <= top_right.x) // Левая линия пересекает нижнюю грань прямоугольника
                {
                    return 0.5 * (y_right_line - bottom_left.y) * (x_right_line - bottom_left.x);
                }
                // Левая линяя пересекает правю грань прямоугольника
                return 0.5 * (y_right_line - right_line(top_right.x)) * (top_right.x - bottom_left.x) + (top_right.x - bottom_left.x) * (right_line(top_right.x) - bottom_left.y);
            }
            // Левая линия пересекает верхнюю грань прямоугольника
            double x_right_line = left_line(top_right.y);
            double x_end = left_line(bottom_left.y);
            if (x_end <= top_right.x) // Левая линяя пересекает нижнюю грань прямоугольника
            {
                return (x_right_line - bottom_left.x) * (top_right.y - bottom_left.y) + 0.5 * (top_right.y - bottom_left.y) * (x_end - x_right_line);
            }
            // Левая линяя пересекает правую грань прямоугольника
            return (x_right_line - bottom_left.x) * (top_right.y - bottom_left.y) + 0.5 * (top_right.x - x_right_line) * ((top_right.y - bottom_left.y) + right_line(top_right.x) - bottom_left.y);
        }
        return S(bottom_left, Point(1.0, top_right.y)) + S(Point(1.0, bottom_left.y), top_right);
    }

    double Sij(int i, int j)
    {
        double cur_x = x_i(i);
        double cur_y = y_j(j);
        Point bottom_left(cur_x - h1 / 2, cur_y - h2 / 2);
        Point top_right(cur_x + h1 / 2, cur_y + h2 / 2);
        return S(bottom_left, top_right);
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
                p_x = process % x_dom_count; // номер домена по x
                p_y = process / x_dom_count; // номер домена по y

                x_dom_size = x_dom_min_size + (p_x < (M % x_dom_count));
                y_dom_size = y_dom_min_size + (p_y < (N % y_dom_count)); // домены большего размера будут сконцентрированы у начала координат

                x_offset = (x_dom_min_size + 1) * std::min(p_x, M % x_dom_count) + x_dom_min_size * std::max(p_x - M % x_dom_count, 0);
                y_offset = (y_dom_min_size + 1) * std::min(p_y, N % y_dom_count) + y_dom_min_size * std::max(p_y - N % y_dom_count, 0); // "начало координат" текущего домена

                return true;
            }
        }
        return false;
    }

    int process_number(int p_x, int p_y)
    {
        return p_y * x_dom_count + p_x;
    }

    /*
    i, j --- координаты на оригинальной сетке
    q, v --- локальные координаты в текущем домене
    i = q + offset_x, j = v + offset_y
    */

    void calculateF()
    {
        for (long long q = 0; q < x_dom_size; ++q)
        {
            for (long long v = 0; v < y_dom_size; ++v)
            {
                double cur_x = x_i(q + x_offset);
                double cur_y = y_j(v + y_offset);
                Point bottom_left(std::max(0.0, cur_x - h1 / 2), std::max(0.0, cur_y - h2 / 2));
                F.value(q, v) = scale * f(bottom_left) * Sij(q + x_offset, v + y_offset);
            }
        }
    }

    void calculateQ()
    {
        for (long long q = 0; q < x_dom_size; ++q)
        {
            for (long long v = 0; v < y_dom_size; ++v)
            {
                Q.value(q, v) = scale * (h1 * h2 - Sij(q + x_offset, v + y_offset)) * eps;
            }
        }
    }

    void calculateB()
    {
        for (long long q = 0; q < x_dom_size; ++q)
        {
            for (long long v = 0; v < y_dom_size; ++v)
            {
                B.value(q, v) = F.value(q, v) + Q.value(q, v) * phi(Point(x_i(q + x_offset), y_j(v + y_offset)));
            }
        }
    }

    MeshFunc D_inv(MeshFunc w) // w уже "обгрызанная"
    {
        MeshFunc res(w.M, w.N);
        double h_sum = 2 / (h1 * h1) + 2 / (h2 * h2);
        for (int q = 0; q < x_dom_size; ++q)
        {
            for (int v = 0; v < y_dom_size; ++v)
            {
                res.value(q, v) = w.value(q, v) / (h_sum + Q.value(q, v));
            }
        }
        return res;
    }

    void makeZero(double* arr, int size)
    {
        for (int i = 0; i < size; ++i)
        {
            arr[i] = 0.0;
        }
    }

    MeshFunc A(MeshFunc w) // w уже "обгрызанная"
    {
        MeshFunc res(w.M, w.N);
        MPI_Status status;
        MPI_Request req_left = MPI_REQUEST_NULL, req_right = MPI_REQUEST_NULL, req_top = MPI_REQUEST_NULL, req_bottom = MPI_REQUEST_NULL;

        // Сначала рассылаем акутальную информацию, затем получаем и используем в вычислениях

        if (p_x > 0) // слева есть процесс
        {
            for (int i = 0; i < y_dom_size; ++i)
            {
                left_info[i] = w.value(0, i);
            }
            MPI_Isend(&left_info[0], y_dom_size, MPI_DOUBLE, process_number(p_x - 1, p_y), 51, comm, &req_left);
        }


        if (p_x < x_dom_count - 1) // справа есть процесс
        {
            for (int i = 0; i < y_dom_size; ++i)
            {
                right_info[i] = w.value(x_dom_size - 1, i);
            }
            MPI_Isend(&right_info[0], y_dom_size, MPI_DOUBLE, process_number(p_x + 1, p_y), 52, comm, &req_right);
        }

        if (p_y > 0) // снизу есть процесс
        {
            for (int i = 0; i < x_dom_size; ++i)
            {
                bottom_info[i] = w.value(i, 0);
            }
            MPI_Isend(&bottom_info[0], x_dom_size, MPI_DOUBLE, process_number(p_x, p_y - 1), 53, comm, &req_bottom);
        }


        if (p_y < y_dom_count - 1) // сверху есть процесс
        {
            for (int i = 0; i < x_dom_size; ++i)
            {
                top_info[i] = w.value(i, y_dom_size - 1);
            }
            MPI_Isend(&top_info[0], x_dom_size, MPI_DOUBLE, process_number(p_x, p_y + 1), 54, comm, &req_top);
        }

        if (p_x < x_dom_count - 1) // справа есть процесс
        {
            MPI_Recv(&right_buf[0], y_dom_size, MPI_DOUBLE, process_number(p_x + 1, p_y), 51, comm, &status);
        }
        else {
            right_buf.assign(y_dom_size, 0.0);
        }

        if (p_x > 0) // слева есть процесс
        {
            MPI_Recv(&left_buf[0], y_dom_size, MPI_DOUBLE, process_number(p_x - 1, p_y), 52, comm, &status);
        }
        else {
            left_buf.assign(y_dom_size, 0.0);
        }

        if (p_y < y_dom_count - 1) // сверху есть процесс
        {
            MPI_Recv(&top_buf[0], x_dom_size, MPI_DOUBLE, process_number(p_x, p_y + 1), 53, comm, &status);
        }
        else {
            top_buf.assign(x_dom_size, 0.0);
        }

        if (p_y > 0) // снизу есть процесс
        {
            MPI_Recv(&bottom_buf[0], x_dom_size, MPI_DOUBLE, process_number(p_x, p_y - 1), 54, comm, &status);
        }
        else {
            bottom_buf.assign(x_dom_size, 0.0);
        }

        MPI_Wait(req_left, MPI_STATUS_IGNORE);
        MPI_Wait(req_bottom, MPI_STATUS_IGNORE);
        MPI_Wait(req_top, MPI_STATUS_IGNORE);
        MPI_Wait(req_right, MPI_STATUS_IGNORE);

        MPI_Barrier(comm);

        for (int q = 0; q < x_dom_size; ++q)
        {
            for (int v = 0; v < y_dom_size; ++v)
            {
                double wx = -2.0 * w.value(q, v) / h1;
                double wy = -2.0 * w.value(q, v) / h2;
                if (q > 0)
                {
                    wx += w.value(q - 1, v) / h1;
                }
                else { // слева пересылка или граница
                    wx += left_buf[v] / h1;
                }
                if (q < x_dom_size - 1)
                {
                    wx += w.value(q + 1, v) / h1;
                }
                else { // справа пересылка или граница
                    wx += right_buf[v] / h1;
                }
                if (v > 0)
                {
                    wy += w.value(q, v - 1) / h2;
                }
                else { // снизу пересылка или граница
                    wy += bottom_buf[q] / h2;
                }
                if (v < y_dom_size - 1)
                {
                    wy += w.value(q, v + 1) / h2;
                }
                else { // сверху пересылка или граница
                    wy += top_buf[q] / h2;
                }
                res.value(q, v) = -wx / h1 - wy / h2 + Q.value(q, v) * w.value(q, v);
            }
        }

        return res;
    }

    void decent_init(MeshFunc w0)
    {
        r = B - A(w0);
        z = D_inv(r);
        p = z;
        alpha = dot(z, r) / dot(A(p), p);
        Res = alpha * p;
        J = 0.5 * dot(A(Res), Res) - dot(B, Res);
    }

    void local_decent_init_first_step(MeshFunc w0, double& local_dot_zr, double& local_dot_App)
    {
        r = B - A(w0);
        z = D_inv(r);
        p = z;
        local_dot_zr = dot(z, r);
        local_dot_App = dot(A(p), p);
        Res = p;
    }

    MeshFunc decent_step()
    {
        MeshFunc r_next = r - alpha * A(p);
        MeshFunc z_next = D_inv(r_next);
        double beta = dot(z_next, r_next) / dot(z, r);
        z = z_next;
        r = r_next;
        p = z + beta * p;
        alpha = dot(z, r) / dot(A(p), p);
        MeshFunc Res_next = Res + alpha * p;
        double J_next = 0.5 * dot(A(Res_next), Res_next) - dot(B, Res_next);

        if (J_next > J)
        {
            decent_init(Res);
            return Res;
        }

        return Res_next;
    }

    void local_decent_step_first(double& local_dot_znrn)
    {
        MeshFunc r_next = r - alpha * A(p);
        MeshFunc z_next = D_inv(r_next);
        local_dot_znrn = dot(z_next, r_next);
        z = z_next;
        r = r_next;
    }

    void local_decent_step_second(double& local_dot_App)
    {
        p = z + beta * p;
        local_dot_App = dot(A(p), p);
    }
};

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    if (argc < 5) {
        std::cerr << "Usage: " << argv[0]
            << " M N tol maxIter\n";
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

    Problem problem(comm, M, N);

    double t_build_start = MPI_Wtime();
    problem.calculateF();
    //std::cout << problem.F;
    problem.calculateQ();
    //std::cout << problem.Q;
    problem.calculateB();
    double t_build_end = MPI_Wtime();

    MeshFunc w0(problem.x_dom_size, problem.y_dom_size);

    double t_solve_start = MPI_Wtime();
    double local_dot_zr = 0, local_dot_App = 0;
    problem.local_decent_init_first_step(w0, local_dot_zr, local_dot_App);
    MPI_Barrier(comm);
    double dot_zr = local_dot_zr;
    double dot_App = local_dot_App;
    MPI_Reduce(&local_dot_zr, &dot_zr, 1, MPI_DOUBLE, MPI_SUM, 0, comm);
    MPI_Reduce(&local_dot_App, &dot_App, 1, MPI_DOUBLE, MPI_SUM, 0, comm);
    if (rank == 0)
    {
        double alpha = dot_zr / dot_App;
        //std::cout << alpha << "\n";

        problem.alpha = alpha;
        problem.dot_zr = dot_zr;
        problem.Res = alpha * problem.Res;
        for (int i = 1; i < process_count; ++i)
        {
            MPI_Send(&alpha, 1, MPI_DOUBLE, i, 78, comm);
            MPI_Send(&dot_zr, 1, MPI_DOUBLE, i, 79, comm);
        }
    }
    else {
        double alpha = 1, dot_zr = 1;
        MPI_Recv(&alpha, 1, MPI_DOUBLE, 0, 78, comm, &status);
        problem.alpha = alpha;
        problem.Res = alpha * problem.Res;
        MPI_Recv(&dot_zr, 1, MPI_DOUBLE, 0, 79, comm, &status);
        problem.dot_zr = dot_zr;
    }
    MPI_Barrier(comm);
    double local_J = 0.5 * problem.dot(problem.A(problem.Res), problem.Res) - problem.dot(problem.B, problem.Res);
    double J = local_J;
    MPI_Reduce(&local_J, &J, 1, MPI_DOUBLE, MPI_SUM, 0, comm);
    if (rank == 0)
    {
        problem.J = J;
        for (int i = 1; i < process_count; ++i)
        {
            MPI_Send(&J, 1, MPI_DOUBLE, i, 85, comm);
        }
    }
    else {
        MPI_Recv(&J, 1, MPI_DOUBLE, 0, 85, comm, &status);
        problem.J = J;
    }
    MPI_Barrier(comm);

    int iters = 0;
    double local_dot_znrn = 0;
    double dot_znrn = 0;
    for (; iters < maxIter; ++iters)
    {
        problem.local_decent_step_first(local_dot_znrn);
        MPI_Barrier(comm);
        dot_znrn = local_dot_znrn;
        MPI_Reduce(&local_dot_znrn, &dot_znrn, 1, MPI_DOUBLE, MPI_SUM, 0, comm);
        if (rank == 0)
        {
            double beta = dot_znrn / problem.dot_zr;
            //std::cout << beta << "\n";
            problem.beta = beta;
            problem.dot_zr = dot_znrn;
            
            for (int i = 1; i < process_count; ++i)
            {
                MPI_Send(&beta, 1, MPI_DOUBLE, i, 80, comm);
                MPI_Send(&dot_znrn, 1, MPI_DOUBLE, i, 81, comm);
            }
        }
        else {
            double beta = 1, dot_zr = 1;
            MPI_Recv(&beta, 1, MPI_DOUBLE, 0, 80, comm, &status);
            problem.beta = beta;
            MPI_Recv(&dot_zr, 1, MPI_DOUBLE, 0, 81, comm, &status);
            problem.dot_zr = dot_zr;
        }
        MPI_Barrier(comm);
        problem.local_decent_step_second(local_dot_App);
        MPI_Barrier(comm);
        dot_App = local_dot_App;
        //std::cout << dot_App << "\n";
        MPI_Reduce(&local_dot_App, &dot_App, 1, MPI_DOUBLE, MPI_SUM, 0, comm);
        //std::cout << dot_App << "\n";
        if (rank == 0)
        {
            double alpha = problem.dot_zr / dot_App;
            problem.alpha = alpha;
            //std::cout << alpha << "\n";

            for (int i = 1; i < process_count; ++i)
            {
                MPI_Send(&alpha, 1, MPI_DOUBLE, i, 82, comm);
            }
            problem.Res = problem.Res + alpha * problem.p;
        }
        else {
            double alpha = 1;
            MPI_Recv(&alpha, 1, MPI_DOUBLE, 0, 82, comm, &status);
            problem.alpha = alpha;
            problem.Res = problem.Res + alpha * problem.p;
        }
        MPI_Barrier(comm);

        local_J = 0.5 * problem.dot(problem.A(problem.Res), problem.Res) - problem.dot(problem.B, problem.Res);
        J = local_J;
        MPI_Reduce(&local_J, &J, 1, MPI_DOUBLE, MPI_SUM, 0, comm);
        if (rank == 0)
        {
            for (int i = 1; i < process_count; ++i)
            {
                MPI_Send(&J, 1, MPI_DOUBLE, i, 95, comm);
            }
        }
        else {
            MPI_Recv(&J, 1, MPI_DOUBLE, 0, 95, comm, &status);
        }
        MPI_Barrier(comm);
       
        if (J > problem.J) // заново
        {
            local_dot_zr = 0, local_dot_App = 0;
            problem.local_decent_init_first_step(problem.Res - problem.alpha * problem.p, local_dot_zr, local_dot_App);
            MPI_Barrier(comm);
            dot_zr = local_dot_zr;
            dot_App = local_dot_App;
            MPI_Reduce(&local_dot_zr, &dot_zr, 1, MPI_DOUBLE, MPI_SUM, 0, comm);
            MPI_Reduce(&local_dot_App, &dot_App, 1, MPI_DOUBLE, MPI_SUM, 0, comm);
            if (rank == 0)
            {
                double alpha = dot_zr / dot_App;

                problem.alpha = alpha;
                problem.dot_zr = dot_zr;
                problem.Res = alpha * problem.Res;
                for (int i = 1; i < process_count; ++i)
                {
                    MPI_Send(&alpha, 1, MPI_DOUBLE, i, 98, comm);
                    MPI_Send(&dot_zr, 1, MPI_DOUBLE, i, 99, comm);
                }
            }
            else {
                double alpha = 1, dot_zr = 1;
                MPI_Recv(&alpha, 1, MPI_DOUBLE, 0, 98, comm, &status);
                problem.alpha = alpha;
                problem.Res = alpha * problem.Res;
                MPI_Recv(&dot_zr, 1, MPI_DOUBLE, 0, 99, comm, &status);
                problem.dot_zr = dot_zr;
            }
            MPI_Barrier(comm);
            double local_J = 0.5 * problem.dot(problem.A(problem.Res), problem.Res) - problem.dot(problem.B, problem.Res);
            double J = local_J;
            MPI_Reduce(&local_J, &J, 1, MPI_DOUBLE, MPI_SUM, 0, comm);
            if (rank == 0)
            {
                problem.J = J;
                for (int i = 1; i < process_count; ++i)
                {
                    MPI_Send(&J, 1, MPI_DOUBLE, i, 45, comm);
                }
            }
            else {
                MPI_Recv(&J, 1, MPI_DOUBLE, 0, 45, comm, &status);
                problem.J = J;
            }
            MPI_Barrier(comm);
            continue;
        }
        else {
            problem.J = J;
        }

        double local_delta = problem.dot(problem.p, problem.p);
        double delta = local_delta;
        //std::cout << delta << "\n";
        MPI_Reduce(&local_delta, &delta, 1, MPI_DOUBLE, MPI_SUM, 0, comm);
        if (rank == 0)
        {
            double error = problem.alpha * sqrt(delta);
            for (int i = 1; i < process_count; ++i)
            {
                MPI_Send(&error, 1, MPI_DOUBLE, i, 21, comm);
            }
            if (error < tol)
            {
                ++iters;
                break;
            }
        }
        else {
            double error = tol;
            MPI_Recv(&error, 1, MPI_DOUBLE, 0, 21, comm, &status);
            if (error < tol)
            {
                ++iters;
                break;
            }
        }
    }
    MPI_Barrier(comm);

    double t_solve_end = MPI_Wtime();

    double solve_time = t_solve_end - t_solve_start;

    if (rank)
    {
        int info_size = problem.x_dom_size * problem.y_dom_size;
        std::vector<double> dom_info(info_size, 0.0);
        std::vector<int> config(4, 0);
        config[0] = problem.x_offset;
        config[1] = problem.y_offset;
        config[2] = problem.x_dom_size;
        config[3] = problem.y_dom_size;
        for (int i = 0; i < info_size; ++i)
        {
            dom_info[i] = problem.Res.value(i % problem.x_dom_size, i / problem.x_dom_size);
        }
        MPI_Send(&config[0], 4, MPI_INT, 0, 21, comm);
        MPI_Send(&dom_info[0], info_size, MPI_DOUBLE, 0, 20, comm);

        MPI_Barrier(comm);

        MPI_Finalize();

        return 0;
    }

    // дальше только главный процесс, аккумулируем решение


    MeshFunc Res(problem.M, problem.N);
    for (int i = 0; i < problem.x_dom_size; ++i)
    {
        for (int j = 0; j < problem.y_dom_size; ++j)
        {
            Res.value(i, j) = problem.Res.value(i, j);
        }
    }
    int info_size = (problem.x_dom_min_size + 1) * (problem.y_dom_min_size + 1);
    std::vector<double> dom_info(info_size, 0.0);
    std::vector<int> config(4, 0);

    for (int i = 1; i < process_count; ++i)
    {
        MPI_Recv(&config[0], 4, MPI_INT, i, 21, comm, &status);
        MPI_Recv(&dom_info[0], info_size, MPI_DOUBLE, i, 20, comm, &status);
        problem.x_offset = config[0];
        problem.y_offset = config[1];
        problem.x_dom_size = config[2];
        problem.y_dom_size = config[3];
        for (int i = 0; i < problem.x_dom_size; ++i)
        {
            for (int j = 0; j < problem.y_dom_size; ++j)
            {
                Res.value(problem.x_offset + i, problem.y_offset + j) = dom_info[i + problem.x_dom_size * j];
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
