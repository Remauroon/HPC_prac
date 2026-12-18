// Computers.cpp : Этот файл содержит функцию "main". Здесь начинается и заканчивается выполнение программы.
//

#include <cmath>
#include <vector>
#include <iostream>
#include <iomanip>
#include <omp.h>
#include <stdlib.h>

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
        return M * i + j;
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
#pragma omp parallel for collapse(2)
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
#pragma omp parallel for collapse(2)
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
#pragma omp parallel for collapse(2)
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
    double A1, B1, A2, B2, h1, h2, h, eps, scale, alpha, J;

    MeshFunc F, Q, B, r, z, p, Res;


    Problem(int M_, int N_, double eps_ = 0.0001, double A1_ = 0.0, double B1_ = 3.0, double A2_ = 0.0, double B2_ = 3.0)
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
        J = 0;

        Q = MeshFunc(M, N);
        F = MeshFunc(M, N);
        B = MeshFunc(M, N);
        r = MeshFunc(M, N);
        z = MeshFunc(M, N);
        p = MeshFunc(M, N);
        Res = MeshFunc(M, N);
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
#pragma omp parallel for reduction(+:sum)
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

    void calculateF()
    {
#pragma omp parallel for collapse(2)
        for (long long i = 0; i < M; ++i)
        {
            for (long long j = 0; j < N; ++j)
            {
                double cur_x = x_i(i);
                double cur_y = y_j(j);
                Point bottom_left(std::max(0.0, cur_x - h1 / 2), std::max(0.0, cur_y - h2 / 2));
                F.value(i, j) = scale * f(bottom_left) * Sij(i, j);
            }
        }
    }

    void calculateQ()
    {
#pragma omp parallel for collapse(2)
        for (long long i = 0; i < M; ++i)
        {
            for (long long j = 0; j < N; ++j)
            {
                Q.value(i, j) = scale * (h1 * h2 - Sij(i, j)) * eps;
            }
        }
    }

    void calculateB()
    {
#pragma omp parallel for collapse(2)
        for (long long i = 0; i < M; ++i)
        {
            for (long long j = 0; j < N; ++j)
            {
                B.value(i, j) = F.value(i, j) + Q.value(i, j) * phi(Point(x_i(i), y_j(j)));
            }
        }
    }

    MeshFunc D_inv(MeshFunc w)
    {
        MeshFunc res(w.M, w.N);
        double h_sum = 2 / (h1 * h1) + 2 / (h2 * h2);
#pragma omp parallel for collapse(2)
        for (int i = 0; i < M; ++i)
        {
            for (int j = 0; j < N; ++j)
            {
                res.value(i, j) = w.value(i, j) / (h_sum + Q.value(i, j));
            }
        }
        return res;
    }

    MeshFunc A(MeshFunc w)
    {
        MeshFunc res(w.M, w.N);
#pragma omp parallel for collapse(2)
        for (int i = 0; i < M; ++i)
        {
            for (int j = 0; j < N; ++j)
            {
                double wx = -2.0 * w.value(i, j) / h1;
                double wy = -2.0 * w.value(i, j) / h2;
                if (i > 0)
                {
                    wx += w.value(i - 1, j) / h1;
                }
                if (i < M - 1)
                {
                    wx += w.value(i + 1, j) / h1;
                }
                if (j > 0)
                {
                    wy += w.value(i, j - 1) / h2;
                }
                if (j < N - 1)
                {
                    wy += w.value(i, j + 1) / h2;
                }
                res.value(i, j) = -wx / h1 - wy / h2 + Q.value(i, j) * w.value(i, j);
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

    MeshFunc decent_step()
    {
        MeshFunc r_next = r - alpha * A(p);
        MeshFunc z_next = D_inv(r_next);
        double beta = dot(z_next, r_next) / dot(z, r);
        z = z_next;
        r = r_next;
        p= z + beta * p;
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
};

int main(int argc, char** argv)
{
    int M, N, maxIter, nThreads;
    double tol;
    if (argc < 6) {
        M = 80;
	N = 80;
	tol = 0.001;
	maxIter = 1000;
	nThreads = 16;
    } else {
        M = atoi(argv[1]);
        N = atoi(argv[2]);
        tol = atof(argv[3]);
        maxIter = atoi(argv[4]);
        nThreads = atoi(argv[5]);
    }

    omp_set_num_threads(nThreads);

    Problem problem(M, N);

    double t_build_start = omp_get_wtime();
    problem.calculateF();
    //std::cout << problem.F;
    problem.calculateQ();
    //std::cout << problem.Q;
    problem.calculateB();
    double t_build_end = omp_get_wtime();

    MeshFunc w0(M, N);

    double t_solve_start = omp_get_wtime();
    problem.decent_init(w0);
    MeshFunc Res_next, delta;
    int iters = 0;
    for (; iters < maxIter; ++iters)
    {
        Res_next = problem.decent_step();
        delta = Res_next - problem.Res;
        problem.Res = Res_next;
        double error = sqrt(problem.dot(delta, delta));
        if (error < tol)
        {
            ++iters;
            break;
        }
    }
    double t_solve_end = omp_get_wtime();

    double solve_time = t_solve_end - t_solve_start;

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "Grid: M=" << M << " N=" << N << "\n";
    std::cout << "Threads: " << nThreads << "\n";
    std::cout << "Build time: " << (t_build_end - t_build_start) << " s\n";
    std::cout << "Iteration count: " << iters << "\n";
    std::cout << "Solve time: " << solve_time << " s\n";

    // Можно вывести максимум |w| на сетке как грубую характеристику решения
    std::cout << "Minimization result:" << problem.J << "\n";

    return 0;
}
