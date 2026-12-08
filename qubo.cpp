// Сравнение двух способов хранить матрицу QUBO (плотный массив и CSR).
// Алгоритмы (отжиг и tabu search) одинаковые, меняется только структура данных.
// Сборка: g++ -O3 -march=native -std=c++17 qubo.cpp -o qubo.exe
// Запуск Windows: .\qubo.exe 500000 5 2500 (шаги, число запусков, макс. n)
// Формулы:
// E(x) = сумма Qii*xi + сумма по i<j Qij*xi*xj
// h_i = Qii + сумма по j Qij*xj (локальное поле бита i)
// dE_i = (1 - 2*xi) * h_i (на сколько изменится E, если перевернуть бит i)
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
using namespace std;

// Задача хранится так: матрица a (n*n, симметричная, на диагонали нули) и отдельно вектор diag.
// Берём целые числа в double, , чтобы суммы сходились точно и траектории Dense и CSR совпадали бит в бит.
struct Gen { int n; vector<double> diag, a; long long nnz = 0; };

// Генератор случайной задачи: n переменных, p - доля ненулевых элементов вне диагонали.
Gen generate(int n, double p, unsigned seed) {
    mt19937 rng(seed);
    uniform_real_distribution<double> prob(0, 1);
    uniform_int_distribution<int> val(-100, 100);
    Gen g{n, vector<double>(n), vector<double>((size_t)n * n, 0.0)};
    for (int i = 0; i < n; i++) {
        g.diag[i] = val(rng);
        for (int j = i + 1; j < n; j++)
            if (prob(rng) < p) {
                int v = val(rng);
                if (v == 0) continue;
                g.a[(size_t)i * n + j] = g.a[(size_t)j * n + i] = v;
                g.nnz += 2;
            }
    }
    return g;
}

// Две структуры хранения. Обе умеют обновлять локальные поля h[j] += sg * Qij
struct Dense {
    const Gen& g;
    explicit Dense(const Gen& g) : g(g) {}
    void update(int i, double sg, double* __restrict h) const {
        const double* __restrict r = &g.a[(size_t)i * g.n];
        for (int j = 0; j < g.n; j++) h[j] += sg * r[j];
    }
    size_t bytes() const { return sizeof(double) * ((size_t)g.n * g.n + g.n); }
};

struct Csr {
    const Gen& g;
    vector<int> ptr, col;
    vector<double> val;
    explicit Csr(const Gen& g) : g(g), ptr(g.n + 1, 0) {
        for (int i = 0; i < g.n; i++) {
            for (int j = 0; j < g.n; j++) {
                double v = g.a[(size_t)i * g.n + j];
                if (v != 0) { col.push_back(j); val.push_back(v); }
            }
            ptr[i + 1] = (int)col.size();
        }
    }
    void update(int i, double sg, double* h) const {
        for (int k = ptr[i]; k < ptr[i + 1]; k++) h[col[k]] += sg * val[k];   // только ненулевые элементы (deg штук), но индекс столбца берём из col
    }
    size_t bytes() const { return sizeof(int) * (ptr.size() + col.size()) + sizeof(double) * (val.size() + g.n); }
};

// Алгоритмы
struct Res { double best, e; vector<char> x; };

template <class M> struct State {
    const M& m; int n;
    vector<char> x; vector<double> h; double e = 0;
    State(const M& m, mt19937_64& rng) : m(m), n(m.g.n), x(n, 0), h(m.g.diag) {
        for (int i = 0; i < n; i++) if (rng() & 1) flip(i, delta(i));   // случайное начальное решение
    }
    double delta(int i) const { return (1 - 2 * x[i]) * h[i]; }
    void flip(int i, double d) { e += d; x[i] ^= 1; m.update(i, x[i] ? 1.0 : -1.0, h.data()); }
};

// Имитация отжига: на каждом шаге выбираем случайный бит и решаем, переворачивать ли его.
template <class M> Res sa(const M& m, long long steps, unsigned seed) {
    mt19937_64 rng(seed);
    uniform_real_distribution<double> u(0, 1);
    State<M> s(m, rng);
    double best = s.e, T = 0;
    for (int i = 0; i < s.n; i++) T += fabs(s.h[i]);
    T = max(T / s.n, 1.0);
    const double alpha = pow(1e-3, 1.0 / steps);
    for (long long t = 0; t < steps; t++, T *= alpha) {
        int i = rng() % s.n;
        double d = s.delta(i);
        if (d <= 0 || u(rng) < exp(-d / T)) { s.flip(i, d); best = min(best, s.e); }
    }
    return {best, s.e, s.x};
}

// Поиск с запретами
template <class M> Res tabu(const M& m, long long iters, unsigned seed) {
    mt19937_64 rng(seed);
    State<M> s(m, rng);
    vector<long long> until(s.n, 0);
    double best = s.e;
    for (long long it = 1; it <= iters; it++) {
        int bi = -1; double bd = 1e300;
        for (int i = 0; i < s.n; i++) {
            double d = s.delta(i);
            if ((until[i] < it || s.e + d < best) && d < bd) { bd = d; bi = i; }
        }
        if (bi < 0) continue;
        s.flip(bi, bd);
        until[bi] = it + 10 + rng() % 10;
        best = min(best, s.e);
    }
    return {best, s.e, s.x};
}

// Проверка
// Считаем энергию заново с нуля. Она должна совпасть с той, что накопили по приращениям
double energy(const Gen& g, const vector<char>& x) {
    double e = 0;
    for (int i = 0; i < g.n; i++) {
        if (!x[i]) continue;
        e += g.diag[i];
        for (int j = i + 1; j < g.n; j++) if (x[j]) e += g.a[(size_t)i * g.n + j];
    }
    return e;
}

template <class F> void bench(const Gen& g, const char* alg, const char* name, size_t bytes, int runs, F f,
                              vector<double>& bests) {
    vector<double> t;
    bests.clear();
    for (int r = 0; r < runs; r++) {
        auto t0 = chrono::steady_clock::now();
        Res res = f(1000 + r);
        t.push_back(chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count());
        assert(fabs(res.e - energy(g, res.x)) < 1e-6);
        bests.push_back(res.best);
    }
    double mean = 0, sd = 0, bm = 0;
    for (double v : t) mean += v / runs;
    for (double v : t) sd += (v - mean) * (v - mean) / max(runs - 1, 1);
    for (double v : bests) bm += v / runs;
    printf("%d,%.2f,%lld,%s,%s,%zu,%.2f,%.2f,%.1f\n", g.n, (double)g.nnz / ((double)g.n * (g.n - 1)), g.nnz, alg, name,
           bytes, mean, sqrt(sd), bm);
    fflush(stdout);
}

int main(int argc, char** argv) {
    long long steps = argc > 1 ? atoll(argv[1]) : 1000000;
    int runs = argc > 2 ? atoi(argv[2]) : 5;
    int maxN = argc > 3 ? atoi(argv[3]) : 2500;
    printf("n,density,nnz,alg,struct,bytes,time_ms_mean,time_ms_std,best_energy_mean\n");
    for (int n : {500, 1000, 2500, 5000}) {
        if (n > maxN) break;
        for (double p : {0.01, 0.05, 0.1, 0.25, 0.5, 1.0}) {
            Gen g = generate(n, p, 42);
            Dense d(g);
            Csr c(g);
            vector<double> bd, bc;
            long long tabuIters = steps / 50;   // в tabu на каждой итерации перебираем все n битов, поэтому итераций делаем меньше
            bench(g, "sa", "dense", d.bytes(), runs, [&](unsigned s) { return sa(d, steps, s); }, bd);
            bench(g, "sa", "csr", c.bytes(), runs, [&](unsigned s) { return sa(c, steps, s); }, bc);
            assert(bd == bc);   // при одном seed обе структуры должны найти одинаковый результат
            bench(g, "tabu", "dense", d.bytes(), runs, [&](unsigned s) { return tabu(d, tabuIters, s); }, bd);
            bench(g, "tabu", "csr", c.bytes(), runs, [&](unsigned s) { return tabu(c, tabuIters, s); }, bc);
            assert(bd == bc);
        }
    }
}