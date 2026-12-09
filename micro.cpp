// Измеряем только цикл обновления полей h,без отжига и без tabu. Смотрим, сколько нс уходит на один элемент.
// Сборка с векторизацией: g++ -O3 -march=native -std=c++17 micro.cpp -o micro.exe
// Сборка без векторизации: g++ -O3 -march=native -std=c++17 -fno-tree-vectorize micro.cpp -o micro_novec.exe
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>
using namespace std;
using Clk = chrono::steady_clock;
int main() {
    double sink = 0;
    mt19937 rng(1);
    uniform_real_distribution<double> u(0, 1);
    const double budget = 3e8;
    printf("struct,n,density,ns_per_element,ns_per_call\n");
    for (int n : {500, 1000, 2500, 5000}) {
        vector<double> a((size_t)n * n), h(n, 0.0);
        for (auto& x : a) x = (u(rng) < 0.5 ? 1.0 : -1.0);
        // Dense: строки берём в случайном порядке, как это делает отжиг
        long calls = (long)(budget / n);
        vector<int> idx(calls); for (auto& i : idx) i = rng() % n;
        auto t0 = Clk::now(); double sg = 1;
        for (long c = 0; c < calls; c++, sg = -sg) {
            const double* __restrict r = &a[(size_t)idx[c] * n]; double* __restrict hh = h.data();
            for (int j = 0; j < n; j++) hh[j] += sg * r[j];
        }
        double dt = chrono::duration<double, nano>(Clk::now() - t0).count();
        printf("dense,%d,1.00,%.3f,%.1f\n", n, dt / (calls * (double)n), dt / calls);
        if (n != 2500) { sink += h[0]; continue; }
        // CSR меряем только для n = 2500 при разных плотностях
        for (double d : {0.01, 0.05, 0.1, 0.25, 0.5, 1.0}) {
            vector<int> ptr(n + 1, 0), col; vector<double> val;
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) if (u(rng) < d) { col.push_back(j); val.push_back(1.0); }
                ptr[i + 1] = col.size();
            }
            double avg = (double)col.size() / n;
            long cc = (long)(budget / avg);
            vector<int> id2(cc); for (auto& i : id2) i = rng() % n;
            fill(h.begin(), h.end(), 0.0); sg = 1;
            auto t1 = Clk::now();
            for (long c = 0; c < cc; c++, sg = -sg) {
                int i = id2[c];
                for (int k = ptr[i]; k < ptr[i + 1]; k++) h[col[k]] += sg * val[k];
            }
            double d2 = chrono::duration<double, nano>(Clk::now() - t1).count();
            sink += h[0];
            printf("csr,%d,%.2f,%.3f,%.1f\n", n, d, d2 / (cc * avg), d2 / cc);
        }
    }
    fprintf(stderr, "checksum %g\n", sink);
}
