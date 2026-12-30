#include "bezier.h"

#include <cuda_runtime.h>

constexpr int pcrSharedThreads = 256;

// Single-block PCR in shared memory (used when n <= pcrSharedThreads).
__global__ void pcrSharedKernel(const float* aIn, const float* bIn, const float* cIn, const float* dIn,
                                float* xOut, int n)
{
    __shared__ float sa0[pcrSharedThreads], sb0[pcrSharedThreads], sc0[pcrSharedThreads], sd0[pcrSharedThreads];
    __shared__ float sa1[pcrSharedThreads], sb1[pcrSharedThreads], sc1[pcrSharedThreads], sd1[pcrSharedThreads];

    int i = threadIdx.x;
    if (i < n) {
        sa0[i] = aIn[i];
        sb0[i] = bIn[i];
        sc0[i] = cIn[i];
        sd0[i] = dIn[i];
    }
    __syncthreads();

    float *a = sa0, *b = sb0, *c = sc0, *d = sd0;
    float *aOut = sa1, *bOut = sb1, *cOut = sc1, *dOut = sd1;

    for (int stride = 1; stride < n; stride *= 2) {
        if (i < n) {
            float newA = 0.0f;
            float newB = b[i];
            float newC = 0.0f;
            float newD = d[i];

            int left = i - stride;
            if (left >= 0) {
                float alpha = a[i] / b[left];
                newA = -alpha * a[left];
                newB -= alpha * c[left];
                newD -= alpha * d[left];
            }

            int right = i + stride;
            if (right < n) {
                float beta = c[i] / b[right];
                newC = -beta * c[right];
                newB -= beta * a[right];
                newD -= beta * d[right];
            }

            aOut[i] = newA;
            bOut[i] = newB;
            cOut[i] = newC;
            dOut[i] = newD;
        }
        __syncthreads();

        float* tmp;
        tmp = a; a = aOut; aOut = tmp;
        tmp = b; b = bOut; bOut = tmp;
        tmp = c; c = cOut; cOut = tmp;
        tmp = d; d = dOut; dOut = tmp;
    }

    if (i < n) xOut[i] = d[i] / b[i];
}

// Parallel Cyclic Reduction (PCR) step for an open tridiagonal system.
// Each thread updates one row by eliminating the unknowns at i - stride and i + stride.
__global__ void pcrStepKernel(const float* aIn, const float* bIn, const float* cIn, const float* dIn,
                              float* aOut, float* bOut, float* cOut, float* dOut,
                              int n, int stride)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float a = aIn[i];
    float b = bIn[i];
    float c = cIn[i];
    float d = dIn[i];

    float newA = 0.0f;
    float newB = b;
    float newC = 0.0f;
    float newD = d;

    int left = i - stride;
    if (left >= 0) {
        float alpha = a / bIn[left];
        newA = -alpha * aIn[left];
        newB -= alpha * cIn[left];
        newD -= alpha * dIn[left];
    }

    int right = i + stride;
    if (right < n) {
        float beta = c / bIn[right];
        newC = -beta * cIn[right];
        newB -= beta * aIn[right];
        newD -= beta * dIn[right];
    }

    aOut[i] = newA;
    bOut[i] = newB;
    cOut[i] = newC;
    dOut[i] = newD;
}

__global__ void divideKernel(const float* d, const float* b, float* x, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = d[i] / b[i];
}

// Solves an open tridiagonal system A * x = rhs on the GPU using PCR.
static std::vector<float> solveTridiagonalGpu(const std::vector<float>& a,
                                              const std::vector<float>& b,
                                              const std::vector<float>& c,
                                              const std::vector<float>& rhs)
{
    int n = static_cast<int>(b.size());
    size_t bytes = n * sizeof(float);

    float *da0, *db0, *dc0, *dd0;
    cudaMalloc(&da0, bytes); cudaMalloc(&db0, bytes); cudaMalloc(&dc0, bytes); cudaMalloc(&dd0, bytes);

    cudaMemcpy(da0, a.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(db0, b.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dc0, c.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dd0, rhs.data(), bytes, cudaMemcpyHostToDevice);

    std::vector<float> result(n);
    if (n <= pcrSharedThreads) {
        pcrSharedKernel<<<1, pcrSharedThreads>>>(da0, db0, dc0, dd0, dd0, n);
        cudaMemcpy(result.data(), dd0, bytes, cudaMemcpyDeviceToHost);
    } else {
        float *da1, *db1, *dc1, *dd1;
        cudaMalloc(&da1, bytes); cudaMalloc(&db1, bytes); cudaMalloc(&dc1, bytes); cudaMalloc(&dd1, bytes);

        int threads = 256;
        int blocks = ((n - 1) / threads) + 1;

        for (int stride = 1; stride < n; stride *= 2) {
            pcrStepKernel<<<blocks, threads>>>(da0, db0, dc0, dd0, da1, db1, dc1, dd1, n, stride);
            float* tmp;
            tmp = da0; da0 = da1; da1 = tmp;
            tmp = db0; db0 = db1; db1 = tmp;
            tmp = dc0; dc0 = dc1; dc1 = tmp;
            tmp = dd0; dd0 = dd1; dd1 = tmp;
        }

        divideKernel<<<blocks, threads>>>(dd0, db0, dd1, n);
        cudaMemcpy(result.data(), dd1, bytes, cudaMemcpyDeviceToHost);

        cudaFree(da1); cudaFree(db1); cudaFree(dc1); cudaFree(dd1);
    }

    cudaFree(da0); cudaFree(db0); cudaFree(dc0); cudaFree(dd0);
    return result;
}

// Solves cyclic tridiagonal system (1, 4, 1) with wrap-around via Sherman-Morrison
// reduced to two open tridiagonal systems solved on the GPU with PCR.
static std::vector<float> solveCyclicGpu(const std::vector<float>& rhs)
{
    int n = static_cast<int>(rhs.size());
    std::vector<float> a(n, 1.0f), b(n, 4.0f), c(n, 1.0f), u(n, 0.0f);

    float gamma = -4.0f;
    a[0] = 0.0f;
    c[n - 1] = 0.0f;
    b[0] -= gamma;
    b[n - 1] -= 1.0f / gamma;
    u[0] = gamma;
    u[n - 1] = 1.0f;

    std::vector<float> y = solveTridiagonalGpu(a, b, c, rhs);
    std::vector<float> z = solveTridiagonalGpu(a, b, c, u);

    float vy = y[0] + y[n - 1] / gamma;
    float vz = z[0] + z[n - 1] / gamma;
    float factor = vy / (1.0f + vz);

    std::vector<float> x(n);
    for (int i = 0; i < n; ++i) {
        x[i] = y[i] - factor * z[i];
    }
    return x;
}

static void appendOpenChain(const Chain& chain, std::vector<CubicBezier>& out)
{
    int m = static_cast<int>(chain.points.size());
    if (m < 2) return;

    int n = m - 1;
    if (n == 1) {
        Point p0 = chain.points[0];
        Point p1 = chain.points[1];
        Point c1 = {(2.0f * p0.x + p1.x) / 3.0f, (2.0f * p0.y + p1.y) / 3.0f};
        Point c2 = {(p0.x + 2.0f * p1.x) / 3.0f, (p0.y + 2.0f * p1.y) / 3.0f};
        out.push_back({p0, c1, c2, p1, chain.level});
        return;
    }

    std::vector<float> a(n, 1.0f), b(n, 4.0f), c(n, 1.0f);
    std::vector<float> rx(n), ry(n);

    a[0] = 0.0f;
    b[0] = 2.0f;
    c[0] = 1.0f;
    rx[0] = chain.points[0].x + 2.0f * chain.points[1].x;
    ry[0] = chain.points[0].y + 2.0f * chain.points[1].y;

    for (int i = 1; i < n - 1; ++i) {
        rx[i] = 4.0f * chain.points[i].x + 2.0f * chain.points[i + 1].x;
        ry[i] = 4.0f * chain.points[i].y + 2.0f * chain.points[i + 1].y;
    }

    a[n - 1] = 2.0f;
    b[n - 1] = 7.0f;
    c[n - 1] = 0.0f;
    rx[n - 1] = 8.0f * chain.points[n - 1].x + chain.points[n].x;
    ry[n - 1] = 8.0f * chain.points[n - 1].y + chain.points[n].y;

    std::vector<float> c1x = solveTridiagonalGpu(a, b, c, rx);
    std::vector<float> c1y = solveTridiagonalGpu(a, b, c, ry);

    for (int i = 0; i < n; ++i) {
        Point p0 = chain.points[i];
        Point p3 = chain.points[i + 1];
        Point c1 = {c1x[i], c1y[i]};
        Point c2;
        if (i < n - 1) {
            c2 = {2.0f * p3.x - c1x[i + 1], 2.0f * p3.y - c1y[i + 1]};
        } else {
            c2 = {0.5f * (p3.x + c1x[n - 1]), 0.5f * (p3.y + c1y[n - 1])};
        }
        out.push_back({p0, c1, c2, p3, chain.level});
    }
}

static void appendClosedChain(const Chain& chain, std::vector<CubicBezier>& out)
{
    int n = static_cast<int>(chain.points.size());
    if (n < 3) {
        appendOpenChain(chain, out);
        return;
    }

    std::vector<float> rx(n), ry(n);
    for (int i = 0; i < n; ++i) {
        int next = (i + 1) % n;
        rx[i] = 4.0f * chain.points[i].x + 2.0f * chain.points[next].x;
        ry[i] = 4.0f * chain.points[i].y + 2.0f * chain.points[next].y;
    }

    std::vector<float> c1x = solveCyclicGpu(rx);
    std::vector<float> c1y = solveCyclicGpu(ry);

    for (int i = 0; i < n; ++i) {
        int next = (i + 1) % n;
        Point p0 = chain.points[i];
        Point p3 = chain.points[next];
        Point c1 = {c1x[i], c1y[i]};
        Point c2 = {2.0f * p3.x - c1x[next], 2.0f * p3.y - c1y[next]};
        out.push_back({p0, c1, c2, p3, chain.level});
    }
}

std::vector<CubicBezier> buildBezierCurves(const std::vector<Chain>& chains)
{
    std::vector<CubicBezier> curves;
    for (const Chain& chain : chains) {
        if (chain.closed) appendClosedChain(chain, curves);
        else appendOpenChain(chain, curves);
    }
    return curves;
}
