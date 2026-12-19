// Finite row-major [path][bar] arrays supplied by core.indicators._engine.
// ABI version changes whenever a function signature or buffer contract changes.
#include <cmath>
#include <limits>
#include <algorithm>
#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

API int ql_abi() { return 2; }

static inline double update(double prev, double x, double alpha, int rounding) {
    if (prev == x) return prev;
    if (rounding == 1) return std::fma(1.0-alpha,prev,alpha*x);
    if (rounding == 2) return std::fma(alpha,x,(1.0-alpha)*prev);
    return (1.0-alpha)*prev + alpha*x;
}

API void ql_ema(const double* x, double* y, int paths, int n, int window, int rounding) {
    const double a = 2.0/(window+1.0);
    for (int j=0; j<paths; ++j, x+=n, y+=n) {
        y[0] = x[0];
        for (int i=1; i<n; ++i)
            y[i] = update(y[i-1], x[i], a, rounding);
    }
}

API void ql_rsi(const double* x, double* y, int paths, int n, int window,
             const double* gains, const double* losses, int rounding) {
    // pandas ewm converts alpha to center of mass and back before smoothing.
    // Retain both divisions so exact comparisons at a strategy threshold agree.
    const double alpha = 1.0/window;
    const double com = (1.0-alpha)/alpha;
    const double a = 1.0/(1.0+com);
    for (int j=0; j<paths; ++j, x+=n, y+=n) {
        std::fill_n(y, window, std::numeric_limits<double>::quiet_NaN());
        double gain = gains[j], loss = losses[j];
        for (int i=window; i<n; ++i) {
            if (i>window) {
                const double d = x[i]-x[i-1];
                gain = update(gain, std::max(0.0,d), a, rounding);
                loss = update(loss, std::max(0.0,-d), a, rounding);
            }
            if (loss == 0.0)
                y[i] = gain == 0.0 ? std::numeric_limits<double>::quiet_NaN() : 100.0;
            else
                y[i] = 100.0 - 100.0/(1.0 + gain/loss);
        }
    }
}

// Compute one path at a time without allocating a matrix of running peaks.
API int ql_paths(const double* growth, int paths, int steps, double start,
                 double* values, double* worst) {
    for (int j=0; j<paths; ++j) {
        double product = 1, peak = start, lowest = 1;
        *values++ = start;
        for (int i=0; i<steps; ++i) {
            product *= *growth++;
            const double price = product * start;
            if (!(price > 0) || !std::isfinite(price)) return 0;
            *values++ = price;
            peak = std::max(peak,price);
            lowest = std::min(lowest,price/peak);
        }
        worst[j] = 100*(lowest-1);
    }
    return 1;
}

// Decisions are still computed by QuantLab's interpreter, including sell priority.
API int ql_scores(const double* open, const double* close, const unsigned char* buy,
                const unsigned char* sell, int paths, int n, double initial, double fee,
                double rate, double cap, double* result) {
    for (int j=0; j<paths; ++j, open+=n, close+=n, buy+=n, sell+=n) {
        double cash = initial, shares = 0;
        for (int i=1; i<n; ++i) {
            if (sell[i-1]) {
                if (shares>0) {
                    const double value = shares*open[i];
                    cash += value-(fee+value*rate);
                    shares = 0;
                }
            } else if (buy[i-1] && shares==0) {
                shares = std::max(0.0, std::floor((cash-fee)/(open[i]*(1.0+rate))));
                if (cap>0) shares = std::min(shares,cap);
                if (shares >= 9007199254740992.0) return 0; // use Python integers
                if (shares>0) {
                    const double value = shares*open[i];
                    cash -= value+(fee+value*rate);
                }
            }
        }
        result[j] = 100.0*((cash+shares*close[n-1])/initial-1.0);
        if (!std::isfinite(result[j])) return 0;
    }
    return 1;
}
