// EXP-04 deterministic nearest control. Columns in ascending symbol order.
// Inputs: [time, universe, 4] and unique top indices [time, K].
// No CRT dependency. Caller supplies n integers initialised to -1.
extern "C" int _fltused = 0;

extern "C" __declspec(dllexport) void nearest(int times, int n, int k,
        const double *features, const int *top, int *answer, int *used) {
    for (int i = 0; i < times; ++i, features += n*4, top += k, answer += k) {
        for (int j = 0; j < k; ++j) used[top[j]] = i;
        for (int j = 0; j < k; ++j) {
            const double *x = features + top[j]*4;
            double best = 1.;
            int winner = -1;
            for (int c = 0; c < n; ++c) {
                if (used[c] == i) continue;
                double distance = 0.;
                for (int h = 0; h < 4; ++h) {
                    double delta = x[h] - features[4*c+h];
                    if (!(delta >= -.20 && delta <= .20)) {
                        distance = 1.;
                        break;
                    }
                    distance += delta*delta;
                    if (distance >= best) break;
                }
                if (distance < best) {
                    best = distance;
                    winner = c;
                }
            }
            answer[j] = winner;
        }
    }
}
