// CPU evaluation kernel for the real-valued Mamba selective recurrence.
// Not part of the plugin. Inputs are contiguous float32; B/C are [batch,time,state].
#include <cmath>
#include <algorithm>
#include <vector>
#include <thread>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

struct Job {
    const float *u, *dt, *a, *b, *c;
    float *out;
    int batch, channels, length, states, tasks;
};

static void task(void *context, size_t index) {
    const auto &j = *static_cast<Job *>(context);
    const int rows = j.batch * j.channels;
    const int start = rows * index / j.tasks;
    const int end = rows * (index + 1) / j.tasks;
    std::vector<float> state(j.states);
    for (int row = start; row < end; ++row) {
        std::fill(state.begin(), state.end(), 0.f);
        const int batch = row / j.channels, channel = row % j.channels;
        const float *a = j.a + channel * j.states;
        for (int t = 0; t < j.length; ++t) {
            const float delta = j.dt[row * j.length + t];
            const float input = j.u[row * j.length + t];
            const float *b = j.b + (batch * j.length + t) * j.states;
            const float *c = j.c + (batch * j.length + t) * j.states;
            for (int s = 0; s < j.states; ++s)
                state[s] = std::exp(delta * a[s]) * state[s] + delta * input * b[s];
            float value = 0.f;
            for (int s = 0; s < j.states; ++s) value += state[s] * c[s];
            j.out[row * j.length + t] = value;
        }
    }
}

extern "C" void reuse_scan(const float *u, const float *dt, const float *a,
                           const float *b, const float *c, float *out,
                           int batch, int channels, int length, int states, int threads) {
    Job j{u,dt,a,b,c,out,batch,channels,length,states,std::max(1,threads)};
#ifdef __APPLE__
    if (j.tasks > 1)
        dispatch_apply_f(j.tasks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0), &j, task);
    else task(&j,0);
#else
    if (j.tasks == 1) task(&j,0);
    else {
        // Evaluation fallback; production would use a persistent worker pool.
        std::vector<std::thread> workers;
        for (int i = 0; i < j.tasks; ++i) workers.emplace_back(task, &j, i);
        for (auto &worker : workers) worker.join();
    }
#endif
}
