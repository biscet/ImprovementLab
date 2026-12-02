#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cstdio>

static float weight_sum(float logit, bool reference_epsilon) {
    ggml_context * ctx = ggml_init({16 * 1024 * 1024, nullptr, false});
    ggml_tensor * logits = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 24);
    std::fill_n(static_cast<float *>(logits->data), 24, logit);
    ggml_tensor * scores = ggml_sigmoid(ctx, logits);
    ggml_tensor * ids = ggml_argsort_top_k(ctx, scores, 8);
    ggml_tensor * selected = ggml_get_rows(ctx, ggml_reshape_3d(ctx, scores, 1, 24, 1), ids);
    selected = ggml_reshape_2d(ctx, selected, 8, 1);
    ggml_tensor * denominator = ggml_sum_rows(ctx, selected);
    denominator = reference_epsilon ? ggml_scale_bias(ctx, denominator, 1.0f, 1e-20f)
                                    : ggml_clamp(ctx, denominator, 6.103515625e-5f, 1e30f);
    ggml_tensor * weights = ggml_scale(ctx, ggml_div(ctx, selected, denominator), 2.5f);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, weights);
    const auto status = ggml_graph_compute_with_ctx(ctx, graph, 1);
    GGML_ASSERT(status == GGML_STATUS_SUCCESS);
    const float * data = static_cast<float *>(weights->data);
    float sum = 0;
    for (int i = 0; i < 8; ++i) {
        sum += data[i];
    }
    ggml_free(ctx);
    return sum;
}

int main() {
    for (const float logit : {0.0f, -12.0f, -16.0f, -20.0f}) {
        std::printf("{\"logit\":%.0f,\"floor_weight_sum\":%.9g,\"epsilon_weight_sum\":%.9g}\n",
                    logit, weight_sum(logit, false), weight_sum(logit, true));
    }
}
