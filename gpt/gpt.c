// Original Author: Andrej Karpathy
// https://github.com/karpathy/llm.c

#define _GNU_SOURCE // sched_getaffinity / CPU_COUNT
#include <math.h>
#include <sched.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h> // AVX2 内核
#endif

#include "thread-sync.h"
#include "thread.h"

// ----------------------------------------------------------------------------
// all the individual layers' forward passes
// B = batch_size, T = sequence_length, C = channels, V = vocab_size
/**
 * @brief 编码器前向传播函数
 * @note 该函数将输入的 token 和 position 信息转换为对应的 embedding 向量
 * @param out 输出浮点数组，形状为 (B, T, C)，用于存储每个位置的编码向量
 * @param inp 输入整数数组，形状为 (B, T)，存储每个位置的 token id
 * @param wte token embedding 权重数组，形状为 (V, C)，用于将 token id 映射为 embedding 向量
 * @param wpe position embedding 权重数组，形状为 (maxT, C)，用于将 position 映射为 embedding 向量
 * @param B batch size，即输入序列的批量大小
 * @param T sequence length，即输入序列的长度
 * @param C channels，即 embedding 向量的维度
 */
void encoder_forward(float *out, int *inp, float *wte, float *wpe, int B, int T, int C) {
    // out is (B,T,C). At each position (b,t), a C-dimensional vector summarizing token & position
    // inp is (B,T) of integers, holding the token ids at each (b,t) position
    // wte is (V,C) of token embeddings, short for "weight token embeddings"
    // wpe is (maxT,C) of position embeddings, short for "weight positional embedding"
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            // seek to the output position in out[b,t,:]
            float *out_bt = out + b * T * C + t * C;
            // get the index of the token at inp[b, t]
            int ix = inp[b * T + t];
            // seek to the position in wte corresponding to the token
            float *wte_ix = wte + ix * C;
            // seek to the position in wpe corresponding to the position
            float *wpe_t = wpe + t * C;
            // add the two vectors and store the result in out[b,t,:]
            for (int i = 0; i < C; i++) {
                out_bt[i] = wte_ix[i] + wpe_t[i];
            }
        }
    }
}

/**
 * @brief 层级归一化前向传播函数
 *
 * @param out 输出数组，形状为 (B, T, C)，用于存储归一化后的激活值
 * @param mean 均值数组，形状为 (B, T)，用于存储每个位置的均值
 * @param rstd 反向标准差数组，形状为 (B, T)，用于存储每个位置的反向标准差
 * @param inp 输入数组，形状为 (B, T, C)，用于存储原始激活值
 * @param weight 权重数组，形状为 (C)，用于缩放归一化后的激活值
 * @param bias 偏置数组，形状为 (C)，用于平移归一化后的激活值
 * @param B batch size，即输入序列的批量大小
 * @param T sequence length，即输入序列的长度
 * @param C channels，即激活值的维度
 */
void layernorm_forward(float *out, float *mean, float *rstd, float *inp, float *weight, float *bias,
                       int B, int T, int C) {
    // reference: https://pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html
    // both inp and out are (B,T,C) of the activations
    // mean and rstd are (B,T) buffers, to be used later in backward pass
    // at each position (b,t) of the input, the C-dimensional vector
    // of activations gets normalized, then scaled and shifted
    float eps = 1e-5f;
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            // seek to the input position inp[b,t,:]
            float *x = inp + b * T * C + t * C;
            // calculate the mean
            float m = 0.0f;
            for (int i = 0; i < C; i++) {
                m += x[i];
            }
            m = m / C;
            // calculate the variance (without any bias correction)
            float v = 0.0f;
            for (int i = 0; i < C; i++) {
                float xshift = x[i] - m;
                v += xshift * xshift;
            }
            v = v / C;
            // calculate the rstd (reciprocal standard deviation)
            float s = 1.0f / sqrtf(v + eps);
            // seek to the output position in out[b,t,:]
            float *out_bt = out + b * T * C + t * C;
            for (int i = 0; i < C; i++) {
                float n   = (s * (x[i] - m));        // normalize
                float o   = n * weight[i] + bias[i]; // scale and shift
                out_bt[i] = o;                       // write
            }
            // cache the mean and rstd for the backward pass later
            mean[b * T + t] = m;
            rstd[b * T + t] = s;
        }
    }
}

// 并行执行框架（定义在文件靠后的 main 之前）
static void parallel_run(void (*fn)(int tid, int nt));

// ---- 当前 matmul 任务的参数：主线程在 parallel_run 之前写入，worker 只读 ----
// 权重布局取决于内核：
//   AVX2 内核用转置镜像 (C, OC)，即 w[i * OC + o] = W[o * C + i]；
//   标量回调用原始布局 (OC, C)，即每个输出通道的权重行连续。
// 转置是为了让“固定输入下标 i、连续多个输出通道”的权重落在连续内存里；
// 沿 i 向量化会改变求和顺序，破坏逐位一致。
static float *mm_out, *mm_inp, *mm_w, *mm_b;
static int    mm_BT, mm_C, mm_OC;
static int    mm_G;         // 每行切成多少个任务单元
static int    mm_avx2 = -1; // AVX2 可用性，-1 表示尚未检测
static int    mm_simd;      // 本次前向是否用 SIMD 内核（主线程写，worker 只读）

#define MM_UNIT 32 // 一个任务单元覆盖的输出通道数（4 个 8-lane 累加器）

// 行数少时（如 n=10 的 T=9）权重块的 L2 复用不足，转置布局的跨行访问反而比顺序流式的
// 标量 unroll4 慢；实测拐点在 BT≈16（n=16 标量快 30%，n=32 AVX2 快 10%），
// 因此只在长序列时启用 SIMD 内核。
#define MM_AVX2_MIN_ROWS 16

/**
 * @brief 检测 AVX2（只做一次）。它同时决定用哪个内核、以及要不要建转置镜像
 */
static void mm_detect(void) {
    if (mm_avx2 >= 0) {
        return;
    }
    mm_avx2 = 0;
#if defined(__x86_64__) || defined(__i386__)
    mm_avx2 = __builtin_cpu_supports("avx2") ? 1 : 0;
#endif
}

/**
 * @brief 标量内核：单元内 4 个输出通道一组展开（o-unroll4，5.2），使用原始 (OC, C) 布局
 * @note 4 条独立累加链隐藏 addss 的串行依赖（微基准 ≈1.57×）；
 *       内层仍访问连续的权重行，每个输出通道的 i 累加严格顺序。
 * @param u0 起始任务单元下标（含）
 * @param u1 终止任务单元下标（不含）
 */
static void matmul_units_scalar(long u0, long u1) {
    int OC = mm_OC, C = mm_C;
    for (long u = u0; u < u1; u++) {
        long g  = u / mm_BT;                           // 任务单元对应的 32 通道组
        long r  = u - g * mm_BT;                       // 行号 b * T + t
        int  o  = (int)(g * MM_UNIT);                  // 本单元的起始输出通道
        int  oe = o + MM_UNIT < OC ? o + MM_UNIT : OC; // 单元结束（最后一个可能不满）
        const float *x = mm_inp + (size_t)r * C;
        float       *y = mm_out + (size_t)r * OC;
        for (; o + 4 <= oe; o += 4) {
            float        v0 = mm_b ? mm_b[o] : 0.0f;
            float        v1 = mm_b ? mm_b[o + 1] : 0.0f;
            float        v2 = mm_b ? mm_b[o + 2] : 0.0f;
            float        v3 = mm_b ? mm_b[o + 3] : 0.0f;
            const float *w0 = mm_w + (size_t)(o + 0) * C;
            const float *w1 = mm_w + (size_t)(o + 1) * C;
            const float *w2 = mm_w + (size_t)(o + 2) * C;
            const float *w3 = mm_w + (size_t)(o + 3) * C;
            for (int i = 0; i < C; i++) {
                float t = x[i];
                v0 += t * w0[i];
                v1 += t * w1[i];
                v2 += t * w2[i];
                v3 += t * w3[i];
            }
            y[o]     = v0;
            y[o + 1] = v1;
            y[o + 2] = v2;
            y[o + 3] = v3;
        }
        for (; o < oe; o++) {
            float        v = mm_b ? mm_b[o] : 0.0f;
            const float *w = mm_w + (size_t)o * C;
            for (int i = 0; i < C; i++) {
                v += x[i] * w[i];
            }
            y[o] = v;
        }
    }
}

#if defined(__x86_64__) || defined(__i386__)
/**
 * @brief AVX2 内核：沿输出通道向量化（lane = 输出通道），4 个 8-lane 累加器覆盖 32 个通道（5.3）
 * @note 禁止 FMA / fast-math：每个 lane 上的 i 累加顺序与标量版完全一致，所以结果逐位相同。
 * @param u0 起始任务单元下标（含）
 * @param u1 终止任务单元下标（不含）
 */
__attribute__((target("avx2"))) static void matmul_units_avx2(long u0, long u1) {
    int OC = mm_OC, C = mm_C;
    for (long u = u0; u < u1; u++) {
        long         g  = u / mm_BT;
        long         r  = u - g * mm_BT;
        int          o  = (int)(g * MM_UNIT);
        int          oe = o + MM_UNIT < OC ? o + MM_UNIT : OC;
        const float *x  = mm_inp + (size_t)r * C;
        float       *y  = mm_out + (size_t)r * OC;
        // 主力：32 通道 = 4 个 8-lane 累加器
        if (o + MM_UNIT <= oe) {
            __m256 a0, a1, a2, a3;
            if (mm_b) {
                a0 = _mm256_loadu_ps(mm_b + o);
                a1 = _mm256_loadu_ps(mm_b + o + 8);
                a2 = _mm256_loadu_ps(mm_b + o + 16);
                a3 = _mm256_loadu_ps(mm_b + o + 24);
            } else {
                a0 = a1 = a2 = a3 = _mm256_setzero_ps();
            }
            const float *w = mm_w + o;
            for (int i = 0; i < C; i++) {
                __m256       xv = _mm256_broadcast_ss(x + i);
                const float *p  = w + (size_t)i * OC;
                a0              = _mm256_add_ps(a0, _mm256_mul_ps(xv, _mm256_loadu_ps(p)));
                a1              = _mm256_add_ps(a1, _mm256_mul_ps(xv, _mm256_loadu_ps(p + 8)));
                a2              = _mm256_add_ps(a2, _mm256_mul_ps(xv, _mm256_loadu_ps(p + 16)));
                a3              = _mm256_add_ps(a3, _mm256_mul_ps(xv, _mm256_loadu_ps(p + 24)));
            }
            _mm256_storeu_ps(y + o, a0);
            _mm256_storeu_ps(y + o + 8, a1);
            _mm256_storeu_ps(y + o + 16, a2);
            _mm256_storeu_ps(y + o + 24, a3);
            o += MM_UNIT;
        }
        // 尾巴：8 通道一组（如 logits 层的 OC=50257，最后剩 17 个通道）
        for (; o + 8 <= oe; o += 8) {
            __m256       a0 = mm_b ? _mm256_loadu_ps(mm_b + o) : _mm256_setzero_ps();
            const float *w  = mm_w + o;
            for (int i = 0; i < C; i++) {
                __m256 xv = _mm256_broadcast_ss(x + i);
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(xv, _mm256_loadu_ps(w + (size_t)i * OC)));
            }
            _mm256_storeu_ps(y + o, a0);
        }
        // 尾巴：标量
        for (; o < oe; o++) {
            float        v = mm_b ? mm_b[o] : 0.0f;
            const float *w = mm_w + o;
            for (int i = 0; i < C; i++) {
                v += x[i] * w[(size_t)i * OC];
            }
            y[o] = v;
        }
    }
}
#endif // x86

/**
 * @brief 矩阵乘法并行任务体：按“32 个输出通道 × 一行”为单元扁平切分
 * @note 依赖文件后面的 worker 池：pool_fn 的原型固定为 void(int, int)，
 *       所以 matmul 的指针参数走上面的静态全局，而不是函数形参。
 *       单元编号是**组优先**的：u = g * BT + r，因此相邻单元是同一组 32 通道的相邻行，
 *       同一块权重（C × 128B ≈ 98KB）能在 L2 里被 BT 行复用，而不会每行都从 DRAM 重拉。
 *       切到单元级别后，BT=9、nt=4、OC=768 时共 216 个单元，每线程 54 个，量化损失可忽略。
 * @param tid 线程编号，范围 [0, nt)
 * @param nt  参与本轮计算的线程数
 */
static void matmul_task(int tid, int nt) {
    long units = (long)mm_BT * mm_G;
    long u0    = units * tid / nt;
    long u1    = units * (tid + 1) / nt;
#if defined(__x86_64__) || defined(__i386__)
    if (mm_simd) {
        matmul_units_avx2(u0, u1);
        return;
    }
#endif
    matmul_units_scalar(u0, u1);
}

/**
 * @brief 矩阵乘法前向传播函数
 *
 * @param out 输出数组，形状为 (B, T, OC)，用于存储矩阵乘法的结果
 * @param inp 输入数组，形状为 (B, T, C)，用于存储输入数据
 * @param weight 权重数组，形状为 (C, OC) 的**转置**镜像；原布局是 (OC, C)
 * @param bias 偏置数组，形状为 (OC)，用于矩阵乘法的偏置
 * @param B batch size，即输入序列的批量大小
 * @param T sequence length，即输入序列的长度
 * @param C channels，即输入数据的维度
 * @param OC output channels，即输出数据的维度
 */
void matmul_forward(float *out, float *inp, float *weight, float *bias, int B, int T, int C,
                    int OC) {
    // most of the running time is spent here and in matmul_backward
    // OC is short for "output channels"
    // inp is (B,T,C); weight 的布局由内核决定：AVX2 为 (C,OC) 转置，标量为 (OC,C)；bias is (OC)
    // out will be (B,T,OC)
    mm_detect();
    // 发布任务参数后交给 worker 池做 fork-join：参数在 parallel_run 之前写好，
    // 由 pool_lock 的 release/acquire 保证 worker 可见，因此无需 volatile/atomic
    mm_out = out;
    mm_inp = inp;
    mm_w   = weight;
    mm_b   = bias;
    mm_BT  = B * T;
    mm_C   = C;
    mm_OC  = OC;
    mm_G   = (OC + MM_UNIT - 1) / MM_UNIT;
    parallel_run(matmul_task);
}

/**
 * @brief Attention 前向传播函数
 *
 * @param out 输出数组，形状为 (B, T, C)，用于存储注意力机制的输出
 * @param preatt 预注意力分数数组，形状为 (B, NH, T, T)，用于存储注意力机制的预分数
 * @param att 注意力分数数组，形状为 (B, NH, T, T)，用于存储注意力机制的分数
 * @param inp 输入数组，形状为 (B, T, 3C)，用于存储查询、键、值向量
 * @param B batch size，即输入序列的批量大小
 * @param T sequence length，即输入序列的长度
 * @param C channels，即输入数据的维度
 * @param NH number of heads，即注意力头的数量
 */
void attention_forward(float *out, float *preatt, float *att, float *inp, int B, int T, int C,
                       int NH) {
    // input is (B, T, 3C) holding the query, key, value (Q, K, V) vectors
    // preatt, att are (B, NH, T, T). NH = number of heads, T = sequence length
    // that holds the pre-attention and post-attention scores (used in backward)
    // output is (B, T, C)
    // attention is the only layer that mixes information across time
    // every other operation is applied at every (b,t) position independently
    // (and of course, no layer mixes information across batch)
    int   C3    = C * 3;
    int   hs    = C / NH; // head size
    float scale = 1.0 / sqrtf(hs);

    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < NH; h++) {
                float *query_t    = inp + b * T * C3 + t * C3 + h * hs;
                float *preatt_bth = preatt + b * NH * T * T + h * T * T + t * T;
                float *att_bth    = att + b * NH * T * T + h * T * T + t * T;

                // pass 1: calculate query dot key and maxval
                // 注意：t2 必须从 0 开始，preatt_bth[0] 本身就是 t=0 的 q·k 结果；
                // 若改成从 1 开始再用 preatt_bth[0] 初始化 maxval，会读到上一轮残留值
                float maxval = -10000.0f; // TODO something better
                for (int t2 = 0; t2 <= t; t2++) {
                    float *key_t2 = inp + b * T * C3 + t2 * C3 + h * hs + C; // +C because it's key

                    // (query_t) dot (key_t2)
                    float val = 0.0f;
                    for (int i = 0; i < hs; i++) {
                        val += query_t[i] * key_t2[i];
                    }
                    val *= scale;
                    if (val > maxval) {
                        maxval = val;
                    }

                    preatt_bth[t2] = val;
                }

                // pass 2: calculate the exp and keep track of sum
                // maxval is being calculated and subtracted only for numerical stability
                float expsum = 0.0f;
                for (int t2 = 0; t2 <= t; t2++) {
                    float expv = expf(preatt_bth[t2] - maxval);
                    expsum += expv;
                    att_bth[t2] = expv;
                }
                float expsum_inv = 1.0f / expsum;

                // pass 3: normalize to get the softmax
                for (int t2 = 0; t2 < T; t2++) {
                    if (t2 <= t) {
                        att_bth[t2] *= expsum_inv;
                    } else {
                        // causal attention mask. not strictly necessary to set to zero here
                        // only doing this explicitly for debugging and checking to PyTorch
                        att_bth[t2] = 0.0f;
                    }
                }

                // pass 4: accumulate weighted values into the output of attention
                float *out_bth = out + b * T * C + t * C + h * hs;
                for (int i = 0; i < hs; i++) {
                    out_bth[i] = 0.0f;
                }
                for (int t2 = 0; t2 <= t; t2++) {
                    float *value_t2 =
                        inp + b * T * C3 + t2 * C3 + h * hs + C * 2; // +C*2 because it's value
                    float att_btht2 = att_bth[t2];
                    for (int i = 0; i < hs; i++) {
                        out_bth[i] += att_btht2 * value_t2[i];
                    }
                }
            }
        }
    }
}

#define GELU_SCALING_FACTOR sqrtf(2.0f / M_PI)

// GELU 元素数低于该阈值时，唤醒 worker 的开销大于并行收益，留在主线程串行计算
#define GELU_PAR_MIN 8192

// ---- 当前 gelu 任务的参数：主线程在 parallel_run 之前写入，worker 只读 ----
static float *gel_out, *gel_inp;
static long   gel_n;

/**
 * @brief GELU 并行任务体：逐元素独立，按元素下标区间切分，结果与串行逐位相同
 * @param tid 线程编号，范围 [0, nt)
 * @param nt  参与本轮计算的线程数
 */
static void gelu_task(int tid, int nt) {
    long n0 = gel_n * tid / nt;
    long n1 = gel_n * (tid + 1) / nt;
    for (long i = n0; i < n1; i++) {
        float x    = gel_inp[i];
        float cube = 0.044715f * x * x * x;
        gel_out[i] = 0.5f * x * (1.0f + tanhf(GELU_SCALING_FACTOR * (x + cube)));
    }
}

/**
 * @brief GELU激活函数前向传播
 *
 * @param out 输出数组，形状为 (N)，用于存储GELU激活后的结果
 * @param inp 输入数组，形状为 (N)，用于存储原始输入数据
 * @param N 数组长度
 */
void gelu_forward(float *out, float *inp, int N) {
    // (approximate) GeLU elementwise non-linearity in the MLP block of Transformer
    if (N < GELU_PAR_MIN) {
        for (int i = 0; i < N; i++) {
            float x    = inp[i];
            float cube = 0.044715f * x * x * x;
            out[i]     = 0.5f * x * (1.0f + tanhf(GELU_SCALING_FACTOR * (x + cube)));
        }
        return;
    }
    // 元素之间互相独立，按元素区间切分不影响结果
    gel_out = out;
    gel_inp = inp;
    gel_n   = N;
    parallel_run(gelu_task);
}

/**
 * @brief 残差连接前向传播
 *
 * @param out 输出数组，形状为 (N)，用于存储残差连接后的结果
 * @param inp1 第一个输入数组，形状为 (N)，用于存储第一个输入数据
 * @param inp2 第二个输入数组，形状为 (N)，用于存储第二个输入数据
 * @param N 数组长度
 */
void residual_forward(float *out, float *inp1, float *inp2, int N) {
    for (int i = 0; i < N; i++) {
        out[i] = inp1[i] + inp2[i];
    }
}

/**
 * @brief Softmax前向传播
 *
 * @param probs 输出数组，形状为 (B, T, V)，用于存储Softmax后的概率分布
 * @param logits 输入数组，形状为 (B, T, V)，用于存储未归一化的对数概率
 * @param B batch size，即输入序列的批量大小
 * @param T time steps，即输入序列的时间步数
 * @param V vocabulary size，即词汇表的大小
 */
void softmax_forward(float *probs, float *logits, int B, int T, int V) {
    // output: probs are (B,T,V) of the probabilities (sums to 1.0 in each b,t position)
    // input: logits is (B,T,V) of the unnormalized log probabilities
    for (int b = 0; b < B; b++) {
        for (int t = 0; t < T; t++) {
            // probs <- softmax(logits)
            float *logits_bt = logits + b * T * V + t * V;
            float *probs_bt  = probs + b * T * V + t * V;

            // maxval is only calculated and subtracted for numerical stability
            float maxval = logits_bt[0];
            for (int i = 1; i < V; i++) {
                if (logits_bt[i] > maxval) {
                    maxval = logits_bt[i];
                }
            }
            float sum = 0.0f;
            for (int i = 0; i < V; i++) {
                probs_bt[i] = expf(logits_bt[i] - maxval);
                sum += probs_bt[i];
            }
            for (int i = 0; i < V; i++) {
                probs_bt[i] /= sum;
            }
        }
    }
}

// ----------------------------------------------------------------------------
// GPT-2 model definition

// the parameters of the model
#define NUM_PARAMETER_TENSORS 16
typedef struct {
    float *wte;      // (V, C)
    float *wpe;      // (maxT, C)
    float *ln1w;     // (L, C)
    float *ln1b;     // (L, C)
    float *qkvw;     // (L, 3*C, C)
    float *qkvb;     // (L, 3*C)
    float *attprojw; // (L, C, C)
    float *attprojb; // (L, C)
    float *ln2w;     // (L, C)
    float *ln2b;     // (L, C)
    float *fcw;      // (L, 4*C, C)
    float *fcb;      // (L, 4*C)
    float *fcprojw;  // (L, C, 4*C)
    float *fcprojb;  // (L, C)
    float *lnfw;     // (C)
    float *lnfb;     // (C)
} ParameterTensors;

// allocate memory for the parameters and point the individual tensors to the right places
float *malloc_and_point_parameters(ParameterTensors *params, size_t *param_sizes) {
    size_t num_parameters = 0;
    for (size_t i = 0; i < NUM_PARAMETER_TENSORS; i++) {
        num_parameters += param_sizes[i];
    }
    // malloc all parameters all at once
    float *params_memory = (float *)malloc(num_parameters * sizeof(float));
    // assign all the tensors
    float **ptrs[] = {&params->wte,     &params->wpe,     &params->ln1w,     &params->ln1b,
                      &params->qkvw,    &params->qkvb,    &params->attprojw, &params->attprojb,
                      &params->ln2w,    &params->ln2b,    &params->fcw,      &params->fcb,
                      &params->fcprojw, &params->fcprojb, &params->lnfw,     &params->lnfb};
    float  *params_memory_iterator = params_memory;
    for (size_t i = 0; i < NUM_PARAMETER_TENSORS; i++) {
        *(ptrs[i]) = params_memory_iterator;
        params_memory_iterator += param_sizes[i];
    }
    return params_memory;
}

#define NUM_ACTIVATION_TENSORS 23
typedef struct {
    float *encoded;   // (B, T, C)
    float *ln1;       // (L, B, T, C)
    float *ln1_mean;  // (L, B, T)
    float *ln1_rstd;  // (L, B, T)
    float *qkv;       // (L, B, T, 3*C)
    float *atty;      // (L, B, T, C)
    float *preatt;    // (L, B, NH, T, T)
    float *att;       // (L, B, NH, T, T)
    float *attproj;   // (L, B, T, C)
    float *residual2; // (L, B, T, C)
    float *ln2;       // (L, B, T, C)
    float *ln2_mean;  // (L, B, T)
    float *ln2_rstd;  // (L, B, T)
    float *fch;       // (L, B, T, 4*C)
    float *fch_gelu;  // (L, B, T, 4*C)
    float *fcproj;    // (L, B, T, C)
    float *residual3; // (L, B, T, C)
    float *lnf;       // (B, T, C)
    float *lnf_mean;  // (B, T)
    float *lnf_rstd;  // (B, T)
    float *logits;    // (B, T, V)
    float *probs;     // (B, T, V)
    float *losses;    // (B, T)
} ActivationTensors;

/**
 * @brief 为激活张量分配内存并指向正确的地址
 *
 * @param acts 激活张量结构体指针
 * @param act_sizes 激活张量的大小数组
 * @return float* 返回分配的内存指针
 */
float *malloc_and_point_activations(ActivationTensors *acts, size_t *act_sizes) {
    size_t num_activations = 0;
    for (size_t i = 0; i < NUM_ACTIVATION_TENSORS; i++) {
        num_activations += act_sizes[i];
    }
    float  *acts_memory = (float *)malloc(num_activations * sizeof(float));
    float **ptrs[]      = {&acts->encoded,   &acts->ln1,       &acts->ln1_mean, &acts->ln1_rstd,
                           &acts->qkv,       &acts->atty,      &acts->preatt,   &acts->att,
                           &acts->attproj,   &acts->residual2, &acts->ln2,      &acts->ln2_mean,
                           &acts->ln2_rstd,  &acts->fch,       &acts->fch_gelu, &acts->fcproj,
                           &acts->residual3, &acts->lnf,       &acts->lnf_mean, &acts->lnf_rstd,
                           &acts->logits,    &acts->probs,     &acts->losses};
    float  *acts_memory_iterator = acts_memory;
    for (size_t i = 0; i < NUM_ACTIVATION_TENSORS; i++) {
        *(ptrs[i]) = acts_memory_iterator;
        acts_memory_iterator += act_sizes[i];
    }
    return acts_memory;
}

typedef struct {
    int max_seq_len; // max sequence length, e.g. 1024
    int vocab_size;  // vocab size, e.g. 50257
    int num_layers;  // number of layers, e.g. 12
    int num_heads;   // number of heads in attention, e.g. 12
    int channels;    // number of channels, e.g. 768
} GPT2Config;

/**
 * @brief 把 (OC, C) 的权重矩阵转置成 (C, OC) 镜像
 * @note 32×32 分块：内层写 dst 连续、读 src 跨行，块内两张都驻留 L1。
 *       转置后的布局让“固定输入下标 i、连续多个输出通道”的权重落在连续内存里，
 *       这是 o 方向展开（5.2）与 AVX2 向量化（5.3）的前提；
 *       沿 i 向量化会改变求和顺序，破坏与串行版的逐位一致。
 * @param dst 目标数组，形状为 (C, OC)
 * @param src 源数组，形状为 (OC, C)
 * @param OC 输出通道数（源矩阵行数）
 * @param C  输入通道数（源矩阵列数）
 */
static void transpose_weight(float *dst, const float *src, int OC, int C) {
    const int BS = 32;
    for (int ib = 0; ib < C; ib += BS) {
        int iend = ib + BS < C ? ib + BS : C;
        for (int ob = 0; ob < OC; ob += BS) {
            int oend = ob + BS < OC ? ob + BS : OC;
            for (int i = ib; i < iend; i++) {
                float       *d = dst + (size_t)i * OC;
                const float *s = src + i;
                for (int o = ob; o < oend; o++) {
                    d[o] = s[(size_t)o * C];
                }
            }
        }
    }
}

typedef struct {
    GPT2Config config;
    // the weights (parameters) of the model, and their sizes
    ParameterTensors params;
    size_t           param_sizes[NUM_PARAMETER_TENSORS];
    float           *params_memory;
    int              num_parameters;
    // matmul 权重的转置镜像：wT[i * OC + o] = W[o * C + i]，布局为 (C, OC)。
    // 加载期一次性构建（不计入推理加速比），让内核能沿输出通道展开/向量化而不改变求和顺序
    float *wT_memory;
    float *wT_qkvw;     // (L, C, 3C)
    float *wT_attprojw; // (L, C, C)
    float *wT_fcw;      // (L, C, 4C)
    float *wT_fcprojw;  // (L, 4C, C)
    float *wT_wte;      // (C, V)
    // gradients of the weights
    ParameterTensors grads;
    float           *grads_memory;
    // buffers for the AdamW optimizer
    float *m_memory;
    float *v_memory;
    // the activations of the model, and their sizes
    ActivationTensors acts;
    size_t            act_sizes[NUM_ACTIVATION_TENSORS];
    float            *acts_memory;
    int               num_activations;
    // gradients of the activations
    ActivationTensors grads_acts;
    float            *grads_acts_memory;
    // other run state configuration
    int   batch_size; // the batch size (B) of current forward pass
    int   seq_len;    // the sequence length (T) of current forward pass
    int  *inputs;     // the input tokens for the current forward pass
    int  *targets;    // the target tokens for the current forward pass
    float mean_loss;  // after a forward pass with targets, will be populated with the mean loss
} GPT2;

/**
 * @brief 构建 matmul 权重的转置镜像（懒构建：真的要跑 AVX2 内核时才做一次）
 * @note 原参数都在一整块 params_memory 里，无法单独释放，所以镜像另开一块（约 493MB）；
 *       只镜像 matmul 用到的权重：每层的 qkvw / attprojw / fcw / fcprojw，以及输出投影的 wte；
 *       encoder_forward 仍然用 wte 的原始布局。
 * @param model GPT-2 模型
 */
static void gpt2_build_transposed(GPT2 *model) {
    int    L       = model->config.num_layers;
    int    V       = model->config.vocab_size;
    int    C       = model->config.channels;
    size_t wT_qkv  = (size_t)L * C * 3 * C;
    size_t wT_att  = (size_t)L * C * C;
    size_t wT_fc   = (size_t)L * C * 4 * C;
    size_t wT_proj = (size_t)L * 4 * C * C;
    size_t wT_wte  = (size_t)C * V;
    model->wT_memory =
        (float *)malloc((wT_qkv + wT_att + wT_fc + wT_proj + wT_wte) * sizeof(float));
    if (model->wT_memory == NULL) {
        return;
    }
    float *wt      = model->wT_memory;
    model->wT_qkvw = wt;
    wt += wT_qkv;
    model->wT_attprojw = wt;
    wt += wT_att;
    model->wT_fcw = wt;
    wt += wT_fc;
    model->wT_fcprojw = wt;
    wt += wT_proj;
    model->wT_wte = wt;
    for (int l = 0; l < L; l++) {
        transpose_weight(model->wT_qkvw + (size_t)l * C * 3 * C,
                         model->params.qkvw + (size_t)l * 3 * C * C, 3 * C, C);
        transpose_weight(model->wT_attprojw + (size_t)l * C * C,
                         model->params.attprojw + (size_t)l * C * C, C, C);
        transpose_weight(model->wT_fcw + (size_t)l * C * 4 * C,
                         model->params.fcw + (size_t)l * 4 * C * C, 4 * C, C);
        transpose_weight(model->wT_fcprojw + (size_t)l * 4 * C * C,
                         model->params.fcprojw + (size_t)l * C * 4 * C, C, 4 * C);
    }
    transpose_weight(model->wT_wte, model->params.wte, V, C);
}

void gpt2_build_from_checkpoint(GPT2 *model, char *checkpoint_path) {

    // read in model from a checkpoint file
    FILE *model_file = fopen(checkpoint_path, "rb");
    if (model_file == NULL) {
        printf("Error opening model file\n");
        exit(1);
    }
    int model_header[256];
    fread(model_header, sizeof(int), 256, model_file);
    if (model_header[0] != 20240326) {
        printf("Bad magic model file");
        exit(1);
    }
    if (model_header[1] != 1) {
        printf("Bad version in model file");
        exit(1);
    }

    // read in hyperparameters
    int maxT, V, L, NH, C;
    model->config.max_seq_len = maxT = model_header[2];
    model->config.vocab_size = V = model_header[3];
    model->config.num_layers = L = model_header[4];
    model->config.num_heads = NH = model_header[5];
    model->config.channels = C = model_header[6];

    // allocate space for all the parameters and read them in
    model->param_sizes[0]  = V * C;           // wte
    model->param_sizes[1]  = maxT * C;        // wpe
    model->param_sizes[2]  = L * C;           // ln1w
    model->param_sizes[3]  = L * C;           // ln1b
    model->param_sizes[4]  = L * (3 * C) * C; // qkvw
    model->param_sizes[5]  = L * (3 * C);     // qkvb
    model->param_sizes[6]  = L * C * C;       // attprojw
    model->param_sizes[7]  = L * C;           // attprojb
    model->param_sizes[8]  = L * C;           // ln2w
    model->param_sizes[9]  = L * C;           // ln2b
    model->param_sizes[10] = L * (4 * C) * C; // fcw
    model->param_sizes[11] = L * (4 * C);     // fcb
    model->param_sizes[12] = L * C * (4 * C); // fcprojw
    model->param_sizes[13] = L * C;           // fcprojb
    model->param_sizes[14] = C;               // lnfw
    model->param_sizes[15] = C;               // lnfb

    // cound the number of paramaters
    size_t num_parameters = 0;
    for (size_t i = 0; i < NUM_PARAMETER_TENSORS; i++) {
        num_parameters += model->param_sizes[i];
    }
    model->num_parameters = num_parameters;

    // read in all the parameters from file
    model->params_memory = malloc_and_point_parameters(&model->params, model->param_sizes);
    fread(model->params_memory, sizeof(float), num_parameters, model_file);
    fclose(model_file);

    // ---- matmul 权重转置镜像的指针（真正要用 AVX2 内核时才在 gpt2_forward 里懒构建）----
    model->wT_memory   = NULL;
    model->wT_qkvw     = NULL;
    model->wT_attprojw = NULL;
    model->wT_fcw      = NULL;
    model->wT_fcprojw  = NULL;
    model->wT_wte      = NULL;
    mm_detect();

    // other inits
    model->acts_memory       = NULL;
    model->grads_memory      = NULL;
    model->m_memory          = NULL;
    model->v_memory          = NULL;
    model->grads_acts_memory = NULL;
    model->inputs            = NULL;
    model->targets           = NULL;
    model->batch_size        = 0;
    model->seq_len           = 0;
    model->mean_loss         = -1.0f; // -1.0f will designate no loss
}

/**
 * @brief GPT-2前向传播函数
 * @note
 * 该函数执行GPT-2模型的前向传播过程，包括编码、注意力机制、残差连接、层归一化等操作，并计算输出的logits和概率分布
 * @param model GPT-2模型结构体指针
 * @param inputs 输入整数数组，形状为 (B, T)，存储每个位置的 token id
 * @param B batch size，即输入序列的批量大小
 * @param T time steps，即输入序列的时间步数
 */
void gpt2_forward(GPT2 *model, int *inputs, int B, int T) {
    // convenience parameters
    int V  = model->config.vocab_size;
    int L  = model->config.num_layers;
    int NH = model->config.num_heads;
    int C  = model->config.channels;

    // 选择内核：只有 AVX2 可用且行数够多（权重块能在 L2 里复用）时才用 SIMD，
    // 此时才懒构建转置镜像；否则走原始布局的标量 unroll4，不花构建时间也不多占内存
    mm_detect();
    mm_simd = mm_avx2 && (B * T >= MM_AVX2_MIN_ROWS);
    if (mm_simd && model->wT_memory == NULL) {
        gpt2_build_transposed(model);
        if (model->wT_memory == NULL) {
            mm_simd = 0; // 分配失败：退回标量内核
        }
    }

    // record the current B,T as well
    model->batch_size = B;
    model->seq_len    = T;
    // and now allocate the space
    model->act_sizes[0]    = B * T * C;          // encoded
    model->act_sizes[1]    = L * B * T * C;      // ln1
    model->act_sizes[2]    = L * B * T;          // ln1_mean
    model->act_sizes[3]    = L * B * T;          // ln1_rstd
    model->act_sizes[4]    = L * B * T * 3 * C;  // qkv
    model->act_sizes[5]    = L * B * T * C;      // atty
    model->act_sizes[6]    = L * B * NH * T * T; // preatt
    model->act_sizes[7]    = L * B * NH * T * T; // att
    model->act_sizes[8]    = L * B * T * C;      // attproj
    model->act_sizes[9]    = L * B * T * C;      // residual2
    model->act_sizes[10]   = L * B * T * C;      // ln2
    model->act_sizes[11]   = L * B * T;          // ln2_mean
    model->act_sizes[12]   = L * B * T;          // ln2_rstd
    model->act_sizes[13]   = L * B * T * 4 * C;  // fch
    model->act_sizes[14]   = L * B * T * 4 * C;  // fch_gelu
    model->act_sizes[15]   = L * B * T * C;      // fcproj
    model->act_sizes[16]   = L * B * T * C;      // residual3
    model->act_sizes[17]   = B * T * C;          // lnf
    model->act_sizes[18]   = B * T;              // lnf_mean
    model->act_sizes[19]   = B * T;              // lnf_rstd
    model->act_sizes[20]   = B * T * V;          // logits
    model->act_sizes[21]   = B * T * V;          // probs
    model->act_sizes[22]   = B * T;              // losses
    size_t num_activations = 0;
    for (size_t i = 0; i < NUM_ACTIVATION_TENSORS; i++) {
        num_activations += model->act_sizes[i];
    }
    model->num_activations = num_activations;

    if (model->acts_memory) {
        free(model->acts_memory);
        model->acts_memory = NULL;
    }
    model->acts_memory = malloc_and_point_activations(&model->acts, model->act_sizes);

    // also create memory for caching inputs and targets
    if (model->inputs) {
        free(model->inputs);
    }
    model->inputs = (int *)malloc(B * T * sizeof(int));

    // cache the inputs/targets
    memcpy(model->inputs, inputs, B * T * sizeof(int));

    // forward pass
    ParameterTensors  params = model->params; // for brevity
    ActivationTensors acts   = model->acts;
    float            *residual;
    encoder_forward(acts.encoded, inputs, params.wte, params.wpe, B, T,
                    C); // encoding goes into residual[0]
    for (int l = 0; l < L; l++) {

        residual = l == 0 ? acts.encoded : acts.residual3 + (l - 1) * B * T * C;

        // get the pointers of the weights for this layer
        // SIMD 内核用转置镜像 (C, OC)；标量回调用原始 (OC, C) 布局
        float *l_ln1w = params.ln1w + l * C;
        float *l_ln1b = params.ln1b + l * C;
        float *l_qkvw =
            mm_simd ? model->wT_qkvw + (size_t)l * C * 3 * C : params.qkvw + (size_t)l * 3 * C * C;
        float *l_qkvb = params.qkvb + l * 3 * C;
        float *l_attprojw =
            mm_simd ? model->wT_attprojw + (size_t)l * C * C : params.attprojw + (size_t)l * C * C;
        float *l_attprojb = params.attprojb + l * C;
        float *l_ln2w     = params.ln2w + l * C;
        float *l_ln2b     = params.ln2b + l * C;
        float *l_fcw =
            mm_simd ? model->wT_fcw + (size_t)l * C * 4 * C : params.fcw + (size_t)l * 4 * C * C;
        float *l_fcb     = params.fcb + l * 4 * C;
        float *l_fcprojw = mm_simd ? model->wT_fcprojw + (size_t)l * 4 * C * C
                                   : params.fcprojw + (size_t)l * C * 4 * C;
        float *l_fcprojb = params.fcprojb + l * C;

        // get the pointers of the activations for this layer
        float *l_ln1       = acts.ln1 + l * B * T * C;
        float *l_ln1_mean  = acts.ln1_mean + l * B * T;
        float *l_ln1_rstd  = acts.ln1_rstd + l * B * T;
        float *l_qkv       = acts.qkv + l * B * T * 3 * C;
        float *l_atty      = acts.atty + l * B * T * C;
        float *l_preatt    = acts.preatt + l * B * NH * T * T;
        float *l_att       = acts.att + l * B * NH * T * T;
        float *l_attproj   = acts.attproj + l * B * T * C;
        float *l_residual2 = acts.residual2 + l * B * T * C;
        float *l_ln2       = acts.ln2 + l * B * T * C;
        float *l_ln2_mean  = acts.ln2_mean + l * B * T;
        float *l_ln2_rstd  = acts.ln2_rstd + l * B * T;
        float *l_fch       = acts.fch + l * B * T * 4 * C;
        float *l_fch_gelu  = acts.fch_gelu + l * B * T * 4 * C;
        float *l_fcproj    = acts.fcproj + l * B * T * C;
        float *l_residual3 = acts.residual3 + l * B * T * C;

        // now do the forward pass
        layernorm_forward(l_ln1, l_ln1_mean, l_ln1_rstd, residual, l_ln1w, l_ln1b, B, T, C);
        matmul_forward(l_qkv, l_ln1, l_qkvw, l_qkvb, B, T, C, 3 * C);
        attention_forward(l_atty, l_preatt, l_att, l_qkv, B, T, C, NH);
        matmul_forward(l_attproj, l_atty, l_attprojw, l_attprojb, B, T, C, C);
        residual_forward(l_residual2, residual, l_attproj, B * T * C);
        layernorm_forward(l_ln2, l_ln2_mean, l_ln2_rstd, l_residual2, l_ln2w, l_ln2b, B, T, C);
        matmul_forward(l_fch, l_ln2, l_fcw, l_fcb, B, T, C, 4 * C);
        gelu_forward(l_fch_gelu, l_fch, B * T * 4 * C);
        matmul_forward(l_fcproj, l_fch_gelu, l_fcprojw, l_fcprojb, B, T, 4 * C, C);
        residual_forward(l_residual3, l_residual2, l_fcproj, B * T * C);
    }
    residual = acts.residual3 + (L - 1) * B * T * C; // last residual is in residual3
    layernorm_forward(acts.lnf, acts.lnf_mean, acts.lnf_rstd, residual, params.lnfw, params.lnfb, B,
                      T, C);
    matmul_forward(acts.logits, acts.lnf, mm_simd ? model->wT_wte : params.wte, NULL, B, T, C, V);
    softmax_forward(acts.probs, acts.logits, B, T, V);
}

/**
 * @brief 将GPT-2模型的梯度清零
 *
 * @param model GPT-2模型结构体指针
 */
void gpt2_zero_grad(GPT2 *model) {
    if (model->grads_memory != NULL) {
        memset(model->grads_memory, 0, model->num_parameters * sizeof(float));
    }
    if (model->grads_acts_memory != NULL) {
        memset(model->grads_acts_memory, 0, model->num_activations * sizeof(float));
    }
}

void gpt2_free(GPT2 *model) {
    free(model->params_memory);
    free(model->wT_memory);
    free(model->grads_memory);
    free(model->m_memory);
    free(model->v_memory);
    free(model->acts_memory);
    free(model->grads_acts_memory);
    free(model->inputs);
    free(model->targets);
}

/**
 * @brief 从给定的概率分布中采样一个索引
 *
 * @param probabilities 概率分布数组，长度为 n，要求概率和为 1
 * @param n 数组长度
 * @return int 采样得到的索引
 */
int sample_mult(float *probabilities, int n) {
    // sample index from probabilities (they must sum to 1!)
    // coin can be a random number in [0, 1), usually from random_f32()
    float cdf = 0.0f, coin = 0.5f;
    for (int i = 0; i < n; i++) {
        cdf += probabilities[i];
        // 若 coin 小于累积分布函数值，则返回当前索引
        if (coin < cdf) {
            return i;
        }
    }
    return n - 1; // in case of rounding errors
}

// the GPT-2 end-of-text token id
#define GPT2_EOT 50256
#define THREADS  4

// 任务槽 + generation 唤醒 + 到达计数
static mutex_t pool_lock = MUTEX_INIT();
static cond_t  pool_cond = COND_INIT();
static int     pool_nt;   // worker 数量
static int     pool_gen;  // 每发一次任务 + 1，每个线程记录自己看到的 generation
static int     pool_done; // 本轮已完成的 worker 数量
static int     pool_stop; // 退出标志
static int     pool_spin; // 实际启用的自旋预算（0 = 不自旋）
static void (*pool_fn)(int tid, int nt); // 当前任务

// worker 睡眠前的自旋预算（pause 指令条数）：相邻任务之间通常只隔几百 μs，
// 自旋命中就不必付“睡下→被唤醒”的延迟；预算用完仍无任务再真正睡眠。
// 注意：只有可用核数不少于线程数时才启用，否则自旋会和主线程抢 CPU（实测单核下慢 24%）
#define POOL_SPIN 20000

#if defined(__x86_64__) || defined(__i386__)
#define CPU_RELAX() __builtin_ia32_pause()
#else
#define CPU_RELAX() ((void)0)
#endif

// 工作线程主函数
static void worker_main(void *arg) {
    int tid  = (int)(long)arg - 1; // spawn 传入 1...NT，从 0 开始
    int seen = 0;                  // 已经看到的 generation
    // 线程主循环
    for (;;) {
        mutex_lock(&pool_lock);
        // 等待池中有任务
        while (pool_gen == seen && !pool_stop) {
            // 先解锁自旋一小会儿（spin-then-sleep）。
            // 必须“解锁自旋 → 重新加锁 → 复查条件”才去 cond_wait，
            // 否则任务在自旋期间到达时广播会落空，造成丢失唤醒。
            mutex_unlock(&pool_lock);
            for (int i = 0; i < pool_spin; i++) {
                if (__atomic_load_n(&pool_gen, __ATOMIC_ACQUIRE) != seen ||
                    __atomic_load_n(&pool_stop, __ATOMIC_ACQUIRE)) {
                    break;
                }
                CPU_RELAX();
            }
            mutex_lock(&pool_lock);
            // 自旋期间仍没有新任务，才真正睡眠（cond_wait 会原子地释放锁）
            if (pool_gen == seen && !pool_stop) {
                cond_wait(&pool_cond, &pool_lock);
            }
        }
        // 醒来之后，检查是否需要退出
        if (pool_stop) {
            mutex_unlock(&pool_lock);
            return;
        }
        // 否则更新已看到的 generation
        seen = pool_gen;
        // 取任务
        void (*fn)(int, int) = pool_fn;
        mutex_unlock(&pool_lock);

        // 执行任务
        fn(tid, pool_nt);

        // 任务完成，更新计数
        mutex_lock(&pool_lock);
        if (++pool_done == pool_nt) {
            // 如果所有线程都完成了任务，唤醒主线程
            cond_broadcast(&pool_cond);
        }
        mutex_unlock(&pool_lock);
    }
}

static void pool_shutdown(void) {
    mutex_lock(&pool_lock);
    pool_stop = 1;
    // 唤醒所有线程，让它们退出
    cond_broadcast(&pool_cond);
    mutex_unlock(&pool_lock);
}

/**
 * @brief 统计亲和性集合中包含多少个**物理核**
 * @note 同一物理核的两个超线程在 thread_siblings_list 里给出相同的首项，以此去重。
 *       读不到 /sys（如受限容器）时返回 0，调用方应保守地关闭自旋。
 * @param set 当前进程的 CPU 亲和性集合
 * @return 物理核数量；0 表示无法确定
 */
static int physical_core_count(cpu_set_t *set) {
    int  first_id[CPU_SETSIZE];
    int  n = 0;
    char path[128], buf[128];
    for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
        if (!CPU_ISSET(cpu, set)) {
            continue;
        }
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list",
                 cpu);
        FILE *f = fopen(path, "r");
        if (f == NULL) {
            return 0;
        }
        int first = cpu;
        if (fgets(buf, sizeof(buf), f) != NULL) {
            sscanf(buf, "%d", &first);
        }
        fclose(f);
        int seen = 0;
        for (int i = 0; i < n; i++) {
            if (first_id[i] == first) {
                seen = 1;
                break;
            }
        }
        if (!seen) {
            first_id[n++] = first;
        }
    }
    return n;
}

/**
 * @brief 并行执行给定的函数 fn，使用 nt 个线程
 *
 * @param fn 要执行的函数，接受两个参数：线程 ID 和线程总数
 * @param nt 要使用的线程数量
 */
static void parallel_run(void (*fn)(int tid, int nt)) {
    if (pool_nt == 0) {
        // 如果没有线程池，则直接在主线程中执行任务
        fn(0, 1);
        return;
    }
    mutex_lock(&pool_lock);
    // 设置当前任务和线程数量
    pool_fn = fn, pool_done = 0, pool_gen++;
    // 唤醒所有线程开始执行任务
    cond_broadcast(&pool_cond);
    // 等待所有线程完成任务
    while (pool_done < pool_nt) {
        cond_wait(&pool_cond, &pool_lock);
    }
    mutex_unlock(&pool_lock);
}

int main(int argc, char **argv) {
    GPT2 model;
    gpt2_build_from_checkpoint(&model, "gpt2_124M.bin");
    const int n = 10; // Token limit.

    if (argc == 1) {
        printf("Provide at least one token.\n");
        exit(1);
    }
    if (argc > n) {
        printf("Too many tokens.\n");
        exit(1);
    }
    // 多线程初始化：worker 数量 = min(GPT_NT, THREADS, 可用 CPU 数)。
    // 用环境变量控制线程数，同一个二进制就能测 1/2/4 线程，避免多份构建混淆变量
    pool_nt            = THREADS;
    const char *nt_env = getenv("GPT_NT");
    if (nt_env != NULL) {
        int v = atoi(nt_env);
        if (v >= 1 && v < pool_nt) {
            pool_nt = v;
        }
    }
    int       ncpu  = 1;
    int       ncore = 0;
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    if (sched_getaffinity(0, sizeof(cpuset), &cpuset) == 0) {
        ncpu  = CPU_COUNT(&cpuset);
        ncore = physical_core_count(&cpuset);
    }
    if (pool_nt > ncpu) {
        pool_nt = ncpu;
    }
    if (pool_nt == 1) {
        pool_nt = 0; // 只有一个核（或 GPT_NT=1）：不 spawn，parallel_run 里直接在主线程执行
    }
    // 自旋只在“每个线程都能独占一个物理核”时才划算：
    // 若 4 个逻辑核只是 2 个物理核的超线程，自旋会和主线程抢同一个物理核（实测慢 18%）
    pool_spin = (pool_nt > 0 && ncore >= pool_nt) ? POOL_SPIN : 0;
    for (int i = 0; i < pool_nt; ++i) {
        spawn((void *)worker_main);
    }
    // 函数结束时，设置退出标志并唤醒所有线程
    atexit(pool_shutdown);

    int tokens[n];

    // 从命令行参数中读取输入的 token，并将其转换为整数存储在 tokens 数组中
    for (int i = 0; i < n; i++) {
        if (i + 1 < argc) {
            tokens[i] = strtol(argv[i + 1], NULL, 10);
        } else {
            tokens[i] = GPT2_EOT;
        }
    }

    // 从当前输入的 token 开始，逐步生成新的 token，直到达到指定的 token 数量 n
    for (int t = argc - 1; t < n; t++) {
        // 完成 GPT-2 模型的前向传播，计算当前输入 token 的概率分布
        // batch size 为 1，因为我们只处理一个序列
        gpt2_forward(&model, tokens, 1, t);
        // 获取当前时间步的概率分布，并从中采样下一个 token
        float *probs = model.acts.probs + (t - 1) * model.config.vocab_size;
        // 从概率分布中采样下一个 token 的索引
        int next_token = sample_mult(probs, model.config.vocab_size);
        tokens[t]      = next_token;

        printf("%d\n", tokens[t]);
        fflush(stdout);
    }

    gpt2_free(&model);

    return 0;
}
