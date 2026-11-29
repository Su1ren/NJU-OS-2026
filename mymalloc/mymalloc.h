#include <assert.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

#if defined(FREESTANDING)
// x86_64 下调用 syscall SYS_gettid  = 186 获取线程 ID，返回值是一个非负整数
static inline int gettid_(void) {
    int tid;
    __asm__ volatile("syscall" : "=a"(tid) : "a"(186) : "rcx", "r11", "memory");
    return tid;
}
#else
#include <sys/syscall.h>
#include <unistd.h>

// 用 syscall(SYS_gettid) 而不是 gettid()：glibc 的 gettid() 声明在 _GNU_SOURCE 之下，
// 本头文件可能在任何 <stdio.h> / <pthread.h> 之后被包含，那时 _GNU_SOURCE 已经失效，
// 会退化成隐式声明（-Wimplicit-function-declaration）。syscall() 在 __USE_MISC 下就有声明。
static inline int gettid_(void) {
    return (int)syscall(SYS_gettid);
}
#endif

// 自旋锁
typedef struct {
    atomic_int status; // 0 表示未锁定，1 表示已锁定
} spinlock_t;

#define LOCKED    1
#define UNLOCKED  0
#define PAGE_SIZE 4096
// align 必须是 2 的幂。必须先把 align 提升到 size_t：若 align 是 unsigned 常量，
// ~((align) - 1) 在 32 位里求值后零扩展，会把地址/长度的高 32 位清零
// （实测 ALIGN_UP(0x123456789abc, 4096u) == 0x5678a000）。
#define ALIGN_UP(size, align) (((size) + (size_t)(align) - 1) & ~((size_t)(align) - 1))
#define LARGE_BLOCK_THRESHOLD 8192u // 大块内存分配的阈值，超过该值使用大块分配策略
#define MIN_BLOCK             16u // 最小分配块大小，8B 对齐，至少 16B（8B 用于存储 chunk_base | (class+1)）

// 每个 (shard, class) 最多缓存多少字节的空闲块。按字节而不是按块数：
// 如果按块数，class 39（8 KiB/块）一个 shard 就能驻留 32×8 KiB = 256 KiB，
// 线程反复生灭时会把内存“钉”在各个 shard 里。
#define BIN_BUDGET_BYTES 65536u
#define BIN_MIN_BLOCKS   2u
#define BIN_MAX_BLOCKS   64u
#define REFILL_BATCH     16u // 每次从全局池 refill 到 shard 的 bin 的块数

// 按照大小分块申请的内存
// 一块内存只能来自大块直接获取，或者来自 chunk 中的小块
// 小块的 chunk（vmalloc 得到，64 KiB，页对齐）
// 偏移 0        +---------------------------+
//               | chunk_hdr_t (64 B)        |   magic / class / block_size / nobj / self
// 偏移 64       +---------------------------+
//               | 8B hdr | payload (cap B)  |   block 0
//               +---------------------------+
//               | 8B hdr | payload (cap B)  |   block 1
//               ...                          |
//               +---------------------------+
//               | 尾部 < block_size 的浪费    |
// 偏移 65536    +---------------------------+

// 单个小块：   [ hdr: chunk_base | (class+1) ][ payload ... ]
//                                         ^ 返回给用户的 ptr（8 字节对齐）

// 大块：       [ length (8B) ][ magic (8B) ][ payload ... ]
//                                 ^ ptr-8 = magic，低 12 位为 0

// 小块内存头 hdr：8B
#define CHUNK_MASK (~(uintptr_t)(PAGE_SIZE - 1))
#define TAG_MASK   0xFFFu // chunk 基地址按 4096B 对齐，低 12 位可用于存储标记
#define NCLASS     40

typedef struct {
    uintptr_t hdr; // chunk_base | (class+1)；保留给大块的是 tag==0，不是 class 0
} small_hdr_t;

_Static_assert(sizeof(small_hdr_t) == 8, "small_hdr_t size must be 8 bytes");
_Static_assert(MIN_BLOCK == sizeof(small_hdr_t) + 8, "最小块 = 8B 头 + 8B 最小 payload");
_Static_assert(NCLASS < 4095, "class + 1 必须能够存储在 12 位中");

// ---- 尺寸档位：正向（size -> class）与反向（class -> cap / block_size）----
// 正向：对任意 size_t 都有定义；0 按最小档处理，> 8192 视为调用方漏了大块分流。
static inline unsigned class_of(size_t x) {
    if (x == 0)
        return 0; // malloc(0) 落到 class 0（cap = 8，block = 16）
    if (x <= 128)
        return (unsigned)((x + 7) >> 3) - 1;
    unsigned e    = 63 - __builtin_clzll(x); // floor(log2 x)
    unsigned step = 1u << (e - 2);
    unsigned cap  = (unsigned)((x + step - 1) & ~(size_t)(step - 1));
    unsigned c    = 16 + 4 * (e - 7) + (cap / step - 5);
    if (c >= NCLASS)
        __builtin_trap(); // x > 8192：调用方应先走 vmalloc 大块路径
    return c;
}

// 反向 1：class -> payload 容量 cap
static inline unsigned cap_of(unsigned c) {
    if (c < 16)
        return (c + 1) * 8;
    unsigned e    = 7 + (c - 16) / 4;
    unsigned step = 1u << (e - 2);
    return ((c - 16) % 4 + 5) * step;
}

// 反向 2：class -> 块步长（含 8B 块头），用于 nobj = (CHUNK_SIZE - CHUNK_HDR_SIZE) / block_size
static inline unsigned block_size_of(unsigned c) {
    return cap_of(c) + (unsigned)sizeof(small_hdr_t);
}

// bin 的“保留块数”：预算的一半按块大小折算，再夹在 [BIN_MIN_BLOCKS, BIN_MAX_BLOCKS]
// - 小块：块多但总字节小（class 0 -> 64 块 = 1 KiB）
// - 大块：块少（class 39 -> 4 块 ≈ 32 KiB），避免单个 shard 驻留太多大块
static inline uint32_t bin_keep_blocks(unsigned c) {
    uint32_t bs = block_size_of(c);
    uint32_t k  = (BIN_BUDGET_BYTES / 2) / bs;
    if (k < BIN_MIN_BLOCKS)
        k = BIN_MIN_BLOCKS;
    if (k > BIN_MAX_BLOCKS)
        k = BIN_MAX_BLOCKS;
    return k;
}

// 大块内存头：16B
// myfree 把 ptr-8 处的整个 8 字节当作 tag 解码（tag == 0 即大块），
// 所以 magic 的低 12 位必须为 0；高位只是签名，可任取，但要求非 0 且固定。
// 小端下 hexdump 显示为 00 00 N E R I U S（"SUIREN" 反向）。
#define LARGE_MAGIC 0x53554952454E0000ull // "SUIREN" + 两个 \0

typedef struct {
    size_t    length; // vmalloc 的页对齐长度
    uintptr_t magic;  // 大块内存的魔数，低 12 位为 0
} large_hdr_t;        // 16B，用户指针 = base + 16，16B 对齐

_Static_assert((TAG_MASK + 1) == PAGE_SIZE, "tag 位宽必须等于页内偏移位宽");
_Static_assert((LARGE_MAGIC & TAG_MASK) == 0, "LARGE_MAGIC 低 12 位必须为 0");
_Static_assert(LARGE_MAGIC != 0, "LARGE_MAGIC 不能为 0，否则无法校验");
_Static_assert(sizeof(large_hdr_t) == 16, "large_hdr_t size must be 16 bytes");

// uintptr_t h   = *(uintptr_t *)((char *)ptr - 8);
// uint32_t  tag = (uint32_t)(h & TAG_MASK);
/* tag == 0 → 大块（base = ptr-16, len = hdr->length）
   tag >= 1 → 小块，class = tag - 1，chunk = h & CHUNK_MASK */

// chunk 头：分配在堆
#define CHUNK_SIZE     65536u     // 64 KiB
#define CHUNK_HDR_SIZE 64u        // chunk_hdr_t 的大小，64B
#define CHUNK_MAGIC    0xDEADBEEF // chunk_hdr_t 的魔数

typedef struct {
    uint32_t  magic; // 魔数，固定值 0xDEADBEEF
    uint32_t  class_id;
    uint32_t  block_size; // 步长 = cap + 8（含 8B 块头）；chunk 只服务小块
    uint32_t  nobj;       // 本 chunk 切出的块数 = (CHUNK_SIZE - CHUNK_HDR_SIZE) / block_size
    uintptr_t self;       // chunk 的基地址，低 12 位为 0
    uintptr_t _pad[(CHUNK_HDR_SIZE - 24) / 8]; // 填充到 64B
} chunk_hdr_t;

_Static_assert(sizeof(chunk_hdr_t) == CHUNK_HDR_SIZE, "chunk_hdr_t size must be 64 bytes");
_Static_assert(CHUNK_HDR_SIZE <= PAGE_SIZE, "chunk 头必须落在第一个页内");
_Static_assert(CHUNK_SIZE % PAGE_SIZE == 0, "vmalloc 要求长度是 PAGE_SIZE 的整数倍");
_Static_assert(CHUNK_SIZE > CHUNK_HDR_SIZE, "chunk 至少要能切出一块");

// 用单链表串联空闲块
// 空闲链表节点复用 payload 的前 8B，存储 next 指针
// 即空闲数据本身
typedef struct free_node {
    struct free_node *next; // 写在 payload 的前 8B
} free_node_t;

// 一个（shard，class）的本地缓存，存储了该 class 的空闲块链表
typedef struct {
    free_node_t *head; // 空闲链表头，指向某块的 payload 起点
    uint32_t     n;    // 当前缓存数量，可以在 fast path 中判断上限
    uint32_t     _pad; // 填充到 16B
} bin_t;               // 16B

// shard(分片) 是 mymalloc 的核心数据结构，存储了 NCLASS 个小块的空闲链表
// 上锁顺序：先锁 shard，再锁 pool，避免死锁
typedef struct {
    bin_t bins[NCLASS]; // 小块的空闲链表数组
    spinlock_t lock; // 保护 bins 的自旋锁，同一 shard 被两个 tid 同时访问时需要加锁
} __attribute__((aligned(64))) shard_t; // 648B -> 对齐到 64B 后 sizeof = 704B：
// 否则相邻两个 shard 的 bins 尾部会和下一个 shard 的 lock 共用一条 cache line，
// 跨 shard 的伪共享会把“分片”的效果抵消掉。

// pool_t 是 mymalloc 的顶层数据结构
typedef struct { // 每个 class 的全局池（slow path）
    free_node_t *head;
    uint32_t     n;
    uint32_t     _pad;
    spinlock_t   lock;                 // 保护该 class 全局空闲链的自旋锁（slow path）
} __attribute__((aligned(64))) pool_t; // 24B -> 64B：两个 pool 的锁不会挤在同一条 cache line

#ifndef SHARD_BITS
// 2^6 = 64 个 shard：实测 16 线程时 16 片会退化到 74~152 ns，64 片稳定 ~17 ns
#define SHARD_BITS 6u
#endif
#define NSHARD (1u << SHARD_BITS) // shard 的数量，必须是 2 的幂

// ---- 步骤 5：可关闭的统计（-DMYMALLOC_STATS 打开；OJ / check 产物里必须消失）----
// 计数器用 __atomic_fetch_add 累加，多线程跑也能得到准确值；打开后会有测量开销，
// 所以性能数据只用于“同一开关下的横向对比”，不要和关闭统计的数字直接比。
#ifdef MYMALLOC_STATS
struct mymalloc_stats {
    unsigned long lock_ops;      // spin_lock 调用次数
    unsigned long lock_spins;    // CAS 失败次数（争抢强度）
    unsigned long vmalloc_calls; // chunk_create + alloc_large 的 vmalloc 次数
    unsigned long vmalloc_bytes;
    unsigned long vmfree_calls; // free_large 的 vmfree 次数
    unsigned long vmfree_bytes;
    unsigned long chunks; // 建过多少个 chunk
    unsigned long large_allocs;
    unsigned long refills;       // bin_refill 次数
    unsigned long refill_blocks; // 往 bin 里补了多少块
    unsigned long trims;         // bin_trim 次数
    unsigned long trim_blocks;   // 还回 pool 多少块
    unsigned long alloc_calls[NCLASS];
    unsigned long free_calls[NCLASS];
};
extern struct mymalloc_stats mymalloc_stats;

#define M5_STAT_ADD(field, v)                                                                      \
    __atomic_fetch_add(&mymalloc_stats.field, (unsigned long)(v), __ATOMIC_RELAXED)
#else
#define M5_STAT_ADD(field, v) ((void)0)
#endif

// 锁定传入的自旋锁：test-and-test-and-set
// 先普通读（不发 RFO），脏了才 CAS，并在失败时 pause；
// 比“无条件 CAS 自旋”的总线/一致性流量小很多。
static inline void spin_lock(spinlock_t *lock) {
    M5_STAT_ADD(lock_ops, 1);
    for (;;) {
        if (atomic_load_explicit(&lock->status, memory_order_relaxed) == UNLOCKED) {
            int expected = UNLOCKED;
            if (atomic_compare_exchange_strong_explicit(
                    &lock->status, &expected, LOCKED, memory_order_acquire, memory_order_relaxed)) {
                return;
            }
        }
        M5_STAT_ADD(lock_spins, 1);
#if defined(__x86_64__) || defined(__i386__)
        __asm__ volatile("pause" ::: "memory"); // 让出流水线/降低总线压力
#endif
    }
}

// 解锁传入的自旋锁
static inline void spin_unlock(spinlock_t *lock) {
    atomic_store_explicit(&lock->status, UNLOCKED, memory_order_release);
}

// 自实现的多线程安全的 malloc 和 free 函数
void *mymalloc(size_t size);
void  myfree(void *ptr);

// 可以调用这两个函数用于实现 mymalloc 和 myfree 的底层内存分配和释放
void *vmalloc(void *addr, size_t length);
void  vmfree(void *addr, size_t length);

// 获取当前线程的 shard 索引。
// 用“栈地址”当线程标识：每个线程的栈是不同的一段虚拟地址，取页号（>> 12）后哈希。
// 为什么不用 gettid：
//   1. gettid 是一次系统调用（~70 ns），而一次 malloc 本身才几十 ns，等于把开销翻倍；
//   2. freestanding 下没有 TLS，没法把 tid 缓存起来（函数内 static 是进程级共享的）。
// 为什么栈地址够了：本设计里 free 进“释放者当前 shard”，并不要求 malloc/free 落在
// 同一个 shard，所以线程标识只要“大多数时候按线程稳定”即可。
// 代价：同一线程栈深变化超过 4 KiB 时会换 shard，只损失局部性，不影响正确性。
// 需要做对照实验时，编译加 -DM5_SHARD_BY_TID 切回 gettid。
static inline unsigned shard_of(void) {
#ifdef M5_SHARD_BY_TID
    uintptr_t t = (uintptr_t)gettid_();
#else
    uintptr_t t = (uintptr_t)&t >> 12; // 栈地址的页号：不同线程的栈页号不同
#endif
    // 斐波那契哈希：取乘积的高位。相邻线程栈相差 8 MiB 时分布最匀
    // （实测 16 线程落到 14~15 个不同 shard，最坏 2 个线程共用 1 个；
    //   原来的 xorshift 混合只有 9~12 个，最坏 3 个）
    return (unsigned)((t * 0x9E3779B97F4A7C15ULL) >> (64 - SHARD_BITS));
}
