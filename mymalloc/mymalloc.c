#include "mymalloc.h"
#include <stdint.h>

// 由于 __thread 在 freestanding 环境下不可用
// 正常 malloc 会做 thread-local 的 shard 缓存，避免频繁竞争全局锁
// 这里没有 TLS，只能用 shard 数组模拟线程本地存储，用栈地址（页号）做索引
// 收益来自：
// 1. shard_of() 让不同线程落在不同 shard，减少竞争
// 2. bin 按字节预算缓存空闲块（bin_keep_blocks），减少对全局 pool 的访问频率
static shard_t shards[NSHARD];
static pool_t  pools[NCLASS];

#ifdef MYMALLOC_STATS
struct mymalloc_stats mymalloc_stats;
#endif

/**
 * @brief 将 payload 压入空闲链表 head 的头部
 *
 * @param head 原始空闲链表头指针的地址
 * @param payload chunk 的 payload 指针，指向空闲块的起始位置
 */
static void list_push(free_node_t **head, void *payload) {
    if (payload == NULL) {
        return;
    }
    free_node_t *node = (free_node_t *)payload;
    node->next        = *head;
    *head             = node;
}

/**
 * @brief 从空闲链表 head 弹出一个节点，并返回其 payload 指针
 *
 * @param head 空闲链表头指针的地址
 * @return void* 返回弹出节点的 payload 指针，如果链表为空则返回 NULL
 */
static void *list_pop(free_node_t **head) {
    // 空链表返回 NULL
    if (*head == NULL) {
        return NULL;
    }
    // 取出第一个节点
    free_node_t *node = *head;
    *head             = node->next;
    return (void *)node;
}

/**
 * @brief 从链表取出 want 个节点，返回实际取出的数量，并将取出的节点组成的新链表头指针存储在
 * taken_head 中
 *
 * @param head 空闲链表头指针的地址
 * @param want 想要取出的节点数量
 * @param taken_head 取出的节点组成的新链表头指针的地址
 * @return uint32_t 实际取出的节点数量
 */
static uint32_t list_take(free_node_t **head, uint32_t want, free_node_t **taken_head) {
    uint32_t count = 0;
    *taken_head    = NULL;
    // 从链表中取出 want 个节点
    while (*head && count < want) {
        free_node_t *node = *head;
        *head             = node->next;
        node->next        = *taken_head;
        *taken_head       = node;
        ++count;
    }
    return count;
}

/**
 * @brief 把一条已经串好的空闲链 chain 整体接到 *head 的前面
 * @note list_push 只接受单个节点：它会把 node->next 改写成 *head，
 *       所以直接 push 一条链的头节点会把链的其余部分全部丢掉。
 *       这里走一遍找 tail，只在新建 chunk 时发生（每 chunk 一次，nobj ≤ 4092）。
 * @param head 目标空闲链表头指针的地址
 * @param chain 待拼接的链，可以为 NULL
 */
static void list_splice(free_node_t **head, free_node_t *chain) {
    if (chain == NULL) {
        return;
    }
    // 先走到链尾
    free_node_t *tail = chain;
    while (tail->next) {
        tail = tail->next;
    }
    // 接上
    tail->next = *head;
    *head      = chain;
}

/**
 * @brief 把已经 vmalloc 的 [base, base + CHUNK_SIZE) 的内存区域切成 nobj 个块，填充 chunk_hdr，所有
 * payload 串成一个空闲链表，返回链表头指针和实际切出的块数
 *
 * @param base vmalloc 返回的内存区域的起始地址
 * @param class_id 该 chunk 所属的 class_id
 * @param out 返回的空闲链表头指针
 * @param n 返回的实际切出的块数
 * @return int 0 表示成功，-1 表示失败
 */
static int chunk_init(void *base, unsigned class_id, free_node_t **out, uint32_t *n) {
    // 校验 base 地址页对齐
    if ((uintptr_t)base % PAGE_SIZE || cap_of(class_id) == 0 || block_size_of(class_id) == 0) {
        return -1;
    }

    // 计算每个块的大小
    size_t block_size = block_size_of(class_id);
    // 计算可以切出的块数
    uint32_t nobj = (CHUNK_SIZE - CHUNK_HDR_SIZE) / block_size;
    // 初始化 chunk_hdr
    chunk_hdr_t *hdr = (chunk_hdr_t *)base;
    hdr->class_id    = class_id;
    hdr->nobj        = nobj;
    hdr->magic       = CHUNK_MAGIC;
    hdr->self        = (uintptr_t)base;
    hdr->block_size  = cap_of(class_id) + sizeof(small_hdr_t);
    // 初始化空闲链表
    *out = NULL;
    // 头插法
    for (uint32_t i = 0; i < nobj; i++) {
        char *block         = (char *)base + CHUNK_HDR_SIZE + i * block_size;
        *(uintptr_t *)block = (uintptr_t)hdr | (class_id + 1); // 设置块头的 tag
        list_push(out, block + sizeof(small_hdr_t));           // payload 指针 = block + 8
    }
    *n = nobj;
    return 0;
}

/**
 * @brief vmalloc 一个 chunk 并调用 chunk_init 初始化，返回链表头指针和实际切出的块数
 *
 * @param class_id 指定的 class_id
 * @param out 切出的空闲链表头指针
 * @param n 实际切出的块数
 * @return int 0 表示成功，-1 表示失败，失败时 out 和 n 不会被修改
 */
static int chunk_create(unsigned class_id, free_node_t **out, uint32_t *n) {
    // 调用 vmalloc 分配一块内存
    void *base = vmalloc(NULL, CHUNK_SIZE);
    if (base == NULL) {
        return -1;
    }
    M5_STAT_ADD(vmalloc_calls, 1);
    M5_STAT_ADD(vmalloc_bytes, CHUNK_SIZE);
    M5_STAT_ADD(chunks, 1);
    // 调用 chunk_init 初始化
    int ret = chunk_init(base, class_id, out, n);
    if (ret != 0) {
        // 初始化失败，释放内存
        vmfree(base, CHUNK_SIZE);
        return -1;
    }
    return 0;
}

/**
 * @brief 从指定 class_id 的 pool 里取一批空闲块
 * @note 池空时先在锁外 chunk_create，再整条链发布回池，最后**只摘一批**给调用方
 * @param class_id 指定的 class_id
 * @param out 返回的一批空闲块（最多 REFILL_BATCH 个）
 * @param n 实际返回的块数
 * @return int 1 表示取到至少 1 块，0 表示 vmalloc 失败（真没内存）
 */
static int pool_refill(unsigned class_id, free_node_t **out, uint32_t *n) {
    *out = NULL;
    *n   = 0;

    spin_lock(&pools[class_id].lock);
    if (pools[class_id].head) {
        // 如果 pool 还有空闲块，直接从 pool 取出 REFILL_BATCH 个块
        *n = list_take(&pools[class_id].head, REFILL_BATCH, out);
        pools[class_id].n -= *n;
        spin_unlock(&pools[class_id].lock);
        return 1;
    }
    // pool 为空：先放锁，再建 chunk（绝不在持锁时 vmalloc）
    spin_unlock(&pools[class_id].lock);

    free_node_t *chain = NULL;
    uint32_t     nblk  = 0;
    if (chunk_create(class_id, &chain, &nblk) != 0) {
        return 0;
    }

    spin_lock(&pools[class_id].lock);
    // 整条链发布到 pool：必须 list_splice，list_push 会把其余 nobj-1 块丢掉
    list_splice(&pools[class_id].head, chain);
    pools[class_id].n += nblk;
    // 只回吐一批给调用方（bin），剩下的留在 pool 里给其它 shard
    *n = list_take(&pools[class_id].head, REFILL_BATCH, out);
    pools[class_id].n -= *n;
    spin_unlock(&pools[class_id].lock);
    return *n > 0;
}

/**
 * @brief 重新填充指定 shard 的指定 class_id 的 bin
 * @note 从 pool 批量取一批直接拼进 bin；返回 1 表示至少补到了 1 块，0 表示补不到（vmalloc 失败）
 * @param shard_id 指定的 shard_id
 * @param class_id 指定的 class_id
 * @return int 1 表示补货成功，0 表示内存不足
 */
static int bin_refill(unsigned shard_id, unsigned class_id) {
    free_node_t *batch = NULL;
    uint32_t     n     = 0;

    // 从 pool 取一批（pool 空时锁外建 chunk）
    if (pool_refill(class_id, &batch, &n) == 0) {
        return 0;
    }
    M5_STAT_ADD(refills, 1);
    M5_STAT_ADD(refill_blocks, n);

    spin_lock(&shards[shard_id].lock);
    // 把这一批拼进本 shard 的 bin（最多超出 bin_keep_blocks 的一倍，由后续 free 触发 trim）
    list_splice(&shards[shard_id].bins[class_id].head, batch);
    shards[shard_id].bins[class_id].n += n;
    spin_unlock(&shards[shard_id].lock);
    return 1;
}

/**
 * @brief 裁剪指定 shard 的指定 class_id 的 bin
 * @note 超过字节预算时一次还到“保留块数”（预算的一半），多余的空闲块释放回全局 pool
 * @param shard_id 指定的 shard_id
 * @param class_id 指定的 class_id
 */
static void bin_trim(unsigned shard_id, unsigned class_id) {
    free_node_t *excess_head = NULL;
    uint32_t     excess_n    = 0;

    spin_lock(&shards[shard_id].lock);
    uint32_t cur  = shards[shard_id].bins[class_id].n;
    uint32_t keep = bin_keep_blocks(class_id);
    // 一次还到 keep：如果只还到“刚好不超预算”，下一次 free 又会超限，
    // 变成“每 free 一次就抢一次 pool 锁”
    if (cur > keep) {
        excess_n = list_take(&shards[shard_id].bins[class_id].head, cur - keep, &excess_head);
        shards[shard_id].bins[class_id].n -= excess_n;
    }
    spin_unlock(&shards[shard_id].lock); // 先放 shard 锁，再拿 pool 锁（保持 3b 的锁顺序）

    if (excess_n == 0) {
        return;
    }
    M5_STAT_ADD(trims, 1);
    M5_STAT_ADD(trim_blocks, excess_n);
    // 将多余的空闲块还回全局 pool
    spin_lock(&pools[class_id].lock);
    list_splice(&pools[class_id].head, excess_head);
    pools[class_id].n += excess_n;
    spin_unlock(&pools[class_id].lock);
}

/**
 * @brief 分配指定大小的大块内存，返回指向 payload 的指针
 *
 * @param size 申请的内存大小
 * @return void* 指向 payload 的指针，如果分配失败返回 NULL
 */
static void *alloc_large(size_t size) {
    // size + 头部 + 页对齐再向上取整会溢出（SIZE_MAX 附近）：回绕后 len 变成小值，
    // 却给用户一个“能装 SIZE_MAX 字节”的指针 —— 必须直接返回 NULL。
    if (size > SIZE_MAX - sizeof(large_hdr_t) - (PAGE_SIZE - 1)) {
        return NULL;
    }
    // 计算需要 vmalloc 的长度，包含 large_hdr_t 的大小
    // 向上对齐到 PAGE_SIZE
    size_t len  = ALIGN_UP(size + sizeof(large_hdr_t), PAGE_SIZE);
    void  *base = vmalloc(NULL, len);
    if (base == NULL) {
        return NULL;
    }
    M5_STAT_ADD(vmalloc_calls, 1);
    M5_STAT_ADD(vmalloc_bytes, len);
    M5_STAT_ADD(large_allocs, 1);
    // 初始化 large_hdr_t
    large_hdr_t *hdr = (large_hdr_t *)base;
    hdr->length      = len;
    hdr->magic       = LARGE_MAGIC;
    // 返回 payload 指针
    return (char *)base + sizeof(large_hdr_t);
}

/**
 * @brief 释放大块内存，ptr 指向 payload，实际释放的内存区域是 [base, base + hdr->length)
 *
 * @param ptr 指向 payload 的指针
 */
static void free_large(void *ptr) {
    void        *base = (char *)ptr - sizeof(large_hdr_t);
    large_hdr_t *hdr  = (large_hdr_t *)base;
    // 校验 magic
    if (hdr->magic != LARGE_MAGIC) {
        // 错误的 free，忽略
        return;
    }
    M5_STAT_ADD(vmfree_calls, 1);
    M5_STAT_ADD(vmfree_bytes, hdr->length);
    vmfree(base, hdr->length);
}

/**
 * @brief 分配指定 class_id 的小块内存，返回指向 payload 的指针
 *
 * @param class_id 小块内存所属的 class_id
 * @return void* 指向 payload 的指针，如果分配失败返回 NULL
 */
static void *alloc_small(unsigned class_id) {
    unsigned s = shard_of(); // fast path 只碰 shards[s].lock

    // 只能因为“真的没内存”才返回 NULL：
    // bin_refill 补进来的块可能在重新加锁前就被同 shard 的其它线程抢光，
    // 这时不能直接返回 NULL（那是伪失败），要接着补、接着抢。
    for (;;) {
        spin_lock(&shards[s].lock);
        void *p = list_pop(&shards[s].bins[class_id].head);
        if (p) {
            // 只有真正取到块才减计数：否则 uint32_t 会从 0 下溢成 UINT32_MAX
            shards[s].bins[class_id].n--;
        }
        spin_unlock(&shards[s].lock);
        if (p) {
            M5_STAT_ADD(alloc_calls[class_id], 1);
            return p;
        }

        // 本地 bin 空（slow path）：从 pool 批量补一批再重试
        if (bin_refill(s, class_id) == 0) {
            return NULL; // vmalloc 失败，真的没有内存了
        }
    }
}

static void free_small(void *ptr, unsigned class_id) {
    // 跨线程 free 不做归属查找：直接进“释放者当前 shard”的同类 bin
    unsigned s = shard_of();

    spin_lock(&shards[s].lock);
    // 注意传的是 payload 地址 ptr，不是块起点（块起点会把块头盖成 next）
    list_push(&shards[s].bins[class_id].head, ptr);
    uint32_t cur = ++shards[s].bins[class_id].n;
    spin_unlock(&shards[s].lock);
    M5_STAT_ADD(free_calls[class_id], 1);

    // bin 的字节预算超了才批量还回全局池；自旋锁不可重入，必须放掉 shard 锁再 trim
    if (cur > 2 * bin_keep_blocks(class_id)) {
        bin_trim(s, class_id);
    }
}

/**
 * @brief 多处理器下安全的 malloc 实现
 * @note 用根据申请大小选择不同的分配策略，使用自旋锁保证线程安全
 * @param size 待分配的内存大小
 * @return void* 分配成功返回指向内存块的指针，失败返回 NULL
 */
void *mymalloc(size_t size) {
    // 大块直接向 vmalloc 要整段（无锁、可并行）；小块走 size class 的 shard
    return (size > LARGE_BLOCK_THRESHOLD) ? alloc_large(size) : alloc_small(class_of(size));
}

/**
 * @brief 释放 mymalloc 返回的指针
 * @note ptr 必须是某次分配返回的左端点；否则是未定义行为
 * @param ptr 待释放的内存块的 payload 起始地址
 */
void myfree(void *ptr) {
    if (ptr == NULL) {
        return;
    }
    // 块头就在 ptr 之前 8B：tag == 0 表示大块，tag == class + 1 表示小块
    uintptr_t hdr = *(uintptr_t *)((char *)ptr - sizeof(small_hdr_t));
    uint32_t  tag = (uint32_t)(hdr & TAG_MASK);
    if (tag == 0) {
        free_large(ptr);
    } else if (tag <= NCLASS) {
        free_small(ptr, tag - 1);
    }
    // tag > NCLASS 说明块头已被踩坏，直接丢弃，避免越界访问 shards[]
}
