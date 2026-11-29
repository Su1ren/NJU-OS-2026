// This is just a demonstration of how to write test cases.
// Write good test cases by yourself ;)

#include <mymalloc.h>
#include <pthread.h>
#include <testkit.h>

SystemTest(trivial, ((const char *[]){})) {
    int *p1 = mymalloc(4);
    tk_assert(p1 != NULL, "malloc should not return NULL");
    *p1 = 1024;

    int *p2 = mymalloc(4);
    tk_assert(p2 != NULL, "malloc should not return NULL");
    *p2 = 2048;

    tk_assert(p1 != p2, "malloc should return different pointers");
    tk_assert(*p1 * 2 == *p2, "value check should pass");

    myfree(p1);
    myfree(p2);
}

SystemTest(vmalloc, ((const char *[]){})) {
    void *p1 = vmalloc(NULL, 4096);
    tk_assert(p1 != NULL, "vmalloc should not return NULL");
    tk_assert((uintptr_t)p1 % 4096 == 0, "vmalloc should return page-aligned address");

    void *p2 = vmalloc(NULL, 8192);
    tk_assert(p2 != NULL, "vmalloc should not return NULL");
    tk_assert((uintptr_t)p2 % 4096 == 0, "vmalloc should return page-aligned address");
    tk_assert(p1 != p2, "vmalloc should return different pointers");

    vmfree(p1, 4096);
    vmfree(p2, 8192);
}

#define N 100000
static atomic_long alloc_ok;

void T_malloc() {
    for (int i = 0; i < N; i++) {
        if (mymalloc(0) != NULL) {
            atomic_fetch_add(&alloc_ok, 1);
        }
    }
}

SystemTest(concurrent, ((const char *[]){})) {
    // 计数放在测试里，不放进分配器：分配器里的全局原子计数器会让所有线程
    // 争抢同一条 cache line（实测 4 线程吞吐从 270 掉到 33 Mops/s）。
    pthread_t t1, t2, t3, t4;

    pthread_create(&t1, NULL, (void *(*)(void *))T_malloc, NULL);
    pthread_create(&t2, NULL, (void *(*)(void *))T_malloc, NULL);
    pthread_create(&t3, NULL, (void *(*)(void *))T_malloc, NULL);
    pthread_create(&t4, NULL, (void *(*)(void *))T_malloc, NULL);

    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
    pthread_join(t3, NULL);
    pthread_join(t4, NULL);

    tk_assert(atomic_load(&alloc_ok) == 4 * N, "all 4N allocations should succeed");
}
