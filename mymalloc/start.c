#include "mymalloc.h"

#if defined(FREESTANDING)

// This checks whether your code works for
// freestanding environments.

// 内联汇编写 mmap 和 munmap 的 syscall 指令，避免依赖 libc 的 mmap/munmap
#define SYS_write      1
#define SYS_mmap       9
#define SYS_munmap     11
#define SYS_exit_group 231

#define FS_PROT_READ   0x1
#define FS_PROT_WRITE  0x2
#define FS_MAP_PRIVATE 0x02
#define FS_MAP_ANON    0x20

// 定义 6 参数的 syscall 指令，号在 rax，参数 rdi rsi rdx r10 r8 r9，返回 rax。
// rcx、r11 可能被硬件修改
static inline long fs_syscall6(long n, long a1, long a2, long a3, long a4, long a5, long a6) {
    // syscall 指令的 ABI：号在 rax，参数 rdi rsi rdx r10 r8 r9，返回 rax。
    // rcx 和 r11 被指令破坏。第 4 个参数用 r10（不是 SysV 的 rcx）。
    register long r10 __asm__("r10") = a4;
    register long r8 __asm__("r8")   = a5;
    register long r9 __asm__("r9")   = a6;
    long          ret;
    __asm__ volatile("syscall"
                     : "=a"(ret)
                     : "a"(n), "D"(a1), "S"(a2), "d"(a3), "r"(r10), "r"(r8), "r"(r9)
                     : "rcx", "r11", "memory");
    return ret;
}

// 判断 syscall 返回值是否表示失败，内核用 [-4095, -1] 表示 -errno
static inline int fs_failed(long ret) {
    // 内核用 [-4095, -1] 表示 -errno
    return (unsigned long)ret >= (unsigned long)-4095;
}

void *vmalloc(void *addr, size_t length) {
    long ret = fs_syscall6(SYS_mmap, (long)addr, (long)length, FS_PROT_READ | FS_PROT_WRITE,
                           FS_MAP_PRIVATE | FS_MAP_ANON, -1, 0);
    return fs_failed(ret) ? NULL : (void *)ret;
}

void vmfree(void *addr, size_t length) {
    fs_syscall6(SYS_munmap, (long)addr, (long)length, 0, 0, 0, 0);
}

// -nostartfiles 下，crt0.o 不会提供 _start，得自己写一个
// _start 里可以调用 vmalloc/vmfree 做自检。
__attribute__((noreturn)) void _start() {
    fs_syscall6(SYS_exit_group, 0, 0, 0, 0, 0, 0);
    __builtin_unreachable();
}

int main() {
    return 0;
}

#else

#include <sys/mman.h>

/**
 * @brief 分配指定长度的内存块，返回指向该内存块的指针
 *
 * @param addr 内存区域的起始地址，如果为 NULL，则由系统选择地址
 * @param length 内存区域长度，按照页大小（4096 字节）对齐
 * @return void* 分配成功返回指向内存块的指针，失败返回 NULL
 */
void *vmalloc(void *addr, size_t length) {
    // length must be aligned to page size (4096).
    void *result = mmap(addr, length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (result == MAP_FAILED) {
        return NULL;
    }
    return result;
}

/**
 * @brief 释放指定长度的内存块
 *
 * @param addr 释放的内存块的起始地址
 * @param length 需要释放的内存块的长度，按照页大小（4096 字节）对齐
 */
void vmfree(void *addr, size_t length) {
    munmap(addr, length);
}

#endif
