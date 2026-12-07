#include "../testkit/testkit.h"

#include <dirent.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

/*
 * ---- 与 httpd 的接口约定（样例，只演示用法） ----
 *
 * 1. 测试自己 fork + exec 一个 ./httpd 子进程，因为 main 里的 accept 是死循环；
 * 2. 子进程里必须清掉 TK_RUN/TK_VERBOSE，否则它的 main 会直接 return；
 * 3. 服务器的 stdout/stderr 重定向到 /tmp 文件，日志用文本匹配来断言；
 * 4. 每个用例用独立端口；结束在 .fini 里 SIGKILL + waitpid，防止端口被占。
 *
 * 下面只给 3 个样例：CGI 正常路径、404、日志顺序。
 * 并发上限 / 403 / 500 / 资源泄漏 请照这个模式自己补。
 */

static pid_t server_pid = -1;
static char  server_logfile[64];

/* 启动服务器；返回 0 表示端口已可连接 */
static int start_server(int port, const char *logfile) {
    char port_str[16];
    snprintf(port_str, sizeof(port_str), "%d", port);
    snprintf(server_logfile, sizeof(server_logfile), "%s", logfile);

    pid_t pid = fork();
    tk_assert(pid >= 0, "fork failed");
    if (pid == 0) {
        /* 子进程：脱离测试模式，把日志写到文件，然后 exec 服务器本体 */
        unsetenv("TK_RUN");
        unsetenv("TK_VERBOSE");
        alarm(0); /* 别把 testkit 的超时 alarm 继承给服务器 */

        /* 父进程（测试用例）如果崩溃/超时，内核直接干掉服务器，避免残留进程占端口 */
        prctl(PR_SET_PDEATHSIG, SIGKILL);

        /* testkit 把 stdout 换成了 fmemopen 的 FILE*，必须在 fork 后重建，
           否则服务器的 printf 只会写进测试的内存缓冲区 */
        int fd = open(logfile, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) {
            _exit(1);
        }
        dup2(fd, STDOUT_FILENO);
        dup2(fd, STDERR_FILENO);
        if (fd > STDERR_FILENO) {
            close(fd);
        }
        stdout = fdopen(STDOUT_FILENO, "w");
        stderr = stdout;
        execl("./httpd", "httpd", port_str, NULL);
        _exit(127);
    }
    server_pid = pid;
    // 服务器已启动，父进程轮询 connect，直到端口可用（或超时）

    /* 轮询 connect 等就绪：探测连接不发请求，不会产生日志行 */
    for (int i = 0; i < 100; i++) {
        int                fd   = socket(AF_INET, SOCK_STREAM, 0);
        struct sockaddr_in addr = {
            .sin_family = AF_INET,
            .sin_port   = htons(port),
            .sin_addr   = {.s_addr = htonl(INADDR_LOOPBACK)},
        };
        int ok = connect(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0;
        close(fd);
        if (ok) {
            return 0;
        }
        usleep(20000);
    }
    return -1;
}

static void stop_server(void) {
    if (server_pid > 0) {
        kill(server_pid, SIGKILL);
        waitpid(server_pid, NULL, 0);
        server_pid = -1;
    }
}

/* 只发请求不读响应，用来构造"先慢后快"的并发场景 */
static int http_send(int port, const char *path) {
    int                fd   = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in addr = {
        .sin_family = AF_INET,
        .sin_port   = htons(port),
        .sin_addr   = {.s_addr = htonl(INADDR_LOOPBACK)},
    };
    tk_assert(connect(fd, (struct sockaddr *)&addr, sizeof(addr)) == 0, "connect :%d failed", port);

    char req[512];
    int  n = snprintf(req, sizeof(req), "GET %s HTTP/1.1\r\nHost: test\r\n\r\n", path);
    tk_assert(write(fd, req, (size_t)n) == n, "send request failed");
    return fd;
}

/* 读到对端关闭为止 */
static ssize_t http_recv(int fd, char *buf, size_t cap) {
    size_t used = 0;
    while (used < cap - 1) {
        ssize_t r = read(fd, buf + used, cap - 1 - used);
        if (r <= 0) {
            break;
        }
        used += (size_t)r;
    }
    buf[used] = '\0';
    close(fd);
    return (ssize_t)used;
}

static int log_has(const char *needle) {
    static char content[1 << 16];
    FILE       *f = fopen(server_logfile, "r");
    if (f == NULL) {
        return 0;
    }
    size_t n   = fread(content, 1, sizeof(content) - 1, f);
    content[n] = '\0';
    fclose(f);
    return strstr(content, needle) != NULL;
}

/*
 * 服务器是"先 close 再写日志"，所以客户端看到 EOF 时日志可能还没落盘，
 * 断言日志一定要轮询等待，不能读完响应就立刻检查。
 */
static int wait_for_log(const char *needle, int ms) {
    for (int i = 0; i < ms; i += 10) {
        if (log_has(needle)) {
            return 1;
        }
        usleep(10000);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 样例 1：CGI 正常路径 —— 响应内容 + 传参 + 日志状态码
// ---------------------------------------------------------------------------
UnitTest(cgi_echo) {
    tk_assert(start_server(19001, "/tmp/tk_m7_cgi.log") == 0, "server not ready on :19001");

    char resp[1 << 16];
    http_recv(http_send(19001, "/cgi-bin/echo?name=world"), resp, sizeof(resp));

    tk_assert(strncmp(resp, "HTTP/1.1 200", 12) == 0, "expect 200, got: %.40s", resp);
    tk_assert(strstr(resp, "QUERY_STRING=name=world") != NULL, "QUERY_STRING not passed to CGI");
    tk_assert(wait_for_log("[GET] [/cgi-bin/echo] [200]", 1000), "log line missing in %s",
              server_logfile);

    stop_server(); /* 收尾必须写在用例体内：.fini 在另一个进程里跑，看不到 server_pid */
}

// ---------------------------------------------------------------------------
// 样例 2：错误路径 —— 非法路径与不存在的脚本都是 404
// ---------------------------------------------------------------------------
UnitTest(not_found) {
    tk_assert(start_server(19002, "/tmp/tk_m7_404.log") == 0, "server not ready on :19002");

    char resp[4096];
    http_recv(http_send(19002, "/"), resp, sizeof(resp));
    tk_assert(strncmp(resp, "HTTP/1.1 404", 12) == 0, "GET / should be 404, got: %.40s", resp);

    http_recv(http_send(19002, "/cgi-bin/nonexist"), resp, sizeof(resp));
    tk_assert(strncmp(resp, "HTTP/1.1 404", 12) == 0, "missing script should be 404, got: %.40s",
              resp);

    tk_assert(wait_for_log("[GET] [/cgi-bin/nonexist] [404]", 1000), "404 not logged");

    stop_server();
}

// ---------------------------------------------------------------------------
// 样例 3：日志顺序 = 到达顺序（慢的先到，也要先打印）
// ---------------------------------------------------------------------------
static void write_script(const char *path, int ms) {
    FILE *f = fopen(path, "w");
    tk_assert(f != NULL, "cannot create %s", path);
    fprintf(
        f,
        "#!/bin/sh\n"
        "sleep 0.%03d\n"
        "printf 'HTTP/1.1 200 OK\\r\\nContent-Length: 2\\r\\nConnection: close\\r\\n\\r\\nok'\n",
        ms);
    fclose(f);
    tk_assert(chmod(path, 0755) == 0, "chmod %s failed", path);
}

static void order_cleanup(void) {
    unlink("cgi-bin/_tk_slow");
    unlink("cgi-bin/_tk_fast");
}

UnitTest(log_order, .fini = order_cleanup) {
    write_script("cgi-bin/_tk_slow", 300);
    write_script("cgi-bin/_tk_fast", 50);
    tk_assert(start_server(19003, "/tmp/tk_m7_order.log") == 0, "server not ready on :19003");

    /* 慢的先到、快的后到：完成顺序是 fast -> slow，日志必须是 slow -> fast */
    int slow = http_send(19003, "/cgi-bin/_tk_slow");
    usleep(50000);
    int fast = http_send(19003, "/cgi-bin/_tk_fast");

    char resp[4096];
    http_recv(slow, resp, sizeof(resp));
    http_recv(fast, resp, sizeof(resp));

    tk_assert(wait_for_log("[/cgi-bin/_tk_fast]", 1000), "fast request not logged");

    static char log[1 << 16];
    FILE       *f = fopen("/tmp/tk_m7_order.log", "r");
    tk_assert(f != NULL, "cannot open log");
    size_t n = fread(log, 1, sizeof(log) - 1, f);
    log[n]   = '\0';
    fclose(f);

    char *p_slow = strstr(log, "[/cgi-bin/_tk_slow]");
    char *p_fast = strstr(log, "[/cgi-bin/_tk_fast]");
    tk_assert(p_slow != NULL && p_fast != NULL, "both requests should be logged:\n%s", log);
    tk_assert(p_slow < p_fast, "log order must follow arrival order:\n%s", log);

    stop_server();
}

/* ---------- 通用：写任意 body 的 CGI 脚本（403/500 用例要用） ---------- */
/* 注意用 fputs 而不是 fprintf：body 里可能出现 % 字符 */
// 给 path 写一个简单的 CGI 脚本，内容是 body，权限 0755
static void write_raw_script(const char *path, const char *body) {
    FILE *f = fopen(path, "w");
    fputs("#!/bin/sh\n", f); // 设置 shebang，保证 exec 成功
    fputs(body, f);
    fclose(f);
    chmod(path, 0755); // 权限设置，不然 CGI 可能无法执行
}

static void cleanup_403(void) {
    unlink("cgi-bin/_tk_403");
}

UnitTest(cgi_403, .fini = cleanup_403) {
    write_raw_script("cgi-bin/_tk_403", "printf 'HTTP/1.1 403 Forbidden\\r\\nContent-Length: "
                                        "9\\r\\nConnection: close\\r\\n\\r\\nForbidden'\n");
    tk_assert(start_server(19004, "/tmp/tk_m7_403.log") == 0, "server not ready");

    char resp[4096];
    http_recv(http_send(19004, "/cgi-bin/_tk_403"), resp, sizeof(resp));

    /* 关键点：不能因为"脚本退出码/状态行是 403"就当执行失败改成 500 */
    tk_assert(strncmp(resp, "HTTP/1.1 403", 12) == 0, "403 should be forwarded, got %.40s", resp);
    tk_assert(wait_for_log("[/cgi-bin/_tk_403] [403]", 1000), "log should record 403");

    stop_server();
}

static void cleanup_500(void) {
    unlink("cgi-bin/_tk_exit1");
    unlink("cgi-bin/_tk_nox");
}

UnitTest(cgi_500, .fini = cleanup_500) {
    write_raw_script("cgi-bin/_tk_exit1", "exit 1\n"); /* 一个字节都不输出就非零退出 */
    write_raw_script("cgi-bin/_tk_nox", "echo should-not-run\n");
    chmod("cgi-bin/_tk_nox", 0644); /* 存在但不可执行 */

    tk_assert(start_server(19005, "/tmp/tk_m7_500.log") == 0, "server not ready");

    char resp[4096];
    http_recv(http_send(19005, "/cgi-bin/_tk_exit1"), resp, sizeof(resp));
    tk_assert(strncmp(resp, "HTTP/1.1 500", 12) == 0, "exit 1 -> 500, got %.40s", resp);

    http_recv(http_send(19005, "/cgi-bin/_tk_nox"), resp, sizeof(resp));
    tk_assert(strncmp(resp, "HTTP/1.1 500", 12) == 0, "not executable -> 500, got %.40s", resp);

    tk_assert(wait_for_log("[/cgi-bin/_tk_exit1] [500]", 1000), "500 not logged");

    stop_server();
}

#define CONC_DIR "/tmp/tk_m7_conc" // 并发标记目录：CGI 进入时 touch，退出时 rm

// 计数 CONC_DIR 下的文件数（每个 CGI 进程 touch 一个文件作为标记）
static int count_markers(void) {
    DIR *d = opendir(CONC_DIR);
    // 读取目录项除了 "." 和 ".." 的数量
    int count = 0;
    if (d) {
        struct dirent *entry;
        while ((entry = readdir(d)) != NULL) {
            if (strcmp(entry->d_name, ".") != 0 && strcmp(entry->d_name, "..") != 0) {
                count++;
            }
        }
        closedir(d);
    }
    return count;
}

static void cleanup_conc(void) {
    // 删除 CONC_DIR 下的所有文件
    DIR *d = opendir(CONC_DIR);
    if (d) {
        struct dirent *entry;
        // 直接删除所有文件，不递归删除子目录
        while ((entry = readdir(d)) != NULL) {
            if (strcmp(entry->d_name, ".") != 0 && strcmp(entry->d_name, "..") != 0) {
                char filepath[512];
                snprintf(filepath, sizeof(filepath), "%s/%s", CONC_DIR, entry->d_name);
                unlink(filepath);
            }
        }
        closedir(d);
    }
    rmdir(CONC_DIR);            // 标记目录本身也要删掉
    unlink("cgi-bin/_tk_conc"); // 临时 CGI 脚本别忘了，否则会留在仓库里
}

UnitTest(concurrency, .fini = cleanup_conc) {
    if (system("mkdir -p " CONC_DIR) != 0) {
        tk_assert(0, "cannot create %s", CONC_DIR);
    }
    write_raw_script(
        "cgi-bin/_tk_conc",
        "touch " CONC_DIR "/$$\n" /* 进入：放标记 */
        "sleep 0.20\n"
        "rm -f " CONC_DIR "/$$\n" /* 退出：删标记 */
        "printf 'HTTP/1.1 200 OK\\r\\nContent-Length: 2\\r\\nConnection: close\\r\\n\\r\\nok'\n");

    tk_assert(start_server(19006, "/tmp/tk_m7_conc.log") == 0, "server not ready");

    enum { N = 8 };
    int fd[N];
    for (int i = 0; i < N; i++) {
        fd[i] = http_send(19006, "/cgi-bin/_tk_conc"); /* 只发不读，让 8 个请求同时在飞 */
    }

    // 轮询 CONC_DIR 下的文件数，记录最大值，直到所有 CGI 都退出
    int max_seen = 0, alive = N;
    /* TODO:
       while (alive > 0) {
           poll(fd[], N, 10);                      // 10ms 超时，顺便当采样间隔
           max_seen = max(max_seen, count_markers());
           对每个 POLLIN 的 fd：read 到 0 → close → --alive
       }
    */
    //
    while (alive > 0) {
        // poll 轮询 fd 数组，10 ms 超时
        struct pollfd fds[N];
        for (int i = 0; i < N; i++) {
            fds[i].fd     = fd[i];
            fds[i].events = POLLIN;
        }
        poll(fds, N, 10);
        max_seen = (max_seen > count_markers()) ? max_seen : count_markers();
        // 每个 POLLIN 的 fd：read 到 0 → close → --alive
        for (int i = 0; i < N; i++) {
            if (fds[i].revents & POLLIN) {
                char    buf[1024];
                ssize_t r = read(fd[i], buf, sizeof(buf));
                // 读完了就关闭 fd，标记已关闭
                if (r <= 0) {
                    close(fd[i]);
                    fd[i] = -1; // 标记已关闭
                    alive--;
                }
            }
        }
    }
    tk_assert(max_seen <= 4, "at most 4 CGI may run in parallel, saw %d", max_seen);
    tk_assert(max_seen >= 2, "requests did not run in parallel (saw %d)", max_seen);
    tk_assert(wait_for_log("[/cgi-bin/_tk_conc] [200]", 1000), "requests not logged");

    stop_server(); /* 整个用例 ≈ 0.5s，远低于 5s 上限 */
}

// 检查服务器是否有 fd 泄漏
// 读取 procfs 的 /proc/<pid>/fd 目录，统计条目数（跳过 . / ..）
static int count_fds(pid_t pid) {
    char dir[64];
    snprintf(dir, sizeof(dir), "/proc/%d/fd", (int)pid);
    /* TODO: opendir + 数条目（跳过 . / ..） */
    DIR *d = opendir(dir);
    if (d == NULL) {
        return -1;
    }
    int            count = 0;
    struct dirent *entry;
    while ((entry = readdir(d)) != NULL) {
        if (strcmp(entry->d_name, ".") != 0 && strcmp(entry->d_name, "..") != 0) {
            count++;
        }
    }
    closedir(d);
    return count;
}

// 检查服务器是否有僵尸 CGI 进程残留
static int count_zombie_children(pid_t pid) {
    /* CGI 子进程都是服务器主线程 fork 出来的，主线程的 tid 就等于 pid */
    char path[64];
    snprintf(path, sizeof(path), "/proc/%d/task/%d/children", (int)pid, (int)pid);

    FILE *f = fopen(path, "r");
    if (f == NULL) {
        return -1; /* 读不到就报错，不能默默返回 0 假装没僵尸 */
    }

    char buf[1024];
    if (fgets(buf, sizeof(buf), f) == NULL) {
        fclose(f);
        return 0;
    }
    fclose(f);

    int zombies = 0;
    // 每一行都是一个子进程的 pid，检查 /proc/<pid>/stat 的状态字段是否是 Z（僵尸）
    for (char *tok = strtok(buf, " \n"); tok != NULL; tok = strtok(NULL, " \n")) {
        char stat_path[64];
        snprintf(stat_path, sizeof(stat_path), "/proc/%s/stat", tok);

        FILE *sf = fopen(stat_path, "r");
        if (sf == NULL) {
            continue; /* 已经退出了 */
        }
        char stat[256] = "";
        if (fgets(stat, sizeof(stat), sf) != NULL) {
            char *state = strchr(stat, ')'); /* 格式: pid (comm) S ... */
            if (state != NULL && state[1] == ' ' && state[2] == 'Z') {
                zombies++;
            }
        }
        fclose(sf);
    }
    return zombies;
}

/* fd 数会随"正在处理的连接"瞬时波动，连续两次采样相同才算稳定 */
static int stable_fd_count(pid_t pid) {
    int prev = count_fds(pid);
    for (int i = 0; i < 100; i++) {
        usleep(10000);
        int cur = count_fds(pid);
        if (cur == prev && cur > 0) {
            return cur;
        }
        prev = cur;
    }
    return prev;
}

UnitTest(no_leak) {
    tk_assert(start_server(19007, "/tmp/tk_m7_leak.log") == 0, "server not ready");

    /* 就绪探测那一条连接可能还在收尾，等 fd 数稳定再取基准值 */
    int before = stable_fd_count(server_pid);

    char resp[1 << 16];
    for (int i = 0; i < 30; i++) {
        http_recv(http_send(19007, "/cgi-bin/echo?n=leak"), resp, sizeof(resp));
    }

    int after = stable_fd_count(server_pid);
    tk_assert(after == before, "fd leak: %d -> %d", before, after);
    tk_assert(count_zombie_children(server_pid) == 0, "zombie CGI processes left behind");

    stop_server();
}
