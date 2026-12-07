#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

// Don't include these in another file.
#include "thread-sync.h"
#include "thread.h"

#define BUFFER_SIZE       4096
#define MAX_PATH_LENGTH   1024
#define MAX_METHOD_LENGTH 15 // 最长常见方法 OPTIONS(7)，留足余量
#define DEFAULT_PORT      8080
#define CGI_PREFIX        "/cgi-bin/" // URL 前缀；磁盘上对应相对目录 cgi-bin/
#define THREADS           4
#define QUEUE_CAPACITY    1024

typedef enum {
    PARSE_OK = 0,
    PARSE_BAD_REQUEST, // 请求行畸形：没有 CRLF、字段缺失/多余、字段超长
    PARSE_NOT_FOUND, // 请求行合法，但路径不该被服务（非 /cgi-bin/、含 .. 等）→ 404
} parse_result_t;

// Revise this.
void handle_request(int client_socket, long seq);

// Call this.
void log_request(const char *method, const char *path, int status_code);

static parse_result_t parse_request(const char *request, char *method, char *path,
                                    char *query_string);

static void log_in_order(long seq, const char *method, const char *path, int status_code);

// 用任务队列 + 条件变量 + 互斥锁实现请求处理分发
typedef struct {
    int  fd;  // 连接 fd
    long seq; // 请求序号，accept 时分配，全局递增，从 0 开始
} task_t;

task_t  q[QUEUE_CAPACITY]; // 环形队列
int     q_head;      // 环形队列头索引，指向下一个要被 worker 线程取出的任务
int     q_tail;      // 环形队列尾索引，指向下一个要被主线程放入的任务
int     q_count;     // 队列中当前任务数
mutex_t q_mutex;     // 控制对任务队列的访问，处理请求不进入临界区
cond_t  q_not_empty; // 队列非空条件变量，唤醒 worker 线程处理请求
cond_t  q_not_full;  // 队列非满条件变量，唤醒主线程继续 accept 连接

mutex_t log_mutex;   // 日志互斥锁，保证日志不会被多线程打乱
cond_t  log_cond;    // 日志条件变量，保证日志按请求顺序输出
long    next_to_log; // 下一个要输出日志的请求序号
long    next_seq;    // 下一个 accept 分配的请求序号

void worker(void *arg) {
    for (;;) {
        mutex_lock(&q_mutex);
        // 读取任务队列，等待非空条件变量
        while (q_count == 0) {
            cond_wait(&q_not_empty, &q_mutex);
        }
        // 取出任务
        task_t task = q[q_head];
        q_head      = (q_head + 1) % QUEUE_CAPACITY;
        --q_count;
        // 唤醒主线程，让它继续 accept 连接
        cond_signal(&q_not_full);
        mutex_unlock(&q_mutex);
        // 处理任务
        handle_request(task.fd, task.seq);
    }
}

int main(int argc, char *argv[]) {

    // 如果是测试模式，直接返回，执行 atexit 注册的测试函数
    if (getenv("TK_RUN") || getenv("TK_VERBOSE")) {
        return 0;
    }

    // Socket variables
    int                server_socket, client_socket;
    struct sockaddr_in server_addr, client_addr;
    socklen_t          client_len = sizeof(client_addr);

    // Get port from command line or use default
    int port = (argc > 1) ? atoi(argv[1]) : DEFAULT_PORT;

    // Set up signal handler for SIGPIPE to prevent crashes
    // when client disconnects
    signal(SIGPIPE, SIG_IGN);

    // Create socket
    if ((server_socket = socket(AF_INET, SOCK_STREAM, 0)) < 0) {
        perror("Socket creation failed");
        exit(EXIT_FAILURE);
    }

    // Set socket options to reuse address
    // (prevents "Address already in use" errors)
    int opt = 1;
    if (setsockopt(server_socket, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt)) < 0) {
        perror("Setsockopt failed");
        exit(EXIT_FAILURE);
    }

    // Configure server address
    memset(&server_addr, 0, sizeof(server_addr));
    server_addr.sin_family      = AF_INET;     // IPv4
    server_addr.sin_addr.s_addr = INADDR_ANY;  // Accept connections on any interface
    server_addr.sin_port        = htons(port); // Convert port to network byte order

    // Bind socket to address and port
    if (bind(server_socket, (struct sockaddr *)&server_addr, sizeof(server_addr)) < 0) {
        perror("Bind failed");
        exit(EXIT_FAILURE);
    }

    // Listen for incoming connections with system-defined maximum backlog
    if (listen(server_socket, SOMAXCONN) < 0) {
        perror("Listen failed");
        exit(EXIT_FAILURE);
    }

    printf("Server listening on port %d...\n", port);

    // 初始化任务队列、日志设置
    next_seq    = 0;
    next_to_log = 0;
    q_head      = 0;
    q_tail      = 0;
    q_count     = 0;

    // 创建 THREADS 个 worker 线程，等待处理请求
    for (int i = 0; i < THREADS; ++i) {
        spawn((void *)worker);
    }

    // Main server loop - accept and process connections indefinitely
    // 主线程负责接收连接，子线程负责处理请求
    while (1) {
        // Accept new client connection
        if ((client_socket = accept(server_socket, (struct sockaddr *)&client_addr, &client_len)) <
            0) {
            perror("Accept failed");
            continue; // Continue listening for other connections
        }

        // Set timeouts to prevent hanging on slow or dead connections
        struct timeval timeout;
        timeout.tv_sec  = 30; // 30 seconds timeout
        timeout.tv_usec = 0;
        setsockopt(client_socket, SOL_SOCKET, SO_RCVTIMEO, (const char *)&timeout, sizeof(timeout));
        setsockopt(client_socket, SOL_SOCKET, SO_SNDTIMEO, (const char *)&timeout, sizeof(timeout));

        // 生成请求任务
        task_t task = {.fd = client_socket, .seq = next_seq++};

        // 加入到任务队列，等待 worker 线程处理
        mutex_lock(&q_mutex);
        // 等待队列非满条件变量
        while (q_count == QUEUE_CAPACITY) {
            cond_wait(&q_not_full, &q_mutex);
        }
        // 放入任务队列
        q[q_tail] = task;
        q_tail    = (q_tail + 1) % QUEUE_CAPACITY;
        ++q_count;
        // 唤醒一个 worker 线程，让它去处理请求
        // 不要用 cond_broadcast：唤醒所有线程会导致大量线程竞争，降低性能
        cond_signal(&q_not_empty);
        mutex_unlock(&q_mutex);
    }

    // Clean up (note: this code is never reached in this example)
    close(server_socket);
    return 0;
}

// 只服务 /cgi-bin/<name>：不允许空名字、子目录、路径穿越
static int is_servable_cgi_path(const char *url_path) {
    size_t prefix_len = strlen(CGI_PREFIX);
    if (strncmp(url_path, CGI_PREFIX, prefix_len) != 0) {
        return 0;
    }
    const char *name = url_path + prefix_len;
    return name[0] != '\0' && strchr(name, '/') == NULL && strstr(name, "..") == NULL;
}

// 把 len 字节全部发出去（send 可能只发一部分）；返回 -1 表示对端已断开
static int send_all(int fd, const char *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, 0);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        sent += (size_t)n;
    }
    return 0;
}

// 服务器自己生成的错误响应（带精确 Content-Length）
static void send_error_response(int client_socket, int status_code, const char *reason) {
    char response[256];
    int  len = snprintf(response, sizeof(response),
                        "HTTP/1.1 %d %s\r\n"
                         "Content-Type: text/plain\r\n"
                         "Content-Length: %zu\r\n"
                         "Connection: close\r\n"
                         "\r\n"
                         "%s",
                        status_code, reason, strlen(reason), reason);
    if (len > 0 && (size_t)len < sizeof(response)) {
        send_all(client_socket, response, (size_t)len);
    }
}

// 从 CGI 输出的首行取状态码： "HTTP/1.1 403 Forbidden" -> 403；取不到返回 0
static int parse_status_code(const char *response) {
    if (strncmp(response, "HTTP/", 5) != 0) {
        return 0;
    }
    const char *space = strchr(response, ' ');
    if (!space) {
        return 0;
    }
    int code = atoi(space + 1);
    return (code >= 100 && code <= 599) ? code : 0;
}

void handle_request(int client_socket, long seq) {
    char buffer[BUFFER_SIZE];
    // 用来记录已经读到的字节数，防止 buffer 溢出
    size_t used = 0;

    // 读到 \r\n\r\n 为止：请求头可能被 TCP 切成多段，一次 recv 不保证读全
    while (used < BUFFER_SIZE - 1) {
        ssize_t n = recv(client_socket, buffer + used, BUFFER_SIZE - 1 - used, 0);
        if (n <= 0) {
            break; // EOF / 超时 / 出错：交给 parse_request 判错
        }
        used += (size_t)n;
        buffer[used] = '\0';
        if (strstr(buffer, "\r\n\r\n") != NULL) {
            break; // 头部结束（GET 没有 body，到此请求就完整了）
        }
    }
    buffer[used] = '\0';

    // 如果客户端在请求头都没发完就断开连接
    if (used == 0) {
        log_in_order(seq, NULL, NULL, 400);
        close(client_socket);
        return;
    }

    // 逐行解析请求行，格式如 METHOD TARGET HTTP/VERSION
    // TARGET 按 ? 分割成 PATH 和 QUERY_STRING
    char           method[MAX_METHOD_LENGTH + 1], path[MAX_PATH_LENGTH], query_string[BUFFER_SIZE];
    parse_result_t result = parse_request(buffer, method, path, query_string);

    if (result == PARSE_BAD_REQUEST) {
        // 请求行畸形：此时 method/path 不可信
        send_error_response(client_socket, 400, "Bad Request");
        log_in_order(seq, NULL, NULL, 400); // 记录日志，method/path 不可信，传 NULL
        close(client_socket);
        return;
    }
    if (result == PARSE_NOT_FOUND) {
        log_in_order(seq, method, path,
                     404); // 请求行合法，但路径不该被服务（非 /cgi-bin/、含 .. 等）→ 404
        send_error_response(client_socket, 404, "Not Found");
        close(client_socket);
        return;
    }

    // /cgi-bin/<name> 对应磁盘上的相对路径 cgi-bin/<name>
    char cgi_path[MAX_PATH_LENGTH];
    snprintf(cgi_path, sizeof(cgi_path), "cgi-bin/%s", path + strlen(CGI_PREFIX));

    if (access(cgi_path, F_OK) != 0) {
        log_in_order(seq, method, path, 404); // 脚本不存在 -> 404（存在但执行失败才是 500）
        send_error_response(client_socket, 404, "Not Found");
        close(client_socket);
        return;
    }

    int pipe_fd[2];
    if (pipe(pipe_fd) < 0) {
        perror("Pipe creation failed");
        log_in_order(seq, method, path, 500);
        send_error_response(client_socket, 500, "Internal Server Error");
        close(client_socket);
        return;
    }

    pid_t cgi_pid = fork();
    if (cgi_pid < 0) {
        perror("Fork failed");
        close(pipe_fd[0]);
        close(pipe_fd[1]); // 失败路径也要关，否则每次都漏两个 fd
        log_in_order(seq, method, path, 500);
        send_error_response(client_socket, 500, "Internal Server Error");
        close(client_socket);
        return;
    }

    if (cgi_pid == 0) {
        // Child process: execute CGI script
        // Set up environment variables for CGI
        setenv("REQUEST_METHOD", method, 1);
        setenv("QUERY_STRING", query_string, 1);
        setenv("SCRIPT_NAME", path, 1);

        // STDOUT 接入 pipe 的写端
        dup2(pipe_fd[1], STDOUT_FILENO);
        if (pipe_fd[1] != STDOUT_FILENO) {
            close(pipe_fd[1]); // 必须关，否则父进程读不到 EOF
        }
        // 子进程关闭 pipe 的读端
        close(pipe_fd[0]);
        close(client_socket); // 子进程只通过 pipe 说话

        // 注意 argv[0] 不能是 NULL，通常就是程序名
        execl(cgi_path, cgi_path, NULL);
        perror("Exec failed");
        _exit(127); // 不用 exit：不能 flush 继承来的 stdio 缓冲，也不能跑父进程的 atexit
    }

    // 父进程：只读 pipe 的读端，写完的 fd 立刻关掉
    close(pipe_fd[1]);

    // 先读到首行结束，这样在写响应之前就知道状态码（步骤 5 的日志要用）
    char   head[BUFFER_SIZE];
    size_t head_len = 0;
    while (head_len < sizeof(head) - 1) {
        ssize_t n = read(pipe_fd[0], head + head_len, sizeof(head) - 1 - head_len);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (n == 0) {
            break;
        }
        head_len += (size_t)n;
        head[head_len] = '\0';
        if (strstr(head, "\r\n") != NULL) {
            break; // 状态行已经完整
        }
    }
    head[head_len] = '\0';

    int status_code = (head_len > 0) ? parse_status_code(head) : 0;

    // 边读边发：已读到的先发，剩余输出继续流式转发
    // 客户端提前断开后仍然把 pipe 读空，免得 CGI 阻塞在 write 上
    int client_gone = 0; // 客户端是否断开连接
    if (head_len > 0 && send_all(client_socket, head, head_len) < 0) {
        // 若客户端断开连接，send_all 返回 -1，标记 client_gone
        client_gone = 1;
    }

    char cgi_buffer[BUFFER_SIZE];
    for (;;) {
        ssize_t n = read(pipe_fd[0], cgi_buffer, sizeof(cgi_buffer));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (n == 0) {
            break;
        }
        // 如果客户端已经断开连接，就不再发送数据
        if (!client_gone && send_all(client_socket, cgi_buffer, (size_t)n) < 0) {
            client_gone = 1;
        }
    }
    close(pipe_fd[0]);

    // 必须读完 pipe 再 waitpid：顺序反了，输出超过 pipe 容量时父子互相等死
    int   status = 0;
    pid_t waited;
    do {
        waited = waitpid(cgi_pid, &status, 0);
    } while (waited < 0 && errno == EINTR);

    if (head_len == 0) {
        // exec 失败或脚本什么都没输出：此刻客户端还没收到任何字节，才可以补一个完整 500
        status_code = 500;
        send_error_response(client_socket, 500, "Internal Server Error");
    } else if (status_code == 0) {
        // 首行不是 "HTTP/x.y <code>"：内容照原样转发，日志按 500 记
        status_code = 500;
    }

    close(client_socket);

    // 断开客户端连接后，开始记录日志，保证日志按请求顺序输出
    log_in_order(seq, method, path, status_code);
}

/**
 * @brief 日志记录请求信息，包括时间戳、HTTP方法、请求路径和状态码。
 *
 * @param method HTTP 方法名如 GET、POST 等
 * @param path 真实请求路径，不携带查询参数
 * @param status_code CGI 返回的 HTTP 状态码
 */
void log_request(const char *method, const char *path, int status_code) {
    time_t     now;
    struct tm *tm_info;
    char       timestamp[26];

    time(&now);
    tm_info = localtime(&now);
    strftime(timestamp, 26, "%Y-%m-%d %H:%M:%S", tm_info);

    // In real systems, we write to a log file,
    // like /var/log/nginx/access.log
    printf("[%s] [%s] [%s] [%d]\n", timestamp, method, path, status_code);
    fflush(stdout);
}

/**
 * @brief 解析 HTTP 请求行，提取 HTTP 方法、请求路径和查询字符串。
 *
 * @param request 原始 HTTP 请求字符串（以 \0 结尾）
 * @param method 输出，容量至少 MAX_METHOD_LENGTH + 1 字节
 * @param path 输出，容量至少 MAX_PATH_LENGTH 字节
 * @param query_string 输出，容量至少 BUFFER_SIZE 字节
 * @return parse_result_t 解析结果
 */
static parse_result_t parse_request(const char *request, char *method, char *path,
                                    char *query_string) {
    // Initialize method, path, and query_string to empty strings
    method[0]       = '\0';
    path[0]         = '\0';
    query_string[0] = '\0';

    // 头部结束标记：GET 没有 body，出现 \r\n\r\n 即请求完整
    const char *header_end = strstr(request, "\r\n\r\n");
    if (!header_end) {
        return PARSE_BAD_REQUEST; // 没收到完整的头
    }

    // 请求行 = 第一个 \r\n 之前的内容，且必须落在头部结束标记之前
    const char *line_end = strstr(request, "\r\n");
    if (!line_end || line_end > header_end) {
        return PARSE_BAD_REQUEST;
    }

    size_t line_length = (size_t)(line_end - request);
    if (line_length == 0 || line_length >= BUFFER_SIZE) {
        return PARSE_BAD_REQUEST;
    }

    // 固定大小缓冲区，避免 VLA：请求行可能接近 BUFFER_SIZE
    char request_line[BUFFER_SIZE];
    memcpy(request_line, request, line_length);
    request_line[line_length] = '\0';

    // METHOD SP TARGET SP VERSION：三段必须齐全，且不能有多余字段
    char *method_tok  = strtok(request_line, " ");
    char *target_tok  = method_tok ? strtok(NULL, " ") : NULL;
    char *version_tok = target_tok ? strtok(NULL, " ") : NULL;
    if (!method_tok || !target_tok || !version_tok || strtok(NULL, " ") != NULL) {
        return PARSE_BAD_REQUEST;
    }
    (void)version_tok; // 只要有第三段即可；只服务 GET，不校验版本号

    // METHOD
    if (strlen(method_tok) > MAX_METHOD_LENGTH) {
        return PARSE_BAD_REQUEST; // 方法过长，不静默截断
    }
    strcpy(method, method_tok);

    // TARGET 按第一个 '?' 切成 path 和 query_string（query 原样保留，不做解码）
    char  *query_start = strchr(target_tok, '?');
    size_t path_length = query_start ? (size_t)(query_start - target_tok) : strlen(target_tok);
    if (path_length == 0 || path_length >= MAX_PATH_LENGTH) {
        return PARSE_BAD_REQUEST; // 空路径或过长，不静默截断
    }
    memcpy(path, target_tok, path_length);
    path[path_length] = '\0';

    if (query_start && query_start[1] != '\0') {
        size_t query_length = strlen(query_start + 1);
        if (query_length >= BUFFER_SIZE) {
            return PARSE_BAD_REQUEST; // 防御：query 不可能超过整个请求
        }
        memcpy(query_string, query_start + 1, query_length + 1);
    }

    // 只服务 /cgi-bin/<name>；其余路径一律 404，绝不去执行 cgi-bin/ 之外的程序
    if (!is_servable_cgi_path(path)) {
        return PARSE_NOT_FOUND;
    }

    return PARSE_OK; // Success
}

static void log_in_order(long seq, const char *method, const char *path, int status_code) {
    mutex_lock(&log_mutex);
    while (seq != next_to_log) {
        cond_wait(&log_cond, &log_mutex);
    }
    if (method != NULL) {
        log_request(method, path, status_code);
    }
    ++next_to_log;
    cond_broadcast(&log_cond);
    mutex_unlock(&log_mutex);
}
