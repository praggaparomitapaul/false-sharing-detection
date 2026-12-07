/* Unit test for the FSDetect pass.  Each function is marked EXPECT FLAG / EXPECT NO FLAG.
 * Run:  ./run_unit_test.sh      (compiles this at -O0 and -O2 and runs the pass) */
#include <omp.h>
#include <pthread.h>

#define T 8
long cnt[T];                                              /* 8-byte slots          */
struct padded { long v; } __attribute__((aligned(64))) pad[T];   /* 64-byte slots  */
int hist[16 * T];
long results[T];

/* 1. EXPECT FLAG (tid-indexed-store): neighbouring threads' counters share a line */
void omp_bad(const int *a, long n) {
#pragma omp parallel
  {
    int tid = omp_get_thread_num();
#pragma omp for
    for (long i = 0; i < n; i++) cnt[tid] += a[i];
  }
}

/* 2. EXPECT NO FLAG: each counter padded to its own line */
void omp_good(const int *a, long n) {
#pragma omp parallel
  {
    int tid = omp_get_thread_num();
#pragma omp for
    for (long i = 0; i < n; i++) pad[tid].v += a[i];
  }
}

/* 3. EXPECT NO FLAG: thread-private stack array */
long omp_private(const int *a, long n) {
  long s = 0;
#pragma omp parallel reduction(+ : s)
  {
    long loc[T] = {0};
    int tid = omp_get_thread_num();
#pragma omp for
    for (long i = 0; i < n; i++) loc[tid] += a[i];
    s += loc[tid];
  }
  return s;
}

/* 4. EXPECT FLAG (inter-procedural): helper receives the thread ID as a parameter */
__attribute__((noinline)) void bump(long *arr, int t, int x) { arr[t] += x; }
void omp_helper(const int *a, long n) {
#pragma omp parallel
  {
    int tid = omp_get_thread_num();
#pragma omp for
    for (long i = 0; i < n; i++) bump(cnt, tid, a[i]);
  }
}

/* 5. EXPECT FLAG: interleaved histogram  hist[bin*T + tid] (stride 4 bytes) */
void omp_hist(const int *a, long n) {
#pragma omp parallel
  {
    int tid = omp_get_thread_num();
#pragma omp for
    for (long i = 0; i < n; i++) hist[(a[i] & 15) * T + tid] += 1;
  }
}

/* 6. EXPECT FLAG (pthread-arg-struct-store): 24-byte arg structs side by side */
struct args { const int *a; long n; long sum; };
static void *worker(void *p) {
  struct args *w = (struct args *)p;
  for (long i = 0; i < w->n; i++) w->sum += w->a[i];
  return 0;
}
void pthread_bad(const int *a, long n) {
  pthread_t th[T];
  struct args w[T];
  for (int i = 0; i < T; i++) {
    w[i].a = a; w[i].n = n; w[i].sum = 0;
    pthread_create(&th[i], 0, worker, &w[i]);
  }
  for (int i = 0; i < T; i++) pthread_join(th[i], 0);
}

/* 7. EXPECT NO FLAG: arg structs padded to a full line */
struct pargs { const int *a; long n; long sum; } __attribute__((aligned(64)));
static void *pworker(void *p) {
  struct pargs *w = (struct pargs *)p;
  for (long i = 0; i < w->n; i++) w->sum += w->a[i];
  return 0;
}
void pthread_good(const int *a, long n) {
  pthread_t th[T];
  struct pargs w[T];
  for (int i = 0; i < T; i++) {
    w[i].a = a; w[i].n = n; w[i].sum = 0;
    pthread_create(&th[i], 0, pworker, &w[i]);
  }
  for (int i = 0; i < T; i++) pthread_join(th[i], 0);
}

/* 8. EXPECT FLAG (tid-indexed-store): global results[args->id] */
struct idargs { int id; const int *a; long n; };
static void *idworker(void *p) {
  struct idargs *w = (struct idargs *)p;
  for (long i = 0; i < w->n; i++) results[w->id] += w->a[i];
  return 0;
}
void pthread_idx(const int *a, long n) {
  pthread_t th[T];
  static struct idargs w[T] __attribute__((aligned(64)));
  for (int i = 0; i < T; i++) {
    w[i].id = i; w[i].a = a; w[i].n = n;
    pthread_create(&th[i], 0, idworker, &w[i]);
  }
  for (int i = 0; i < T; i++) pthread_join(th[i], 0);
}
