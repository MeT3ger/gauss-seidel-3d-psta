#include <arm_neon.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

enum { N = 512, K = 512, GS_FIELDS = 7 };
typedef struct { int time, x, y, z; } TileConfig;
typedef struct { int t0, t1, x0, x1, y0, y1, z0, z1; } Tile;
typedef struct {
    Tile *tiles;
    size_t *group_starts, *wave_starts;
    size_t count, groups;
    int waves;
} Plan;

static Plan schedule;
static inline int min_int(int a, int b) { return a < b ? a : b; }
static inline int max_int(int a, int b) { return a > b ? a : b; }

/* A wave fixes T+X+Y. Each task holds (T,X,Y) fixed and visits Z in
   ascending order. A dependence between tasks increases T+X+Y. */
static void enumerate_along_z(Plan *plan, int n, int steps, TileConfig b)
{
    size_t count = 0, groups = 0;
    const int nt = (steps - 1) / b.time + 1;
    const int nx = (n + steps - 1) / b.x + 1;
    const int ny = (n + steps - 1) / b.y + 1;
    const int waves = nt + nx + ny - 2;
    for (int wave = 0; wave < waves; ++wave) {
        if (plan->wave_starts)
            plan->wave_starts[wave] = groups;
        for (int t = max_int(0, wave - nx - ny + 2); t <= min_int(nt - 1, wave); ++t) {
            const int t0 = t * b.time, t1 = min_int(steps, t0 + b.time);
            const int xy = wave - t;
            const int x_min = max_int((t0 + 1) / b.x, xy - (n + t1 - 1) / b.y);
            const int x_max = min_int((n + t1 - 1) / b.x, xy - (t0 + 1) / b.y);
            for (int x = x_min; x <= x_max; ++x) {
                const int x0 = x * b.x, x1 = x0 + b.x;
                const int y0 = (xy - x) * b.y, y1 = y0 + b.y;
                const int first = max_int(t0, max_int(x0, y0) - n);
                const int last = min_int(t1, min_int(x1, y1) - 1);
                if (first >= last)
                    continue;
                if (plan->group_starts)
                    plan->group_starts[groups] = count;
                ++groups;
                for (int z = (first + 1) / b.z; z <= (n + last - 1) / b.z; ++z) {
                    const int z0 = z * b.z, z1 = z0 + b.z;
                    const int begin = max_int(first, z0 - n), end = min_int(last, z1 - 1);
                    if (begin < end) {
                        if (plan->tiles)
                            plan->tiles[count] = (Tile){begin, end, x0, x1, y0, y1, z0, z1};
                        ++count;
                    }
                }
            }
        }
    }
    if (plan->wave_starts)
        plan->wave_starts[waves] = groups;
    if (plan->group_starts)
        plan->group_starts[groups] = count;
    plan->count = count;
    plan->groups = groups;
    plan->waves = waves;
}

void prepare_tiles(void)
{
    const TileConfig tile = {16, 8, 8, 32};
    Plan *plan = &schedule;
    enumerate_along_z(plan, N, K, tile);
    plan->tiles = malloc(plan->count * sizeof(Tile));
    plan->group_starts = malloc((plan->groups + 1) * sizeof(size_t));
    plan->wave_starts = malloc((plan->waves + 1) * sizeof(size_t));
    if (!plan->tiles || !plan->group_starts || !plan->wave_starts) {
        perror("tile plan");
        exit(EXIT_FAILURE);
    }
    enumerate_along_z(plan, N, K, tile);
}

void free_tiles(void)
{
    free(schedule.tiles);
    free(schedule.group_starts);
    free(schedule.wave_starts);
    schedule = (Plan){0};
}

/* Coefficients 0..5 correspond to -z,+z,-x,+x,-y,+y; coefficient 6 is
   the right-hand side. The inverse diagonal has already been folded in. */
typedef struct {
    double *u;
    const double *xm, *xp, *ym, *yp;
    const double *zm_w, *zp_w, *xm_w, *xp_w;
    const double *ym_w, *yp_w, *rhs;
} Row;

static inline double multiply_add(double sum, double w, double value)
{
    return sum + w * value;
}

static inline double independent(const Row *r, int z)
{
    double sum = multiply_add(r->zp_w[z] * r->u[z+1], r->xm_w[z], r->xm[z]);
    sum = multiply_add(sum, r->xp_w[z], r->xp[z]);
    sum = multiply_add(sum, r->ym_w[z], r->ym[z]);
    sum = multiply_add(sum, r->yp_w[z], r->yp[z]);
    return sum + r->rhs[z];
}

static inline float64x2_t neon_madd(float64x2_t sum, float64x2_t w, float64x2_t value)
{
    return vaddq_f64(sum, vmulq_f64(w, value));
}

static inline float64x2_t independent_neon(const Row *r, int z)
{
    float64x2_t sum = vmulq_f64(vld1q_f64(r->zp_w + z), vld1q_f64(r->u + z + 1));
    sum = neon_madd(sum, vld1q_f64(r->xm_w + z), vld1q_f64(r->xm + z));
    sum = neon_madd(sum, vld1q_f64(r->xp_w + z), vld1q_f64(r->xp + z));
    sum = neon_madd(sum, vld1q_f64(r->ym_w + z), vld1q_f64(r->ym + z));
    sum = neon_madd(sum, vld1q_f64(r->yp_w + z), vld1q_f64(r->yp + z));
    return vaddq_f64(sum, vld1q_f64(r->rhs + z));
}

static inline double apply_pair(const Row *r, int z, float64x2_t sum, double left)
{
    const double a = multiply_add(vgetq_lane_f64(sum, 0), r->zm_w[z], left);
    const double b = multiply_add(vgetq_lane_f64(sum, 1), r->zm_w[z+1], a);
    r->u[z] = a;
    r->u[z+1] = b;
    return b;
}

static void process_tiles(double *restrict u, const double *restrict c,
                          const Tile *tiles, size_t count, int n)
{
    const ptrdiff_t pitch = n + 2;
    const ptrdiff_t plane = pitch * pitch;
    const ptrdiff_t field_stride = pitch;
    for (size_t b = 0; b < count; ++b) {
        const Tile a = tiles[b];
        for (int t = a.t0; t < a.t1; ++t) {
            const int x0 = max_int(1, a.x0 - t), x1 = min_int(n + 1, a.x1 - t);
            const int y0 = max_int(1, a.y0 - t), y1 = min_int(n + 1, a.y1 - t);
            const int z0 = max_int(1, a.z0 - t), z1 = min_int(n + 1, a.z1 - t);
            for (int i = x0; i < x1; ++i) {
                for (int j = y0; j < y1; ++j) {
                    const ptrdiff_t offset = i * plane + j * pitch;
                    double *row = u + offset;
                    const double *weights = c + GS_FIELDS * offset;
                    const Row r = {row, row - plane, row + plane, row - pitch, row + pitch,
                                   weights, weights + field_stride, weights + 2*field_stride,
                                   weights + 3*field_stride, weights + 4*field_stride,
                                   weights + 5*field_stride, weights + 6*field_stride};
                    double left = row[z0 - 1];
                    int z = z0;
                    for (; z + 4 <= z1; z += 4) {
                        const float64x2_t low = independent_neon(&r, z);
                        const float64x2_t high = independent_neon(&r, z+2);
                        left = apply_pair(&r, z, low, left);
                        left = apply_pair(&r, z+2, high, left);
                    }
                    for (; z + 2 <= z1; z += 2)
                        left = apply_pair(&r, z, independent_neon(&r, z), left);
                    for (; z < z1; ++z) {
                        left = multiply_add(independent(&r, z), r.zm_w[z], left);
                        row[z] = left;
                    }
                }
            }
        }
    }
}

void optimized(double *u, const double *coeff)
{
    const Plan *plan = &schedule;
    #pragma omp parallel
    {
        for (int H = 0; H < plan->waves; ++H) {
            size_t first = plan->wave_starts[H], last = plan->wave_starts[H+1];
            if (first == last) continue;
            #pragma omp for schedule(dynamic, 1)
            for (size_t g = first; g < last; ++g) {
                size_t a = plan->group_starts[g], b = plan->group_starts[g+1];
                process_tiles(u, coeff, plan->tiles + a, b - a, N);
            }
        }
    }
}
