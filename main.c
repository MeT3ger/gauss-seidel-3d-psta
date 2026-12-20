#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { D = 514 };
typedef double Grid[D][D][D];
typedef void Solver(Grid u, const Grid w1, const Grid w2, const Grid w3,
                    const Grid w4, const Grid w5, const Grid w6, const Grid F);
extern Solver sequential, pluto;
void optimized(double *u, const double *coeff);
void prepare_tiles(void);
void free_tiles(void);

static void die(const char *message)
{
    fprintf(stderr, "%s\n", message);
    exit(EXIT_FAILURE);
}

static int arg_int(const char *text, int low, int high)
{
    char *end;
    errno = 0;
    const long x = strtol(text, &end, 10);
    if (errno || end == text || *end || x < low || x > high)
        die("Integer argument is out of range");
    return (int)x;
}

static Grid *allocate(void)
{
    Grid *p = malloc(sizeof(Grid));
    if (!p) die("Grid allocation failed");
    return p;
}

// Planar fields for sequential/Pluto; seven adjacent rows per (i,j) for NEON.
static void init(Grid u, double *coeff, int row_layout)
{
    size_t stride = row_layout ? D : (size_t)D*D*D;
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j)
            for (int l = 0; l < D; ++l) {
                u[i][j][l] = sin(.01*i + .013*j + .007*l);
                double a = .125 + .015625*((i + 2*j + 3*l) % 7);
                // Preserve the original direction numbering and summation order.
                double b[6];
                for (int d = 0; d < 6; ++d) {
                    int v = ((d+2)*i + (2*d+3)*j + (3*d+5)*l + 11*d) % 29;
                    b[d] = .5 + .03125*v;
                    a += b[d];
                }
                double inv = 1.0 / a;
                size_t row = ((size_t)i*D + j)*D*(row_layout ? 7 : 1);
                for (int d = 0; d < 6; ++d)
                    coeff[row + d*stride + l] = b[d] * inv;
                coeff[row + 6*stride + l] = -cos(.012*i + .009*j + .015*l) * inv;
            }
}

// Original field order: w5, w6, w1, w2, w3, w4, F.
static void planar(Solver *solve, Grid u, const Grid *c)
{
    solve(u, c[2], c[3], c[4], c[5], c[0], c[1], c[6]);
}

typedef struct {
    double max_abs, boundary_max;
    size_t bitwise_differences, failures;
    uint64_t hash;
} Check;

static Check verify(const Grid u, const Grid *expected)
{
    Check check = {.hash = UINT64_C(14695981039346656037)};
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j < D; ++j) {
            for (int k = 0; k < D; ++k) {
                const double got = u[i][j][k];
                uint64_t bits;
                memcpy(&bits, &got, sizeof(bits));
                check.hash = (check.hash ^ bits) * UINT64_C(1099511628211);
                if (!isfinite(got))
                    die("Solver returned a non-finite value");
                if (expected) {
                    const double want = (*expected)[i][j][k], err = fabs(got - want);
                    const int boundary = i == 0 || j == 0 || k == 0
                                      || i == D-1 || j == D-1 || k == D-1;
                    const int different = memcmp(&got, &want, sizeof(got)) != 0;
                    check.bitwise_differences += different;
                    check.max_abs = fmax(check.max_abs, err);
                    if (boundary)
                        check.boundary_max = fmax(check.boundary_max, err);
                    check.failures += !isfinite(want) || (boundary ? different : err > 1e-12 * (1 + fabs(want)));
                }
            }
        }
    }
    return check;
}

int main(int argc, char **argv)
{
    int compare = argc == 4;
    if (argc < 3 || argc > 4 || (compare && strcmp(argv[3], "--check")))
        die("Usage: bench sequential|optimized|pluto THREADS [--check]");
    Solver *solve = NULL;
    if (!strcmp(argv[1], "sequential")) solve = sequential;
    int use_neon = !strcmp(argv[1], "optimized");
    if (!strcmp(argv[1], "pluto")) solve = pluto;
    if (!solve && !use_neon) die("Unknown method");
    int requested = arg_int(argv[2], 1, 256);
    if (solve == sequential && (requested != 1 || compare))
        die("Use sequential 1 for the reference");
    omp_set_dynamic(0);
    omp_set_num_threads(requested);
    int threads = 0;
    #pragma omp parallel
    {
        #pragma omp single
        threads = omp_get_num_threads();
    }
    if (threads != requested)
        die("OpenMP supplied a different thread count");
    Grid *u = allocate();
    Grid *c = malloc(7 * sizeof(Grid));
    if (!c) die("Coefficient allocation failed");
    init(*u, (double *)c, use_neon);
    if (use_neon) prepare_tiles();

    double start = omp_get_wtime();
    if (use_neon) optimized((double *)u, (const double *)c);
    else planar(solve, *u, c);
    double seconds = omp_get_wtime() - start;
    if (use_neon) free_tiles();

    Grid *ref = NULL;
    if (compare) {
        ref = allocate();
        init(*ref, (double *)c, 0);
        planar(sequential, *ref, c);
    }
    Check check = verify(*u, ref);
    printf("%s | threads: %d | time: %.6f s | hash: %016" PRIx64 "\n",
           argv[1], threads, seconds, check.hash);
    if (ref)
        printf("max abs: %.17g | bitwise differences: %zu | failures: %zu\n",
               check.max_abs, check.bitwise_differences, check.failures);
    free(ref);
    free(u);
    free(c);
    return check.failures != 0;
}
