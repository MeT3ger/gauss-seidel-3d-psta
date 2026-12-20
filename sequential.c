// The same loop nest is the input to Pluto.
void sequential(double u[514][514][514],
                const double w1[514][514][514], const double w2[514][514][514],
                const double w3[514][514][514], const double w4[514][514][514],
                const double w5[514][514][514], const double w6[514][514][514],
                const double F[514][514][514])
{
    int k, i, j, l;
#pragma scop
    for (k = 0; k < 512; ++k)
        for (i = 1; i <= 512; ++i)
            for (j = 1; j <= 512; ++j)
                for (l = 1; l <= 512; ++l)
                    u[i][j][l] = w6[i][j][l] * u[i][j][l+1]
                               + w1[i][j][l] * u[i-1][j][l]
                               + w2[i][j][l] * u[i+1][j][l]
                               + w3[i][j][l] * u[i][j-1][l]
                               + w4[i][j][l] * u[i][j+1][l]
                               + F[i][j][l]
                               + w5[i][j][l] * u[i][j][l-1];
#pragma endscop
}
