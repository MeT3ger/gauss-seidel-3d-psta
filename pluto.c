#include <omp.h>
#include <math.h>
#define ceild(n,d)  (((n)<0) ? -((-(n))/(d)) : ((n)+(d)-1)/(d))
#define floord(n,d) (((n)<0) ? -((-(n)+(d)-1)/(d)) : (n)/(d))
#define max(x,y)    ((x) > (y)? (x) : (y))
#define min(x,y)    ((x) < (y)? (x) : (y))

// The same loop nest is the input to Pluto.
void pluto(double u[514][514][514],
                const double w1[514][514][514], const double w2[514][514][514],
                const double w3[514][514][514], const double w4[514][514][514],
                const double w5[514][514][514], const double w6[514][514][514],
                const double F[514][514][514])
{
    int k, i, j, l;
 int t1, t2, t3, t4, t5, t6, t7, t8;
 int lb, ub, lbp, ubp, lb2, ub2;
 register int lbv, ubv;
for (t1=0;t1<=158;t1++) {
  lbp=max(ceild(2*t1,3),t1-31);
  ubp=min(floord(2*t1+65,3),t1);
#pragma omp parallel for private(lbv,ubv,t3,t4,t5,t6,t7,t8)
  for (t2=lbp;t2<=ubp;t2++) {
    for (t3=max(2*t1-2*t2,t2-64);t3<=min(t2+64,2*t1-2*t2+65);t3++) {
      for (t4=ceild(t1-t2-1,2);t4<=floord(t1-t2+32,2);t4++) {
        for (t5=max(max(16*t1-16*t2,8*t2-512),8*t3-512);t5<=min(min(min(8*t2+6,8*t3+6),32*t4+30),16*t1-16*t2+15);t5++) {
          for (t6=max(8*t2,t5+1);t6<=min(8*t2+7,t5+512);t6++) {
            for (t7=max(8*t3,t5+1);t7<=min(8*t3+7,t5+512);t7++) {
              for (t8=max(32*t4,t5+1);t8<=min(32*t4+31,t5+512);t8++) {
                u[(-t5+t6)][(-t5+t7)][(-t5+t8)] = w6[(-t5+t6)][(-t5+t7)][(-t5+t8)] * u[(-t5+t6)][(-t5+t7)][(-t5+t8)+1] + w1[(-t5+t6)][(-t5+t7)][(-t5+t8)] * u[(-t5+t6)-1][(-t5+t7)][(-t5+t8)] + w2[(-t5+t6)][(-t5+t7)][(-t5+t8)] * u[(-t5+t6)+1][(-t5+t7)][(-t5+t8)] + w3[(-t5+t6)][(-t5+t7)][(-t5+t8)] * u[(-t5+t6)][(-t5+t7)-1][(-t5+t8)] + w4[(-t5+t6)][(-t5+t7)][(-t5+t8)] * u[(-t5+t6)][(-t5+t7)+1][(-t5+t8)] + F[(-t5+t6)][(-t5+t7)][(-t5+t8)] + w5[(-t5+t6)][(-t5+t7)][(-t5+t8)] * u[(-t5+t6)][(-t5+t7)][(-t5+t8)-1];;
              }
            }
          }
        }
      }
    }
  }
}
}
