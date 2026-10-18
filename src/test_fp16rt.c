#include "ops.h"
#include <stdio.h>
#include <math.h>
int main(void) {
    float vals[] = {0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 3.14159f, -2.71828f, 100.0f, -100.0f, 0.001f, -0.001f, 12.34f};
    float worst = 0;
    for (int i = 0; i < 12; i++) {
        uint16_t h = f32_to_fp16(vals[i]);
        float back = fp16_to_f32(h);
        float err = fabsf(back - vals[i]);
        printf("%f -> 0x%04x -> %f (err %g)\n", vals[i], h, back, err);
        if (err > worst) worst = err;
    }
    printf("worst abs error: %g\n", worst);
    return 0;
}
