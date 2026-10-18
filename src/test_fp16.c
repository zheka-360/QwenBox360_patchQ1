#include "ops.h"
#include <stdio.h>
int main(void) {
    printf("fp16(0x10f2) = %.6f (expect ~0.000604)\n", fp16_to_f32(0x10f2));
    printf("fp16(0x3C00) = %.6f (expect 1.0)\n", fp16_to_f32(0x3C00));
    printf("fp16(0xC000) = %.6f (expect -2.0)\n", fp16_to_f32(0xC000));
    printf("fp16(0x0000) = %.6f (expect 0.0)\n", fp16_to_f32(0x0000));
    printf("fp16(0x3555) = %.6f (expect ~0.333)\n", fp16_to_f32(0x3555));
    return 0;
}
