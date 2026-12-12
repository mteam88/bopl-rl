#ifndef X01_MENU_H
#define X01_MENU_H
#include <stdint.h>

/* X01 only: K=4 Fourier, autoregressive aim. No value column is read.
 * Tuple/head order is (aim, buttons, hold). Zero means success. */
int x01_raw(const float row[165], const uint8_t mask[277], uint64_t *rng, int32_t raw[3]);
int x01_menu(const float row[165], const uint8_t mask[277], const int32_t raw[3],
             uint64_t key, int32_t out[4][3], float logp[4][3]);
#endif
