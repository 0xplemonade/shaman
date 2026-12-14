#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

static const uint64_t RC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808AULL,
    0x8000000080008000ULL, 0x000000000000808BULL, 0x0000000080000001ULL,
    0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008AULL,
    0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000AULL,
    0x000000008000808BULL, 0x800000000000008BULL, 0x8000000000008089ULL,
    0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL,
    0x000000000000800AULL, 0x800000008000000AULL, 0x8000000080008081ULL,
    0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL,
};

static const int RHO[25] = {
    0, 1, 62, 28, 27,
    36, 44, 6, 55, 20,
    3, 10, 43, 25, 39,
    41, 45, 15, 21, 8,
    18, 2, 61, 56, 14,
};

static inline uint64_t rotl64(uint64_t x, int r) {
    return r == 0 ? x : ((x << r) | (x >> (64 - r)));
}

void keccak_permute_prefix(uint64_t st[25], int rounds) {
    for (int r = 0; r < rounds; r++) {
        uint64_t C[5], D[5], B[25];
        for (int x = 0; x < 5; x++) {
            C[x] = st[x] ^ st[x + 5] ^ st[x + 10] ^ st[x + 15] ^ st[x + 20];
        }
        for (int x = 0; x < 5; x++) {
            D[x] = C[(x + 4) % 5] ^ rotl64(C[(x + 1) % 5], 1);
        }
        for (int y = 0; y < 5; y++) {
            for (int x = 0; x < 5; x++) {
                int idx = x + 5 * y;
                B[y + 5 * ((2 * x + 3 * y) % 5)] = rotl64(st[idx] ^ D[x], RHO[idx]);
            }
        }
        for (int y = 0; y < 5; y++) {
            int base = 5 * y;
            for (int x = 0; x < 5; x++) {
                st[base + x] = B[base + x] ^ ((~B[base + (x + 1) % 5]) & B[base + (x + 2) % 5]);
            }
        }
        st[0] ^= RC[r];
    }
}

void sha3_256_prefix(const uint8_t *msg, size_t len, int rounds, uint8_t out[32]) {
    uint64_t st[25];
    memset(st, 0, sizeof(st));
    const size_t rate = 136;
    size_t off = 0;
    while (off + rate <= len) {
        for (int i = 0; i < 17; i++) {
            uint64_t lane = 0;
            for (int b = 0; b < 8; b++) lane |= ((uint64_t)msg[off + 8 * i + b]) << (8 * b);
            st[i] ^= lane;
        }
        keccak_permute_prefix(st, rounds);
        off += rate;
    }
    uint8_t blk[136];
    memset(blk, 0, sizeof(blk));
    size_t rem = len - off;
    if (rem > 0) memcpy(blk, msg + off, rem);
    blk[rem] ^= 0x06;
    blk[rate - 1] ^= 0x80;
    for (int i = 0; i < 17; i++) {
        uint64_t lane = 0;
        for (int b = 0; b < 8; b++) lane |= ((uint64_t)blk[8 * i + b]) << (8 * b);
        st[i] ^= lane;
    }
    keccak_permute_prefix(st, rounds);
    for (int i = 0; i < 4; i++) {
        for (int b = 0; b < 8; b++) out[8 * i + b] = (uint8_t)(st[i] >> (8 * b));
    }
}

#ifdef KECCAK_REF_MAIN
int main(void) {
    const char *tests[] = {"", "abc", "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"};
    int rounds_list[] = {5, 6, 24};
    for (int ri = 0; ri < 3; ri++) {
        int r = rounds_list[ri];
        for (int ti = 0; ti < 3; ti++) {
            uint8_t out[32];
            sha3_256_prefix((const uint8_t *)tests[ti], strlen(tests[ti]), r, out);
            printf("r=%d t=%d ", r, ti);
            for (int i = 0; i < 32; i++) printf("%02x", out[i]);
            printf("\n");
        }
    }
    return 0;
}
#endif
