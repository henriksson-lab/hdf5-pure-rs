/* Write tests/data/hdf5_ref/szip_fixtures.h5 with a libhdf5 built with
 * SZip encoding (CMake -DHDF5_ENABLE_SZIP_SUPPORT=ON
 * -DHDF5_ENABLE_SZIP_ENCODING=ON against libaec):
 *
 *   h5cc -O2 -o gen scripts/generate-szip-fixtures.c -lm
 *   ./gen tests/data/hdf5_ref/szip_fixtures.h5
 *
 * Each dataset NAME is stored SZip-compressed, and NAME_raw holds the same
 * values without filters. */
#include <hdf5.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

static uint64_t rng = 0x2545F4914F6CDD1DULL;
static uint64_t xr(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

enum pattern { SMOOTH, WIDE, SMALL, NOISE, ZEROS, LOWENT, CONST, RUNS };

/* Fill n native values of the given memory type. */
static void fill(void *buf, hid_t mtype, size_t n, enum pattern pat, unsigned precision) {
    size_t sz = H5Tget_size(mtype);
    H5T_class_t cls = H5Tget_class(mtype);
    for (size_t i = 0; i < n; i++) {
        double s;
        switch (pat) {
        case SMOOTH: s = 40.0 * sin(i * 0.05) + 30.0 * cos(i * 0.013) + (double)(xr() % 5); break;
        case WIDE: s = 400000.0 + 90000.0 * sin(i * 0.01) + (double)(xr() % 64); break;
        case SMALL: s = (xr() % 3 == 0) ? (double)(xr() % 12) : 0; break;
        case NOISE: s = 0; break;
        case ZEROS: s = 0; break;
        case LOWENT: s = (xr() % 4 == 0) ? (double)(xr() % 3) : 0; break;
        case CONST: s = 77; break;
        default: s = ((i / 37) % 3 == 0) ? (double)(xr() % 200) : 0; break;
        }
        int noisy = pat == NOISE && (i / 64) % 2 == 0;
        if (cls == H5T_FLOAT) {
            if (pat == SMALL) { s = (s == 0) ? 0 : s * 0.25; if (sz == 4) ((float *)buf)[i] = (float)s; else ((double *)buf)[i] = s; continue; }
            if (noisy) s = (double)(int64_t)xr() * 1e-12;
            if (sz == 4) ((float *)buf)[i] = (float)(s * 1.37 + 250.0);
            else ((double *)buf)[i] = s * 1.37 + 250.0;
            continue;
        }
        double off = (pat == SMOOTH) ? 100.0 : 0.0;
        uint64_t v = (uint64_t)(int64_t)(s + off);
        if (noisy) v = xr();
        if (pat == ZEROS) v = 0;
        if (precision < 64) v &= (1ULL << precision) - 1;
        switch (sz) {
        case 1: ((uint8_t *)buf)[i] = (uint8_t)v; break;
        case 2: ((uint16_t *)buf)[i] = (uint16_t)v; break;
        case 4: ((uint32_t *)buf)[i] = (uint32_t)v; break;
        default: ((uint64_t *)buf)[i] = v; break;
        }
    }
}

static void write_pair(hid_t file, const char *name, hid_t ftype, hid_t mtype, int rank,
                       const hsize_t *dims, const hsize_t *chunk, unsigned mask, unsigned ppb,
                       enum pattern pat, int extra_filters) {
    size_t n = 1;
    for (int i = 0; i < rank; i++) n *= dims[i];
    unsigned precision = (unsigned)H5Tget_precision(ftype);
    void *buf = malloc(n * H5Tget_size(mtype));
    fill(buf, mtype, n, pat, precision);
    hid_t space = H5Screate_simple(rank, dims, NULL);

    hid_t dcpl = H5Pcreate(H5P_DATASET_CREATE);
    H5Pset_chunk(dcpl, rank, chunk);
    if (extra_filters) H5Pset_shuffle(dcpl);
    if (H5Pset_szip(dcpl, mask, ppb) < 0) { fprintf(stderr, "set_szip %s\n", name); exit(1); }
    if (extra_filters) H5Pset_fletcher32(dcpl);
    hid_t ds = H5Dcreate2(file, name, ftype, space, H5P_DEFAULT, dcpl, H5P_DEFAULT);
    if (ds < 0 || H5Dwrite(ds, mtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf) < 0) {
        fprintf(stderr, "write %s\n", name); exit(1);
    }
    H5Dclose(ds);
    H5Pclose(dcpl);

    char raw[128];
    snprintf(raw, sizeof raw, "%s_raw", name);
    ds = H5Dcreate2(file, raw, ftype, space, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    H5Dwrite(ds, mtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf);
    H5Dclose(ds);
    H5Sclose(space);
    free(buf);
}

int main(int argc, char **argv) {
    hid_t file = H5Fcreate(argv[1], H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    const unsigned EC = H5_SZIP_EC_OPTION_MASK, NN = H5_SZIP_NN_OPTION_MASK;
    hsize_t d1[1], c1[1], d2[2], c2[2];

#define ONE(name, ft, mt, n, ch, mask, ppb, pat) \
    d1[0] = n; c1[0] = ch; write_pair(file, name, ft, mt, 1, d1, c1, mask, ppb, pat, 0)

    /* Integer widths, both modes, both byte orders. */
    ONE("ec_u8", H5T_STD_U8LE, H5T_NATIVE_UINT8, 800, 400, EC, 8, SMALL);
    ONE("nn_i8", H5T_STD_I8LE, H5T_NATIVE_INT8, 1000, 1000, NN, 16, SMOOTH);
    ONE("ec_i16le", H5T_STD_I16LE, H5T_NATIVE_INT16, 800, 400, EC, 16, SMALL);
    ONE("nn_i16be", H5T_STD_I16BE, H5T_NATIVE_INT16, 800, 400, NN, 16, SMOOTH);
    ONE("ec_u32le", H5T_STD_U32LE, H5T_NATIVE_UINT32, 600, 300, EC, 8, SMALL);
    ONE("nn_i32be", H5T_STD_I32BE, H5T_NATIVE_INT32, 600, 300, NN, 8, SMOOTH);
    ONE("ec_i64le", H5T_STD_I64LE, H5T_NATIVE_INT64, 400, 200, EC, 32, SMALL);
    ONE("nn_u64be", H5T_STD_U64BE, H5T_NATIVE_UINT64, 400, 400, NN, 32, SMOOTH);
    /* Floats. */
    ONE("nn_f32le", H5T_IEEE_F32LE, H5T_NATIVE_FLOAT, 600, 300, NN, 32, SMOOTH);
    ONE("ec_f32be", H5T_IEEE_F32BE, H5T_NATIVE_FLOAT, 600, 600, EC, 16, SMALL);
    ONE("ec_f64le", H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE, 300, 300, EC, 8, SMALL);
    ONE("nn_f64be", H5T_IEEE_F64BE, H5T_NATIVE_DOUBLE, 300, 150, NN, 32, SMOOTH);
    /* Partial last block: 1001 is not a multiple of 32. */
    ONE("nn_u8_partial_block", H5T_STD_U8LE, H5T_NATIVE_UINT8, 1001, 1001, NN, 32, SMOOTH);
    ONE("ec_i16_partial_block", H5T_STD_I16LE, H5T_NATIVE_INT16, 333, 333, EC, 8, SMALL);
    /* Incompressible and degenerate data: uncompressed, zero-block and
     * second-extension options. */
    ONE("ec_u16_noise", H5T_STD_U16LE, H5T_NATIVE_UINT16, 1000, 1000, EC, 16, NOISE);
    ONE("nn_u32_noise", H5T_STD_U32BE, H5T_NATIVE_UINT32, 500, 500, NN, 8, NOISE);
    ONE("ec_i32_zeros", H5T_STD_I32LE, H5T_NATIVE_INT32, 3000, 3000, EC, 8, ZEROS);
    ONE("nn_u16_const", H5T_STD_U16LE, H5T_NATIVE_UINT16, 2000, 2000, NN, 8, CONST);
    ONE("ec_u8_low_entropy", H5T_STD_U8LE, H5T_NATIVE_UINT8, 2000, 2000, EC, 16, LOWENT);
    ONE("nn_i16_runs", H5T_STD_I16LE, H5T_NATIVE_INT16, 1200, 1200, NN, 32, RUNS);

    /* Reduced precision: 20 significant bits in 32 (4-byte samples with
     * 20 bits per pixel) and 12 bits in 16. */
    {
        hid_t t = H5Tcopy(H5T_STD_U32LE);
        H5Tset_precision(t, 20);
        ONE("nn_u32_prec20", t, H5T_NATIVE_UINT32, 600, 600, NN, 8, WIDE);
        H5Tclose(t);
        t = H5Tcopy(H5T_STD_U16BE);
        H5Tset_precision(t, 12);
        ONE("nn_u16be_prec12", t, H5T_NATIVE_UINT16, 600, 600, NN, 16, SMOOTH);
        H5Tclose(t);
        /* A 3-byte integer: 24 bits per pixel, which szlib stores in
         * 4-byte samples. */
        t = H5Tcopy(H5T_STD_U32LE);
        H5Tset_size(t, 3);
        ONE("nn_u24", t, H5T_NATIVE_UINT32, 600, 600, NN, 8, WIDE);
        H5Tclose(t);
        /* libhdf5 does not read back what it wrote here; keep what it reads. */
        {
            uint32_t vals[600];
            hid_t ds = H5Dopen2(file, "nn_u24", H5P_DEFAULT);
            H5Dread(ds, H5T_NATIVE_UINT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, vals);
            hid_t ft = H5Dget_type(ds);
            hid_t sp = H5Dget_space(ds);
            hid_t out = H5Dcreate2(file, "nn_u24_libhdf5_read", ft, sp, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
            H5Dwrite(out, H5T_NATIVE_UINT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, vals);
            H5Dclose(out); H5Sclose(sp); H5Tclose(ft); H5Dclose(ds);
        }
    }

    /* 2-D chunks: the scanline (45) is not a multiple of the block size,
     * so every scanline is padded; and a chunk whose rows (30) are shorter
     * than a block, where the scanline spans the whole chunk. */
    d2[0] = 60; d2[1] = 45; c2[0] = 20; c2[1] = 45;
    write_pair(file, "nn_i16_2d", H5T_STD_I16LE, H5T_NATIVE_INT16, 2, d2, c2, NN, 8, SMOOTH, 0);
    d2[0] = 40; d2[1] = 30; c2[0] = 20; c2[1] = 30;
    write_pair(file, "ec_f32_2d_short_rows", H5T_IEEE_F32LE, H5T_NATIVE_FLOAT, 2, d2, c2, EC, 32, SMALL, 0);
    d2[0] = 50; d2[1] = 50; c2[0] = 16; c2[1] = 16;
    write_pair(file, "nn_u16_2d_edge_chunks", H5T_STD_U16LE, H5T_NATIVE_UINT16, 2, d2, c2, NN, 16, SMOOTH, 0);

    /* SZip between shuffle and Fletcher-32. */
    d1[0] = 1000; c1[0] = 250;
    write_pair(file, "shuffle_szip_fletcher32", H5T_STD_I32LE, H5T_NATIVE_INT32, 1, d1, c1, NN, 16, SMOOTH, 1);

    H5Fclose(file);
    return 0;
}
