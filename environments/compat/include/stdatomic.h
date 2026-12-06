/* Minimal <stdatomic.h> shim for GCC 4.8.5 (CentOS 7).
 *
 * Triton's nvidia/backend/driver.c includes <stdatomic.h> but (as of triton
 * 3.2) does not call any atomic API, so an empty header is sufficient.  This
 * keeps us on the system compiler instead of requiring devtoolset/a newer GCC.
 * Placed outside the triton package so nothing upstream is modified.
 */
#ifndef _LIBERO_STDATOMIC_SHIM_H
#define _LIBERO_STDATOMIC_SHIM_H

typedef enum {
    memory_order_relaxed = 0,
    memory_order_consume = 1,
    memory_order_acquire = 2,
    memory_order_release = 3,
    memory_order_acq_rel = 4,
    memory_order_seq_cst = 5
} memory_order;

#endif /* _LIBERO_STDATOMIC_SHIM_H */
