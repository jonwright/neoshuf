/*
 * Optional drop-in kcb compatibility macros mapping bitshuf_encode_block /
 * bitshuf_decode_block to neoshuf_encode_block / neoshuf_decode_block.
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef NEOSHUF_KCB_COMPAT_H
#define NEOSHUF_KCB_COMPAT_H

#include "neoshuf.h"

#ifndef bitshuf_encode_block
#define bitshuf_encode_block neoshuf_encode_block
#endif

#ifndef bitshuf_decode_block
#define bitshuf_decode_block neoshuf_decode_block
#endif

#endif /* NEOSHUF_KCB_COMPAT_H */
