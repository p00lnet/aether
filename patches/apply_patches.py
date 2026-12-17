#!/usr/bin/env python3
"""
Applies clean, auditable Volta (sm_70) CUDA & Linux HugePage optimizations to llama.cpp-volta.
All patches verify target context before replacement and fail loudly if upstream lines ever drift.
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/opt/aether/src/llama.cpp-aether")


def patch_once(rel_path: str, old: str, new: str, desc: str) -> None:
    p = ROOT / rel_path
    txt = p.read_text(encoding="utf-8")
    if new in txt:
        print(f"    [skip - already applied] {desc.lower()} ({rel_path})")
        return
    if old not in txt:
        raise RuntimeError(f"patch target not found for {desc.lower()} in {p}")
    p.write_text(txt.replace(old, new, 1), encoding="utf-8")
    print(f"    [applied] {desc.lower()} ({rel_path})")


def main() -> None:
    # 1a. Unlock LLM_FUSED_OP_FLASH_ATTN_KV_ROWS on Volta (sm_70) across VEC, TILE (ncols<=16 / MTP), and MMA_F16 (ncols>=32 / prefill)
    patch_once(
        "ggml/src/ggml-cuda/fattn.cu",
        """    // without a bias only the MMA and vec kernels read K/V through kv_rows
    if (kv_rows) {
        if (!(GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && mask)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        float logit_softcap = 0.0f;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

        // the vec kernel reads quantized/bf16/f8 K/V in place, the MMA kernel would convert the whole cache to f16
        // only for K/V pairs with a compiled vec kernel, the f16 fallback of the vec kernel also converts the whole cache
        const bool vec_rows = n_kv % FATTN_KQ_STRIDE == 0 &&
            (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) && K->type != GGML_TYPE_F32 && V->type != GGML_TYPE_F32 &&
            Q->ne[1] == 1 && logit_softcap == 0.0f && ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr;
        if (vec_rows) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return Q->ne[0] != 40 && Q->ne[0] != 72 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }""",
        """    // without a bias the MMA, tile, and vec kernels read K/V through kv_rows (Volta sm_70 + Turing+)
    if (kv_rows) {
        if (!(GGML_CUDA_CC_IS_NVIDIA(cc) && (turing_mma_available(cc) || volta_mma_available(cc)) && mask)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        float logit_softcap = 0.0f;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

        // the vec kernel reads quantized/bf16/f8 K/V in place, the MMA kernel would convert the whole cache to f16
        // only for K/V pairs with a compiled vec kernel, the f16 fallback of the vec kernel also converts the whole cache
        const bool vec_rows = n_kv % FATTN_KQ_STRIDE == 0 &&
            (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) && K->type != GGML_TYPE_F32 && V->type != GGML_TYPE_F32 &&
            Q->ne[1] == 1 && logit_softcap == 0.0f && ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr;
        if (vec_rows) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (volta_mma_available(cc)) {
            if (Q->ne[0] == 40 || Q->ne[0] == 72) {
                return BEST_FATTN_KERNEL_NONE;
            }
            const int ncols2_v = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);
            if (Q->ne[1] * ncols2_v <= 16) {
                return (Q->ne[0] == 576 && gqa_ratio % 4 != 0) ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;
            }
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        return Q->ne[0] != 40 && Q->ne[0] != 72 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }""",
        "Volta sm_70 kv_rows indexed FlashAttention (VEC + TILE + MMA_F16)",
    )

    # 1b. Use in-place quantized VEC FlashAttention on Volta for single-token GQA decode (!kv_rows) instead of full-cache FP16 conversion
    patch_once(
        "ggml/src/ggml-cuda/fattn.cu",
        """    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel && Q->ne[1] * ncols2 <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }""",
        """    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        const bool quantized = ggml_is_quantized(K->type) || ggml_is_quantized(V->type);
        if (can_use_vector_kernel && (Q->ne[1] * ncols2 <= 2 ||
                (quantized && Q->ne[1] == 1 && ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr))) {
            return BEST_FATTN_KERNEL_VEC;
        }""",
        "Volta sm_70 in-place quantized KV VEC decode for GQA > 2",
    )

    # 2. Enable KV_indirection in Volta MMA FlashAttention (both iter and process_tile) so KV_rows_ptr is honored after to_fp16_rows
    patch_once(
        "ggml/src/ggml-cuda/fattn-mma-f16.cuh",
        """    constexpr int  nstages         = ggml_cuda_fattn_mma_get_nstages  (DKQ, DV, ncols1, ncols2, use_sparse);

    // FIXME this is causing performance regressions on AMD/V100.
#ifdef TURING_MMA_AVAILABLE
    constexpr bool KV_indirection = true;
#else
    constexpr bool KV_indirection = use_sparse;
#endif // TURING_MMA_AVAILABLE""",
        """    constexpr int  nstages         = ggml_cuda_fattn_mma_get_nstages  (DKQ, DV, ncols1, ncols2, use_sparse);

    // Enable KV_indirection on Volta (sm_70) as well as Turing+ so kv_rows / unified KV cache reads valid converted rows
#if defined(TURING_MMA_AVAILABLE) || defined(VOLTA_MMA_AVAILABLE)
    constexpr bool KV_indirection = true;
#else
    constexpr bool KV_indirection = use_sparse;
#endif // defined(TURING_MMA_AVAILABLE) || defined(VOLTA_MMA_AVAILABLE)""",
        "Volta sm_70 KV_indirection=true in flash_attn_ext_f16_iter",
    )

    patch_once(
        "ggml/src/ggml-cuda/fattn-mma-f16.cuh",
        """    constexpr int  nstages         = ggml_cuda_fattn_mma_get_nstages       (DKQ, DV, ncols1, ncols2, use_sparse);

    // FIXME this is causing performance regressions on AMD/V100.
#ifdef TURING_MMA_AVAILABLE
    constexpr bool KV_indirection = true;
#else
    constexpr bool KV_indirection = use_sparse;
#endif // TURING_MMA_AVAILABLE""",
        """    constexpr int  nstages         = ggml_cuda_fattn_mma_get_nstages       (DKQ, DV, ncols1, ncols2, use_sparse);

    // Enable KV_indirection on Volta (sm_70) as well as Turing+ so kv_rows / unified KV cache reads valid converted rows
#if defined(TURING_MMA_AVAILABLE) || defined(VOLTA_MMA_AVAILABLE)
    constexpr bool KV_indirection = true;
#else
    constexpr bool KV_indirection = use_sparse;
#endif // defined(TURING_MMA_AVAILABLE) || defined(VOLTA_MMA_AVAILABLE)""",
        "Volta sm_70 KV_indirection=true in flash_attn_ext_f16_process_tile",
    )

    # 3. Wire dst->src[5] (kv_rows) through launch_fattn_tile_switch_ncols2 so Volta MTP verification (ncols <= 16) reads kv_rows
    patch_once(
        "ggml/src/ggml-cuda/fattn-tile.cuh",
        """    // a mask with a head dimension is not shared by the Q heads of a K/V head
    const bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && Q->ne[1] <= gqa_limit && K->ne[1] % FATTN_KQ_STRIDE == 0;

    if constexpr (DKQ == 64 || DKQ == 128) {
        if (ggml_flash_attn_ext_bias_is_indexed(dst)) {
            if (dst->src[5]) {
                launch_fattn_tile_switch_ncols1<DKQ, DV, 1, use_logit_softcap, type_K, type_V, true, true>(ctx, dst);
            } else {
                launch_fattn_tile_switch_ncols1<DKQ, DV, 1, use_logit_softcap, type_K, type_V, true, false>(ctx, dst);
            }
            return;
        }
    }

    if constexpr (DKQ == 320) {
        // This branch is only used for Mistral Small 4 which has a GQA ratio of 32.
        // On AMD, simply use that GQA ratio with 32 columns / block since we always have enough SRAM.
        // On NVIDIA however, the tile kernel is only used for GPUs that can't use the mma kernel (Pascal and older).
        // Therefore, use a GQA ratio of 16 with 16 columns / block to stay below 48 kiB of SRAM / block.
#ifdef GGML_USE_HIP
        if (use_gqa_opt && gqa_ratio % 32 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 32, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }
#else
        if (use_gqa_opt && gqa_ratio % 16 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 16, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }
#endif // GGML_USE_HIP
        GGML_ABORT("flash-attn tile (320/256): expected GQA ratio multiple of 32");
    }

    if constexpr (DKQ == 576) {
        if (use_gqa_opt && gqa_ratio % 16 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 16, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }
        if (use_gqa_opt && gqa_ratio % 4 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 4, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }
    }

    if constexpr (DKQ == 192) {
        // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
        if (use_gqa_opt && gqa_ratio % 16 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 16, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }
        if (use_gqa_opt && gqa_ratio % 8 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV,  8, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }
        GGML_ABORT("flash-attn tile (192/128): expected GQA ratio multiple of 8");
    }

    if constexpr (DKQ <= 512 && DKQ != 320 && DKQ != 192) {
        if (use_gqa_opt && gqa_ratio % 8 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 8, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 4 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 4, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 2 == 0) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 2, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }

        if constexpr (DV <= 256) {
            launch_fattn_tile_switch_ncols1<DKQ, DV, 1, use_logit_softcap, type_K, type_V, false, false>(ctx, dst);
            return;
        }
    }""",
        """    // a mask with a head dimension is not shared by the Q heads of a K/V head
    const int64_t n_kv_cols = dst->src[5] ? dst->src[5]->ne[0] : K->ne[1];
    const bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && Q->ne[1] <= gqa_limit && n_kv_cols % FATTN_KQ_STRIDE == 0;

#define LAUNCH_FATTN_TILE_NO_BIAS(NCOLS2) \\
    do { \\
        if (dst->src[5]) { \\
            launch_fattn_tile_switch_ncols1<DKQ, DV, (NCOLS2), use_logit_softcap, type_K, type_V, false, true>(ctx, dst); \\
        } else { \\
            launch_fattn_tile_switch_ncols1<DKQ, DV, (NCOLS2), use_logit_softcap, type_K, type_V, false, false>(ctx, dst); \\
        } \\
    } while (0)

    if constexpr (DKQ == 64 || DKQ == 128) {
        if (ggml_flash_attn_ext_bias_is_indexed(dst)) {
            if (dst->src[5]) {
                launch_fattn_tile_switch_ncols1<DKQ, DV, 1, use_logit_softcap, type_K, type_V, true, true>(ctx, dst);
            } else {
                launch_fattn_tile_switch_ncols1<DKQ, DV, 1, use_logit_softcap, type_K, type_V, true, false>(ctx, dst);
            }
            return;
        }
    }

    if constexpr (DKQ == 320) {
        // This branch is only used for Mistral Small 4 which has a GQA ratio of 32.
        // On AMD, simply use that GQA ratio with 32 columns / block since we always have enough SRAM.
        // On NVIDIA however, the tile kernel is only used for GPUs that can't use the mma kernel (Pascal and older).
        // Therefore, use a GQA ratio of 16 with 16 columns / block to stay below 48 kiB of SRAM / block.
#ifdef GGML_USE_HIP
        if (use_gqa_opt && gqa_ratio % 32 == 0) {
            LAUNCH_FATTN_TILE_NO_BIAS(32);
            return;
        }
#else
        if (use_gqa_opt && gqa_ratio % 16 == 0) {
            LAUNCH_FATTN_TILE_NO_BIAS(16);
            return;
        }
#endif // GGML_USE_HIP
        GGML_ABORT("flash-attn tile (320/256): expected GQA ratio multiple of 32");
    }

    if constexpr (DKQ == 576) {
        if (use_gqa_opt && gqa_ratio % 16 == 0) {
            LAUNCH_FATTN_TILE_NO_BIAS(16);
            return;
        }
        if (use_gqa_opt && gqa_ratio % 4 == 0) {
            LAUNCH_FATTN_TILE_NO_BIAS(4);
            return;
        }
    }

    if constexpr (DKQ == 192) {
        // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
        if (use_gqa_opt && gqa_ratio % 16 == 0) {
            LAUNCH_FATTN_TILE_NO_BIAS(16);
            return;
        }
        if (use_gqa_opt && gqa_ratio % 8 == 0) {
            LAUNCH_FATTN_TILE_NO_BIAS(8);
            return;
        }
        GGML_ABORT("flash-attn tile (192/128): expected GQA ratio multiple of 8");
    }

    if constexpr (DKQ <= 512 && DKQ != 320 && DKQ != 192) {
        if (use_gqa_opt && gqa_ratio % 8 == 0) {
            LAUNCH_FATTN_TILE_NO_BIAS(8);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 4 == 0) {
            LAUNCH_FATTN_TILE_NO_BIAS(4);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 2 == 0) {
            LAUNCH_FATTN_TILE_NO_BIAS(2);
            return;
        }

        if constexpr (DV <= 256) {
            LAUNCH_FATTN_TILE_NO_BIAS(1);
            return;
        }
    }
#undef LAUNCH_FATTN_TILE_NO_BIAS""",
        "Volta sm_70 kv_rows support in launch_fattn_tile_switch_ncols2 for MTP verification",
    )

    # 4. Unlock in-place MMVQ decode for IQ4_XS / IQ2_* dynamic quants on Volta (sm_70) instead of heavier cuBLAS dequant
    patch_once(
        "ggml/src/ggml-cuda/mmvq.cu",
        "        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;",
        "        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_VOLTA;",
        "Volta sm_70 in-place MMVQ decode for IQ4_XS / UD-*_XL dynamic quants",
    )

    # 5. Advise Linux kernel to back large (>=64 MiB) model/PLE/MoE mmaps with 2 MB Transparent HugePages (MADV_HUGEPAGE)
    patch_once(
        "src/llama-mmap.cpp",
        """        addr = mmap(NULL, file->size(), PROT_READ, flags, fd, 0);
        if (addr == MAP_FAILED) {
            throw std::runtime_error(format("mmap failed: %s", strerror(errno)));
        }""",
        """        addr = mmap(NULL, file->size(), PROT_READ, flags, fd, 0);
        if (addr == MAP_FAILED) {
            throw std::runtime_error(format("mmap failed: %s", strerror(errno)));
        }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
        if (file->size() >= (64ULL << 20)) {
            (void) madvise(addr, file->size(), MADV_HUGEPAGE);
        }
#endif""",
        "Linux 2 MB HugePage madvise(MADV_HUGEPAGE) on >=64 MiB model/PLE/MoE mmaps",
    )

    print("    [ok] all aether volta sm_70 patches applied cleanly.")


if __name__ == "__main__":
    main()
