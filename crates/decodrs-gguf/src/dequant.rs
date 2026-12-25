//! One entry point that decodes a run of whole blocks of any ggml type this
//! crate knows, for row decoders that see many formats in one file.

use crate::{ggml_type::*, nvfp4, quant, quant_iq, quant_k_more, quant_small};

/// Decode `data` (whole blocks of type `ty`) into `out`. Returns `false` for a
/// type without a host dequantiser (nothing is written then).
pub fn dequantize(ty: u32, data: &[u8], out: &mut [f32]) -> bool {
    match ty {
        F32 => {
            for (o, c) in out.iter_mut().zip(data.chunks_exact(4)) {
                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        F16 => {
            for (o, c) in out.iter_mut().zip(data.chunks_exact(2)) {
                *o = quant::f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        BF16 => {
            for (o, c) in out.iter_mut().zip(data.chunks_exact(2)) {
                *o = quant::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        Q8_0 => quant::dequantize_q8_0(data, out),
        Q4_K => quant::dequantize_q4_k(data, out),
        Q6_K => quant::dequantize_q6_k(data, out),
        NVFP4 => nvfp4::dequantize_nvfp4(data, out),
        PQ2_0 => quant::dequantize_pq2_0(data, out),
        PTQ1_0 => quant::dequantize_ptq1_0(data, out),
        Q2_0 => quant_small::dequantize_q2_0(data, out),
        Q4_0 => quant_small::dequantize_q4_0(data, out),
        Q5_0 => quant_small::dequantize_q5_0(data, out),
        IQ4_NL => quant_small::dequantize_iq4_nl(data, out),
        MXFP4 => quant_small::dequantize_mxfp4(data, out),
        Q2_K => quant_k_more::dequantize_q2_k(data, out),
        Q3_K => quant_k_more::dequantize_q3_k(data, out),
        Q5_K => quant_k_more::dequantize_q5_k(data, out),
        IQ4_XS => quant_k_more::dequantize_iq4_xs(data, out),
        IQ2_S => quant_iq::dequantize_iq2_s(data, out),
        IQ3_XXS => quant_iq::dequantize_iq3_xxs(data, out),
        IQ3_S => quant_iq::dequantize_iq3_s(data, out),
        _ => return false,
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_registered_type_has_a_block_size() {
        for ty in [Q2_0, Q4_0, Q5_0, IQ4_NL, MXFP4, Q2_K, Q3_K, Q5_K, IQ4_XS, IQ2_S, IQ3_XXS, IQ3_S] {
            let (blk, bytes) = crate::type_block(ty).expect("block size");
            let data = vec![0u8; bytes as usize * 2];
            let mut out = vec![1f32; blk as usize * 2];
            assert!(dequantize(ty, &data, &mut out), "{}", crate::type_name(ty));
            // an all-zero block has a zero scale, so every weight decodes to (+-)0
            assert!(out.iter().all(|&v| v == 0.0), "{}", crate::type_name(ty));
        }
        assert!(!dequantize(9999, &[], &mut []));
    }
}
