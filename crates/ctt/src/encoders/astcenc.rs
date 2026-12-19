pub use ctt_astcenc as astc;

use crate::encoders::Quality;
use crate::encoders::backend::Encoder;
use crate::error::Result;
use crate::surface::{ColorSpace, FormatDesc, SurfaceRef};
use crate::vk_format::FormatExt as _;

/// How a normal map's X/Y components are laid out across the four astcenc
/// input channels.
///
/// **Only meaningful inside [`AstcencUsage::NormalMap`]** — other usages
/// derive their swizzle from the data shape, not from this enum. The codec
/// stores normals as a 2-channel signal and the shader reconstructs Z as
/// `sqrt(1 - x² - y²)`. The two variants differ only in which input channel
/// carries X vs. Y; pick the one your shader's sample swizzle already
/// expects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum NormalSwizzle {
    /// `rrrg` — X replicated into RGB, Y in alpha. The astcenc default.
    #[default]
    AstcDefault,
    /// `gggr` — Y replicated into RGB, X in alpha. Matches BC5n's layout
    /// so shader code written against BC5n normals keeps working unchanged
    /// after swapping to ASTC.
    Bc5Compat,
}

/// What the texture data represents. Drives profile, flags, and swizzle.
///
/// Picking the right usage is the single most important quality lever: it
/// avoids spending encoding bits on components you don't actually need.
///
/// The target format selects LDR or HDR. `ASTC_*_SFLOAT_BLOCK` (HDR) targets
/// take `Color` or `ColorLdrAlpha`. The other usages need a UNORM or sRGB
/// target.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum AstcencUsage {
    /// Generic color texture; passes RGBA through unchanged. Encodes LDR for
    /// a UNORM or sRGB target, and HDR RGBA for an `ASTC_*_SFLOAT_BLOCK`
    /// target.
    #[default]
    Color,
    /// 2-channel tangent-space normal map. Sets `MAP_NORMAL`, optimizes for
    /// angular error, and applies the chosen 2-channel input swizzle. Z must
    /// be reconstructed in the shader.
    NormalMap { swizzle: NormalSwizzle },
    /// Single-channel mask data (roughness, AO, height, ...). Uses the `rrr1`
    /// swizzle so only the red channel is encoded.
    SingleChannel,
    /// Two-channel mask data (e.g. metallic+roughness). Uses the `rrrg`
    /// swizzle so only red and green are encoded.
    TwoChannel,
    /// Color with HDR RGB and LDR alpha. Alpha is clamped to 0.0..=1.0.
    /// Requires an `ASTC_*_SFLOAT_BLOCK` target.
    ColorLdrAlpha,
    /// HDR data preprocessed into LDR RGBM form.
    ///
    /// RGBM is a "fake HDR" packing: HDR color is stored in a 4-channel LDR
    /// texture where RGB holds a normalized color and the M (alpha) channel
    /// holds a per-pixel shared multiplier. The shader reconstructs the HDR
    /// value as `rgb * m * rgbm_m_scale`. Use this to ship HDR-ish content
    /// through formats and platforms that only support LDR sampling (common
    /// for lightmaps, reflection probes, low-end mobile, and any pipeline
    /// where true fp16/HDR textures aren't an option). The trade-offs are
    /// banding in highlights, a fixed dynamic range capped at
    /// `rgbm_m_scale`, and a hard floor on `m` — values that quantize to
    /// zero produce black or NaN pixels.
    ///
    /// **The caller must do the RGBM packing before handing the surface to
    /// the encoder** — this variant only flips on codec heuristics. Tune
    /// the scale via [`AstcencSettings::rgbm_m_scale`] and follow the
    /// upstream guidance to floor `m` at ~16/255 or 32/255 before encoding.
    Rgbm,
}

/// astcenc-specific encoder settings.
///
/// The `usage` field captures the high-level intent (color, normal map,
/// mask, HDR alpha, RGBM) and is the most important knob — it drives the profile,
/// flag bits, and input swizzle. The remaining bools toggle orthogonal
/// codec features; the `Option` fields override codec defaults only when
/// `Some`.
#[derive(Debug, Clone, Copy, Default)]
pub struct AstcencSettings {
    /// What the texture represents. Defaults to [`AstcencUsage::Color`].
    pub usage: AstcencUsage,
    /// Override the quality preset that would otherwise be derived from the
    /// pipeline's generic [`Quality`]. Use this to pin a specific astcenc
    /// effort level or any custom point on the `[0.0, 100.0]` continuum.
    pub preset: Option<astc::Preset>,
    /// Weight RGB error by the alpha channel — improves alpha precision in
    /// transparent regions at the cost of RGB fidelity there. Recommended for
    /// textures sampled with linear filtering on cutout/transparent content.
    pub use_alpha_weight: bool,
    /// Optimize for perceptual error rather than PSNR. Only meaningful for
    /// color and normal-map usages.
    pub perceptual: bool,
    /// Tune for the `decode_unorm8` ASTC decode mode instead of `decode_fp16`.
    ///
    /// ASTC blocks can be expanded by the GPU two ways: as fp16 (the
    /// historical default, exact intermediate values) or as unorm8 (rounded
    /// to 8-bit during decode). The two paths round differently in the last
    /// bit, so the encoder picks slightly different bit patterns to land on
    /// whichever the runtime will use. Mismatched flag + decode mode costs
    /// a small amount of quality; matched gains it back.
    ///
    /// Set this when the texture will be sampled as a unorm8 texel format
    /// at runtime — the common case for color textures on mobile and most
    /// modern desktop pipelines. astcenc does not allow this flag with an HDR
    /// profile, so it is an error with an `ASTC_*_SFLOAT_BLOCK` target. LDR
    /// sRGB always decodes via unorm8 regardless, so this flag is a no-op for
    /// sRGB color usages.
    pub decode_unorm8: bool,
    /// Custom per-channel error weights `[r, g, b, a]`. Higher values make
    /// the codec spend more bits on that channel. `None` keeps the codec's
    /// defaults (which already include usage-specific tuning, e.g. RGBM
    /// alpha boost).
    pub channel_weights: Option<[f32; 4]>,
    /// Override the RGBM shared-multiplier scale (default 5.0 in RGBM mode).
    /// Ignored unless `usage` is [`AstcencUsage::Rgbm`]. When changing this,
    /// also bump `channel_weights[3]` to roughly `2 * scale` so the M
    /// channel stays accurate.
    pub rgbm_m_scale: Option<f32>,
}

/// All 14 valid ASTC 2D block sizes, as UNORM, sRGB and SFLOAT (HDR).
const SUPPORTED_FORMATS: &[ktx2::Format] = &[
    ktx2::Format::ASTC_4x4_UNORM_BLOCK,
    ktx2::Format::ASTC_4x4_SRGB_BLOCK,
    ktx2::Format::ASTC_5x4_UNORM_BLOCK,
    ktx2::Format::ASTC_5x4_SRGB_BLOCK,
    ktx2::Format::ASTC_5x5_UNORM_BLOCK,
    ktx2::Format::ASTC_5x5_SRGB_BLOCK,
    ktx2::Format::ASTC_6x5_UNORM_BLOCK,
    ktx2::Format::ASTC_6x5_SRGB_BLOCK,
    ktx2::Format::ASTC_6x6_UNORM_BLOCK,
    ktx2::Format::ASTC_6x6_SRGB_BLOCK,
    ktx2::Format::ASTC_8x5_UNORM_BLOCK,
    ktx2::Format::ASTC_8x5_SRGB_BLOCK,
    ktx2::Format::ASTC_8x6_UNORM_BLOCK,
    ktx2::Format::ASTC_8x6_SRGB_BLOCK,
    ktx2::Format::ASTC_8x8_UNORM_BLOCK,
    ktx2::Format::ASTC_8x8_SRGB_BLOCK,
    ktx2::Format::ASTC_10x5_UNORM_BLOCK,
    ktx2::Format::ASTC_10x5_SRGB_BLOCK,
    ktx2::Format::ASTC_10x6_UNORM_BLOCK,
    ktx2::Format::ASTC_10x6_SRGB_BLOCK,
    ktx2::Format::ASTC_10x8_UNORM_BLOCK,
    ktx2::Format::ASTC_10x8_SRGB_BLOCK,
    ktx2::Format::ASTC_10x10_UNORM_BLOCK,
    ktx2::Format::ASTC_10x10_SRGB_BLOCK,
    ktx2::Format::ASTC_12x10_UNORM_BLOCK,
    ktx2::Format::ASTC_12x10_SRGB_BLOCK,
    ktx2::Format::ASTC_12x12_UNORM_BLOCK,
    ktx2::Format::ASTC_12x12_SRGB_BLOCK,
    ktx2::Format::ASTC_4x4_SFLOAT_BLOCK,
    ktx2::Format::ASTC_5x4_SFLOAT_BLOCK,
    ktx2::Format::ASTC_5x5_SFLOAT_BLOCK,
    ktx2::Format::ASTC_6x5_SFLOAT_BLOCK,
    ktx2::Format::ASTC_6x6_SFLOAT_BLOCK,
    ktx2::Format::ASTC_8x5_SFLOAT_BLOCK,
    ktx2::Format::ASTC_8x6_SFLOAT_BLOCK,
    ktx2::Format::ASTC_8x8_SFLOAT_BLOCK,
    ktx2::Format::ASTC_10x5_SFLOAT_BLOCK,
    ktx2::Format::ASTC_10x6_SFLOAT_BLOCK,
    ktx2::Format::ASTC_10x8_SFLOAT_BLOCK,
    ktx2::Format::ASTC_10x10_SFLOAT_BLOCK,
    ktx2::Format::ASTC_12x10_SFLOAT_BLOCK,
    ktx2::Format::ASTC_12x12_SFLOAT_BLOCK,
];

/// Whether `format` is one of the `ASTC_*_SFLOAT_BLOCK` formats: the ASTC
/// formats for HDR blocks. Only GPUs with ASTC HDR support load them.
fn is_sfloat(format: ktx2::Format) -> bool {
    // VK_EXT_texture_compression_astc_hdr: ASTC 4x4 SFLOAT through 12x12 SFLOAT.
    (1000066000..=1000066013).contains(&format.value())
}

/// The astcenc profile for `settings` with a `format` target. Returns an
/// error for settings that cannot make a usable texture in `format`.
pub(crate) fn profile_for(
    format: ktx2::Format,
    settings: &AstcencSettings,
) -> Result<astc::Profile> {
    let usage = settings.usage;
    let (w, h) = format
        .block_size()
        .expect("ASTC format must have block size");

    if !is_sfloat(format) {
        return match usage {
            AstcencUsage::ColorLdrAlpha => {
                Err(crate::error::Error::UnsupportedConversion(format!(
                    "astcenc usage {usage:?} needs an ASTC SFLOAT format such as \
                     astc_{w}x{h}_hdr; use Color with {format:?}"
                )))
            }
            // Normal maps and single/two-channel masks are intrinsically linear.
            AstcencUsage::NormalMap { .. }
            | AstcencUsage::SingleChannel
            | AstcencUsage::TwoChannel => Ok(astc::Profile::Ldr),
            AstcencUsage::Color | AstcencUsage::Rgbm => Ok(match format.normalize().1 {
                ColorSpace::Srgb => astc::Profile::LdrSrgb,
                ColorSpace::Linear => astc::Profile::Ldr,
            }),
        };
    }

    let profile = match usage {
        AstcencUsage::Color => astc::Profile::Hdr,
        AstcencUsage::ColorLdrAlpha => astc::Profile::HdrRgbLdrA,
        // Legal ASTC, but the file is no better than the UNORM format and
        // only loads on GPUs with ASTC HDR support.
        AstcencUsage::NormalMap { .. }
        | AstcencUsage::SingleChannel
        | AstcencUsage::TwoChannel
        | AstcencUsage::Rgbm => {
            return Err(crate::error::Error::UnsupportedConversion(format!(
                "astcenc usage {usage:?} is for LDR data; use an LDR ASTC format such as \
                 astc_{w}x{h} instead of {format:?}, which only loads on GPUs with ASTC HDR \
                 support"
            )));
        }
    };
    if settings.decode_unorm8 {
        return Err(crate::error::Error::UnsupportedConversion(format!(
            "astcenc decode_unorm8 only applies to LDR textures, but {format:?} is HDR; \
             turn decode_unorm8 off"
        )));
    }
    Ok(profile)
}

pub struct AstcencEncoder;

impl Encoder for AstcencEncoder {
    type Settings = AstcencSettings;

    fn name() -> &'static str {
        "astcenc"
    }

    fn supported_formats() -> &'static [ktx2::Format] {
        SUPPORTED_FORMATS
    }

    fn required_input_format(format: ktx2::Format) -> ktx2::Format {
        if is_sfloat(format) {
            ktx2::Format::R16G16B16A16_SFLOAT
        } else {
            ktx2::Format::R8G8B8A8_UNORM
        }
    }

    fn compress(
        surface: SurfaceRef<'_>,
        desc: FormatDesc,
        format: ktx2::Format,
        quality: Quality,
        settings: &AstcencSettings,
    ) -> Result<Vec<u8>> {
        let (block_width, block_height) = format
            .block_size()
            .expect("ASTC format must have block size");

        // astcenc's image dimensions cross the FFI boundary into signed-int
        // arithmetic inside the C library; reject inputs that don't fit in i32
        // rather than risking overflow there.
        check_i32_dims(surface.width, surface.height)?;

        let profile = profile_for(format, settings)?;
        let preset = settings.preset.unwrap_or_else(|| default_preset(quality));
        let flags = flags_for(settings);
        let swizzle = swizzle_for(settings.usage);
        let data_type = data_type_for(format);

        let mut config = astc::config_init(
            profile,
            block_width as u32,
            block_height as u32,
            1,
            preset,
            flags,
        )
        .map_err(|e| crate::error::Error::Compression(e.to_string()))?;

        if let Some([r, g, b, a]) = settings.channel_weights {
            config.cw_r_weight = r;
            config.cw_g_weight = g;
            config.cw_b_weight = b;
            config.cw_a_weight = a;
        }
        if let Some(scale) = settings.rgbm_m_scale {
            config.rgbm_m_scale = scale;
        }

        #[cfg(feature = "rayon")]
        let ctx = astc::Context::new_parallel(&config);
        #[cfg(not(feature = "rayon"))]
        let ctx = astc::Context::new(&config);
        let mut ctx = ctx.map_err(|e| crate::error::Error::Compression(e.to_string()))?;

        // astcenc_image has no row-stride field, so the C side assumes tightly
        // packed input. Repack when the surface carries padded rows; this costs
        // one full-image copy but only on the padded path (tight surfaces
        // borrow their data unchanged).
        let tight = surface.tight_data(desc.format);
        let mut data_ptr = tight.as_ptr() as *mut std::ffi::c_void;
        let mut img = astc::bindings::astcenc_image {
            dim_x: surface.width,
            dim_y: surface.height,
            dim_z: 1,
            data_type,
            data: &mut data_ptr,
        };

        let output_size = astc_output_size(
            surface.width,
            surface.height,
            block_width as u32,
            block_height as u32,
        )?;
        let mut output = Vec::new();
        output.try_reserve_exact(output_size).map_err(|e| {
            crate::error::Error::Compression(format!(
                "cannot allocate {output_size} bytes for ASTC output: {e}"
            ))
        })?;
        output.resize(output_size, 0);

        ctx.compress(&mut img, swizzle, &mut output)
            .map_err(|e| crate::error::Error::Compression(e.to_string()))?;

        Ok(output)
    }
}

fn flags_for(settings: &AstcencSettings) -> astc::Flags {
    // SELF_DECOMPRESS_ONLY is a pure compression-side optimization (smaller
    // lookup tables, faster context creation) — safe to always set because
    // ctt never decompresses through this codec instance.
    let mut flags = astc::Flags::SELF_DECOMPRESS_ONLY;
    match settings.usage {
        AstcencUsage::NormalMap { .. } => flags |= astc::Flags::MAP_NORMAL,
        AstcencUsage::Rgbm => flags |= astc::Flags::MAP_RGBM,
        _ => {}
    }
    if settings.use_alpha_weight {
        flags |= astc::Flags::USE_ALPHA_WEIGHT;
    }
    if settings.perceptual {
        flags |= astc::Flags::USE_PERCEPTUAL;
    }
    if settings.decode_unorm8 {
        flags |= astc::Flags::USE_DECODE_UNORM8;
    }
    flags
}

fn swizzle_for(usage: AstcencUsage) -> astc::Swizzle {
    match usage {
        AstcencUsage::NormalMap {
            swizzle: NormalSwizzle::AstcDefault,
        } => astc::Swizzle::RRRG,
        AstcencUsage::NormalMap {
            swizzle: NormalSwizzle::Bc5Compat,
        } => astc::Swizzle::GGGR,
        AstcencUsage::SingleChannel => astc::Swizzle::RRR1,
        AstcencUsage::TwoChannel => astc::Swizzle::RRRG,
        AstcencUsage::Color | AstcencUsage::ColorLdrAlpha | AstcencUsage::Rgbm => {
            astc::Swizzle::IDENTITY
        }
    }
}

fn data_type_for(format: ktx2::Format) -> astc::bindings::astcenc_type {
    use astc::bindings::{astcenc_type_ASTCENC_TYPE_F16, astcenc_type_ASTCENC_TYPE_U8};
    if is_sfloat(format) {
        astcenc_type_ASTCENC_TYPE_F16
    } else {
        astcenc_type_ASTCENC_TYPE_U8
    }
}

fn default_preset(quality: Quality) -> astc::Preset {
    // astcenc quality is a float on [0.0, 100.0]; the named presets are just
    // points on that continuum (Fastest=0, Fast=10, Medium=60, Thorough=98,
    // VeryThorough=99, Exhaustive=100). Keep all six tiers distinct and
    // monotonic, but hold Basic at Medium (60.0) to preserve default
    // performance.
    match quality {
        Quality::UltraFast => astc::Preset::Fastest, // 0.0
        Quality::VeryFast => astc::Preset::Fast,     // 10.0
        Quality::Fast => astc::Preset::Custom(35.0),
        Quality::Basic => astc::Preset::Medium,        // 60.0
        Quality::Slow => astc::Preset::Thorough,       // 98.0
        Quality::VerySlow => astc::Preset::Exhaustive, // 100.0
    }
}

/// Bytes of ASTC output for a `width × height` image at the given block size.
///
/// Every ASTC block is a fixed 16 bytes.
fn astc_output_size(width: u32, height: u32, block_width: u32, block_height: u32) -> Result<usize> {
    let blocks_x = width.div_ceil(block_width) as usize;
    let blocks_y = height.div_ceil(block_height) as usize;
    blocks_x
        .checked_mul(blocks_y)
        .and_then(|blocks| blocks.checked_mul(16))
        .ok_or_else(|| {
            crate::error::Error::InvalidDimensions(format!(
                "ASTC output size overflows usize for {width}x{height} with \
                 {block_width}x{block_height} blocks"
            ))
        })
}

/// Reject dimensions that don't fit in `i32`. astcenc holds image extents as
/// C ints internally, so pathological inputs would overflow there; fail
/// cleanly at the boundary instead.
fn check_i32_dims(width: u32, height: u32) -> Result<()> {
    if i32::try_from(width).is_err() || i32::try_from(height).is_err() {
        return Err(crate::error::Error::InvalidDimensions(format!(
            "astcenc encoder requires width/height to fit in i32, got {width}x{height}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alpha::AlphaMode;
    use crate::surface::{ColorSpace, Surface};

    const DESC: FormatDesc = FormatDesc {
        format: ktx2::Format::R8G8B8A8_UNORM,
        color_space: ColorSpace::Linear,
        alpha: AlphaMode::Opaque,
    };

    /// Build an RGBA8 surface with a non-uniform pattern and the given row
    /// stride. Bytes between the packed row payload and `stride` are filled
    /// with a sentinel so a stride-ignoring read would corrupt the result.
    fn patterned(width: u32, height: u32, stride: u32) -> Surface {
        assert!(stride >= width * 4);
        let mut data = vec![0xABu8; (stride * height) as usize];
        for y in 0..height {
            for x in 0..width {
                let off = (y * stride + x * 4) as usize;
                let v = (x.wrapping_mul(7).wrapping_add(y.wrapping_mul(13)) & 0xff) as u8;
                data[off..off + 4].copy_from_slice(&[
                    v,
                    v.wrapping_add(50),
                    v.wrapping_add(100),
                    255,
                ]);
            }
        }
        Surface {
            data,
            width,
            height,
            depth: 1,
            stride,
            slice_stride: 0,
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn output_size_does_not_wrap() {
        // 65536×65536 at 4×4 → 16384×16384 blocks × 16 bytes. The u32 product
        // (4_294_967_296) wraps to 0; the widened computation must not.
        let size = astc_output_size(65536, 65536, 4, 4).unwrap();
        assert_eq!(size, 16384usize * 16384 * 16);
        assert!(size > u32::MAX as usize);
    }

    #[cfg(target_pointer_width = "32")]
    #[test]
    fn output_size_overflow_is_rejected() {
        assert!(astc_output_size(65536, 65536, 4, 4).is_err());
    }

    #[test]
    fn quality_presets_distinct_and_monotonic() {
        let tiers = [
            Quality::UltraFast,
            Quality::VeryFast,
            Quality::Fast,
            Quality::Basic,
            Quality::Slow,
            Quality::VerySlow,
        ];
        let values: Vec<f32> = tiers
            .iter()
            .map(|&q| default_preset(q).as_float())
            .collect();
        for pair in values.windows(2) {
            assert!(
                pair[0] < pair[1],
                "quality presets must strictly increase, got {values:?}",
            );
        }
        // Basic must stay at Medium to preserve default performance.
        assert_eq!(default_preset(Quality::Basic).as_float(), 60.0);
    }

    #[test]
    fn padded_stride_matches_tight() {
        let tight = patterned(8, 8, 8 * 4);
        let padded = patterned(8, 8, 8 * 4 + 16);
        let a = AstcencEncoder::compress(
            tight.as_ref(),
            DESC,
            ktx2::Format::ASTC_4x4_UNORM_BLOCK,
            Quality::Fast,
            &AstcencSettings::default(),
        )
        .unwrap();
        let b = AstcencEncoder::compress(
            padded.as_ref(),
            DESC,
            ktx2::Format::ASTC_4x4_UNORM_BLOCK,
            Quality::Fast,
            &AstcencSettings::default(),
        )
        .unwrap();
        assert_eq!(a, b, "padded-stride encode must match tight encode");
    }

    const HDR_DESC: FormatDesc = FormatDesc {
        format: ktx2::Format::R16G16B16A16_SFLOAT,
        color_space: ColorSpace::Linear,
        alpha: AlphaMode::Opaque,
    };

    /// RGBA16F pixels whose RGB climbs smoothly from 0.05 to ~200: well
    /// past the 1.0 that LDR blocks can store.
    fn hdr_pixels(width: u32, height: u32) -> Vec<[f32; 4]> {
        (0..height)
            .flat_map(|y| {
                (0..width).map(move |x| {
                    let t = (x + y * width) as f32 / (width * height - 1) as f32;
                    let v = 0.05 * 4000f32.powf(t);
                    [v, v * 0.5, v * 0.25, 1.0]
                })
            })
            .collect()
    }

    fn f16_surface(pixels: &[[f32; 4]], width: u32, height: u32) -> Surface {
        let data = pixels
            .iter()
            .flatten()
            .flat_map(|&c| half::f16::from_f32(c).to_le_bytes())
            .collect();
        Surface {
            data,
            width,
            height,
            depth: 1,
            stride: width * 8,
            slice_stride: 0,
        }
    }

    /// Decode ASTC blocks to RGBA f32 with astcenc's own decoder.
    fn decode_hdr(blocks: &[u8], width: u32, height: u32) -> Vec<[f32; 4]> {
        let config = astc::config_init(
            astc::Profile::HdrRgbLdrA,
            4,
            4,
            1,
            astc::Preset::Medium,
            astc::Flags::DECOMPRESS_ONLY,
        )
        .unwrap();
        let mut ctx = astc::Context::new(&config).unwrap();
        let mut out = vec![[0f32; 4]; (width * height) as usize];
        let mut data_ptr = out.as_mut_ptr() as *mut std::ffi::c_void;
        let mut img = astc::bindings::astcenc_image {
            dim_x: width,
            dim_y: height,
            dim_z: 1,
            data_type: astc::bindings::astcenc_type_ASTCENC_TYPE_F32,
            data: &mut data_ptr,
        };
        ctx.decompress(blocks, &mut img, astc::Swizzle::IDENTITY)
            .unwrap();
        out
    }

    /// RMS error between `want` and `got` RGB, in stops (log2 units).
    fn rms_log2_error(want: &[[f32; 4]], got: &[[f32; 4]]) -> f32 {
        let sum: f32 = want
            .iter()
            .zip(got)
            .flat_map(|(w, g)| (0..3).map(move |c| (g[c].max(1e-4).log2() - w[c].log2()).powi(2)))
            .sum();
        (sum / (want.len() * 3) as f32).sqrt()
    }

    /// `Color` and `ColorLdrAlpha` keep RGB values far above 1.0 through an
    /// SFLOAT target.
    #[test]
    fn sfloat_target_round_trips_hdr() {
        let (width, height) = (16, 16);
        let pixels = hdr_pixels(width, height);
        let surface = f16_surface(&pixels, width, height);
        let format = ktx2::Format::ASTC_4x4_SFLOAT_BLOCK;
        assert_eq!(
            AstcencEncoder::required_input_format(format),
            ktx2::Format::R16G16B16A16_SFLOAT
        );

        for usage in [AstcencUsage::Color, AstcencUsage::ColorLdrAlpha] {
            let settings = AstcencSettings {
                usage,
                ..Default::default()
            };
            let blocks = AstcencEncoder::compress(
                surface.as_ref(),
                HDR_DESC,
                format,
                Quality::Fast,
                &settings,
            )
            .unwrap();
            let decoded = decode_hdr(&blocks, width, height);

            // Loose bounds: astcenc's output differs slightly between SIMD
            // backends. A clamped or LDR encode is off by several stops.
            let rms = rms_log2_error(&pixels, &decoded);
            assert!(rms < 0.1, "{usage:?}: RMS error {rms} stops");
            assert!(
                decoded.iter().any(|p| p[0] > 100.0),
                "{usage:?}: HDR range was clamped"
            );
        }
    }

    /// With an SFLOAT target, `Color` keeps alpha above 1.0 and
    /// `ColorLdrAlpha` clamps it to 1.0.
    #[test]
    fn sfloat_target_alpha_range() {
        let (width, height) = (8, 8);
        let pixels = vec![[0.5, 0.5, 0.5, 4.0]; (width * height) as usize];
        let surface = f16_surface(&pixels, width, height);
        for (usage, alpha) in [
            (AstcencUsage::Color, 4.0),
            (AstcencUsage::ColorLdrAlpha, 1.0),
        ] {
            let blocks = AstcencEncoder::compress(
                surface.as_ref(),
                HDR_DESC,
                ktx2::Format::ASTC_4x4_SFLOAT_BLOCK,
                Quality::Fast,
                &AstcencSettings {
                    usage,
                    ..Default::default()
                },
            )
            .unwrap();
            let decoded = decode_hdr(&blocks, width, height);
            assert!(
                decoded.iter().all(|p| (p[3] - alpha).abs() < 0.05),
                "{usage:?}: want alpha {alpha}, got {}",
                decoded[0][3]
            );
        }
    }

    /// The target format selects LDR or HDR.
    #[test]
    fn format_selects_profile() {
        let color = AstcencSettings::default();
        for (format, profile) in [
            (ktx2::Format::ASTC_6x5_UNORM_BLOCK, astc::Profile::Ldr),
            (ktx2::Format::ASTC_6x5_SRGB_BLOCK, astc::Profile::LdrSrgb),
            (ktx2::Format::ASTC_6x5_SFLOAT_BLOCK, astc::Profile::Hdr),
        ] {
            assert_eq!(profile_for(format, &color).unwrap(), profile, "{format:?}");
        }
        let ldr_alpha = AstcencSettings {
            usage: AstcencUsage::ColorLdrAlpha,
            ..Default::default()
        };
        assert_eq!(
            profile_for(ktx2::Format::ASTC_6x5_SFLOAT_BLOCK, &ldr_alpha).unwrap(),
            astc::Profile::HdrRgbLdrA
        );
    }

    #[test]
    fn color_ldr_alpha_rejects_ldr_target() {
        let surface = f16_surface(&hdr_pixels(4, 4), 4, 4);
        for format in [
            ktx2::Format::ASTC_6x5_UNORM_BLOCK,
            ktx2::Format::ASTC_6x5_SRGB_BLOCK,
        ] {
            let err = AstcencEncoder::compress(
                surface.as_ref(),
                HDR_DESC,
                format,
                Quality::Fast,
                &AstcencSettings {
                    usage: AstcencUsage::ColorLdrAlpha,
                    ..Default::default()
                },
            )
            .unwrap_err();
            assert!(
                matches!(&err, crate::error::Error::UnsupportedConversion(m) if m.contains("astc_6x5_hdr")),
                "{format:?}: {err:?}"
            );
        }
    }

    /// The pipeline asks for the required input format before loading or
    /// mipmapping anything, so bad settings must fail there.
    #[test]
    fn pipeline_rejects_hdr_usage_before_pixel_work() {
        let step = crate::processing::encode::EncoderStep {
            target_format: ktx2::Format::ASTC_4x4_UNORM_BLOCK,
            quality: Quality::Fast,
            encoder: crate::encoders::Encoder::Astcenc(AstcencSettings {
                usage: AstcencUsage::ColorLdrAlpha,
                ..Default::default()
            }),
        };
        assert!(matches!(
            step.required_input(),
            Err(crate::error::Error::UnsupportedConversion(_))
        ));
    }

    #[test]
    fn hdr_rejects_decode_unorm8() {
        let format = ktx2::Format::ASTC_4x4_SFLOAT_BLOCK;
        for usage in [AstcencUsage::Color, AstcencUsage::ColorLdrAlpha] {
            let settings = AstcencSettings {
                usage,
                decode_unorm8: true,
                ..Default::default()
            };
            let err = profile_for(format, &settings).unwrap_err();
            assert!(
                matches!(err, crate::error::Error::UnsupportedConversion(_)),
                "{usage:?}: {err:?}"
            );
        }
        // LDR targets still accept it.
        let ldr = AstcencSettings {
            decode_unorm8: true,
            ..Default::default()
        };
        profile_for(ktx2::Format::ASTC_4x4_UNORM_BLOCK, &ldr).unwrap();
    }

    /// LDR usages in an SFLOAT texture would only narrow which GPUs can load
    /// it, so they are rejected and pointed at the matching LDR format.
    #[test]
    fn ldr_usages_reject_sfloat_target() {
        for usage in [
            AstcencUsage::NormalMap {
                swizzle: NormalSwizzle::AstcDefault,
            },
            AstcencUsage::SingleChannel,
            AstcencUsage::TwoChannel,
            AstcencUsage::Rgbm,
        ] {
            let settings = AstcencSettings {
                usage,
                ..Default::default()
            };
            let err = profile_for(ktx2::Format::ASTC_6x5_SFLOAT_BLOCK, &settings).unwrap_err();
            assert!(
                matches!(&err, crate::error::Error::UnsupportedConversion(m) if m.contains("astc_6x5")),
                "{usage:?}: {err:?}"
            );
            profile_for(ktx2::Format::ASTC_6x5_UNORM_BLOCK, &settings).unwrap();
        }
    }

    #[cfg(feature = "rayon")]
    #[test]
    fn shared_context_matches_single_worker() {
        let surface = patterned(19, 13, 19 * 4 + 12);
        crate::encoders::assert_parallel_matches_serial(|| {
            AstcencEncoder::compress(
                surface.as_ref(),
                DESC,
                ktx2::Format::ASTC_4x4_UNORM_BLOCK,
                Quality::Fast,
                &AstcencSettings::default(),
            )
            .unwrap()
        });
    }
}
