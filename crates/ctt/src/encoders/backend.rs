//! Internal trait that pins the per-encoder API shape.

use crate::error::Result;
use crate::quality::Quality;
use crate::surface::{FormatDesc, SurfaceRef};

#[cfg_attr(
    not(any(
        feature = "encoder-bc7enc",
        feature = "encoder-bc7f",
        feature = "encoder-intel",
        feature = "encoder-etcpak",
        feature = "encoder-amd",
        feature = "encoder-astcenc",
    )),
    expect(dead_code)
)]
pub(crate) trait Encoder {
    type Settings: Default;

    fn name() -> &'static str;
    fn supported_formats() -> &'static [ktx2::Format];
    /// Pixel format the encoder expects to receive in `compress`.
    fn required_input_format(format: ktx2::Format) -> ktx2::Format;
    /// Compress `surface`, read as `desc`, into `format`.
    fn compress(
        surface: SurfaceRef<'_>,
        desc: FormatDesc,
        format: ktx2::Format,
        quality: Quality,
        settings: &Self::Settings,
    ) -> Result<Vec<u8>>;
}
