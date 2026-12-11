//! PNG encoding of RGBA images.

use png::{BitDepth, ColorType, DeflateCompression, Encoder, EncodingError, Filter};

/// zlib level. On tiles it is about as fast as level 6 on RGBA and still smaller.
const LEVEL: u8 = 5;

/// Open-addressing table from a pixel to its palette index; twice the palette size.
const SLOTS: usize = 512;

/// The image as palette indices, or `None` if it has more than 256 colours.
/// Entries with alpha below 255 come first, so the tRNS chunk stays short.
fn index(rgba: &[u8]) -> Option<(Vec<[u8; 4]>, Vec<u8>)> {
    let mut keys = [0u32; SLOTS];
    let mut slots = [u16::MAX; SLOTS];
    let mut colors: Vec<u32> = Vec::with_capacity(256);
    let mut indices = Vec::with_capacity(rgba.len() / 4);
    let mut last: Option<(u32, u8)> = None;
    for px in rgba.as_chunks::<4>().0 {
        let p = u32::from_le_bytes(*px);
        let i = match last {
            Some((q, i)) if q == p => i,
            _ => {
                let mut s = (p.wrapping_mul(0x9E37_79B1) >> 23) as usize;
                let i = loop {
                    if slots[s] == u16::MAX {
                        if colors.len() == 256 {
                            return None;
                        }
                        slots[s] = colors.len() as u16;
                        keys[s] = p;
                        colors.push(p);
                        break slots[s] as u8;
                    }
                    if keys[s] == p {
                        break slots[s] as u8;
                    }
                    s = (s + 1) % SLOTS;
                };
                last = Some((p, i));
                i
            }
        };
        indices.push(i);
    }
    let mut order: Vec<u8> = (0..colors.len()).map(|i| i as u8).collect();
    order.sort_by_key(|&i| colors[i as usize] >> 24 == 255);
    let mut remap = [0u8; 256];
    for (new, &old) in order.iter().enumerate() {
        remap[old as usize] = new as u8;
    }
    for i in &mut indices {
        *i = remap[*i as usize];
    }
    let palette = order
        .iter()
        .map(|&i| colors[i as usize].to_le_bytes())
        .collect();
    Some((palette, indices))
}

/// Encodes `height` rows of `width` RGBA pixels as a PNG that decodes to the same bytes:
/// an 8-bit palette plus tRNS when the image has at most 256 colours, else 8-bit RGBA.
///
/// # Errors
///
/// If `rgba` does not hold `width * height * 4` bytes, or a dimension is zero.
pub fn encode_rgba(rgba: &[u8], width: u32, height: u32) -> Result<Vec<u8>, EncodingError> {
    let mut out = Vec::new();
    {
        let mut encoder = Encoder::new(&mut out, width, height);
        encoder.set_depth(BitDepth::Eight);
        encoder.set_deflate_compression(DeflateCompression::Level(LEVEL));
        encoder.set_filter(Filter::Adaptive);
        let indexed = index(rgba);
        let data = if let Some((palette, indices)) = &indexed {
            encoder.set_color(ColorType::Indexed);
            encoder.set_palette(
                palette
                    .iter()
                    .flat_map(|c| [c[0], c[1], c[2]])
                    .collect::<Vec<u8>>(),
            );
            let translucent = palette.iter().take_while(|c| c[3] != 255).count();
            if translucent > 0 {
                encoder.set_trns(
                    palette[..translucent]
                        .iter()
                        .map(|c| c[3])
                        .collect::<Vec<u8>>(),
                );
            }
            indices.as_slice()
        } else {
            encoder.set_color(ColorType::Rgba);
            rgba
        };
        let mut writer = encoder.write_header()?;
        writer.write_image_data(data)?;
        writer.finish()?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::encode_rgba;

    fn decode(bytes: &[u8]) -> (u32, u32, Vec<u8>) {
        let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
        decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::ALPHA);
        let mut reader = decoder.read_info().unwrap();
        let mut buf = vec![0; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buf).unwrap();
        buf.truncate(info.buffer_size());
        (info.width, info.height, buf)
    }

    fn color_type(bytes: &[u8]) -> png::ColorType {
        png::Decoder::new(std::io::Cursor::new(bytes))
            .read_info()
            .unwrap()
            .info()
            .color_type
    }

    fn image(width: u32, height: u32, colors: u32) -> Vec<u8> {
        (0..width * height)
            .flat_map(|i| {
                let c = (i * 7919) % colors;
                [
                    c as u8,
                    (c >> 8) as u8,
                    (c * 3) as u8,
                    if c.is_multiple_of(5) {
                        0
                    } else {
                        (c % 256) as u8 | 1
                    },
                ]
            })
            .collect()
    }

    #[test]
    fn round_trips_every_colour_count_boundary() {
        for colors in [1, 2, 255, 256, 257, 4000] {
            let rgba = image(37, 11, colors);
            let png = encode_rgba(&rgba, 37, 11).unwrap();
            assert_eq!(decode(&png), (37, 11, rgba), "{colors} colours");
            let expected = if colors <= 256 {
                png::ColorType::Indexed
            } else {
                png::ColorType::Rgba
            };
            assert_eq!(color_type(&png), expected, "{colors} colours");
        }
    }

    #[test]
    fn keeps_the_colour_of_transparent_pixels() {
        let rgba = [0, 0, 0, 0, 9, 8, 7, 0, 9, 8, 7, 255, 1, 2, 3, 128];
        assert_eq!(decode(&encode_rgba(&rgba, 2, 2).unwrap()).2, rgba);
    }

    #[test]
    fn rejects_a_short_buffer() {
        assert!(encode_rgba(&[0; 12], 2, 2).is_err());
    }
}
